"""MiniMax-H3 text/keyframe-to-video (with joint stereo audio) via stable-diffusion.cpp.

The unsloth/leejet GGUFs are "pruned" checkpoints that diffusers refuses to
load, so generation runs in a stable-diffusion.cpp `sd-server` child process
(see sdserver.py). This class validates the request, drives one server job,
and turns the server's WebM (VP8 + PCM) into a browser-friendly H.264/AAC MP4.

Model facts that shape the request (docs/models/minimax_h3.md in sd.cpp):
the model is distilled and CFG-free (guidance is forced to 1.0), runs at a
fixed 24 fps, snaps width/height up to multiples of 32 and the frame count up
to the 17k+5 grid, and takes 0, 1 or 2 keyframes (first / last frame).
"""

import base64
import json
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from ..MediaBackend import MediaBackend
from .sdserver import SdServer
from .sizing import cap_pixels

DEFAULT_SD_SERVER = "vendor/stable-diffusion.cpp/build/bin/sd-server"
DEFAULT_MODEL_DIR = "models/minimax-h3-video"
DEFAULT_FILES = {
    "diffusion_model": f"{DEFAULT_MODEL_DIR}/minimax_h3_fl2va_pruned-Q4_K.gguf",
    "llm": f"{DEFAULT_MODEL_DIR}/qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
    "vae": f"{DEFAULT_MODEL_DIR}/minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": f"{DEFAULT_MODEL_DIR}/minimax_h3_audio_vae_fp32.safetensors",
}
SERVER_FLAGS = {
    "diffusion_model": "--diffusion-model",
    "llm": "--llm",
    "vae": "--vae",
    "audio_vae": "--audio-vae",
}

FPS = 24
FRAME_STRIDE = 17
MIN_FRAMES = 5
SIZE_MULTIPLE = 32
MAX_KEYFRAMES = 2
# A short clip first: 864x480, 56 frames (2.3 s), the eight-step card recipe.
DEFAULT_WIDTH = 864
DEFAULT_HEIGHT = 480
DEFAULT_FRAMES = 56
DEFAULT_STEPS = 8
# Cost scales with pixels x frames. 960x544 at 124 frames peaked at ~23.1 of
# 24.5 GiB on a 4090, so larger canvases are shrunk (`max_pixels: 0` disables).
DEFAULT_MAX_PIXELS = 960 * 544

# sd-server job stage -> the phase vocabulary the client already understands.
PHASES = {
    "waiting": "queued",
    "conditioning": "encoding prompt",
    "sampling": "denoising",
    "audio_decode": "decoding",
    "vae_decode": "decoding",
    "encoding": "encoding video",
}


AFTER_SAMPLING = ("audio_decode", "vae_decode", "encoding")


def snap_frames(frames: int) -> int:
    """Round a frame count up to the model's 17k+5 grid (minimum 5)."""
    if frames <= MIN_FRAMES:
        return MIN_FRAMES
    steps = -(-(frames - MIN_FRAMES) // FRAME_STRIDE)
    return MIN_FRAMES + steps * FRAME_STRIDE


def snap_size(width: int, height: int) -> tuple[int, int]:
    """Round a canvas size up to multiples of 32 (minimum 32)."""

    def up(value: int) -> int:
        return max(SIZE_MULTIPLE, -(-int(value) // SIZE_MULTIPLE) * SIZE_MULTIPLE)

    return up(width), up(height)


def _is_remote(path: str) -> bool:
    return "://" in path or path.lower().startswith(("hf.co/", "huggingface.co/"))


def _local_file(path, label: str, backend: str) -> str:
    path = os.fspath(path)
    if _is_remote(path):
        raise ValueError(f"{backend} requires a local file for {label}, not a URL")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{label}: {path}")
    return os.path.abspath(path)


class minimaxh3video(MediaBackend):
    model_id = "minimaxh3video"
    # Distilled, CFG-free, own sampler: no per-request scheduler.
    scheduler_family = None
    # Model file set resolved at construction; variants point this elsewhere.
    default_files = DEFAULT_FILES

    def __init__(self, backend_config: dict = {}):
        backend_config = dict(backend_config)
        super().__init__(backend_config)

        binary = _local_file(
            backend_config.get("sd_server", DEFAULT_SD_SERVER), "sd_server", self.model_id
        )
        if not os.access(binary, os.X_OK):
            raise PermissionError(f"sd_server is not executable: {binary}")
        models = {
            key: _local_file(backend_config.get(key, default), key, self.model_id)
            for key, default in self.default_files.items()
        }
        self.ffmpeg = shutil.which(backend_config.get("ffmpeg", "ffmpeg"))
        if self.ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required to produce MP4 output")

        args = []
        for key, flag in SERVER_FLAGS.items():
            args += [flag, models[key]]
        # The 12-17 GB Qwen3-VL text encoder stays in RAM; the distilled model
        # takes no CFG and the card's RNG/attention settings are kept.
        args += [
            "--backend", "te=cpu",
            "--flash-attn", "off,diffusion=on",
            "--rng", "cpu",
            "--cfg-scale", "1.0",
        ]
        args += [str(arg) for arg in backend_config.get("server_args", [])]

        self._server = SdServer(
            binary,
            args,
            startup_timeout=float(backend_config.get("startup_timeout", 120)),
        )
        self._server.start()

    # -- request planning ---------------------------------------------------

    @staticmethod
    def _read_keyframes(media) -> list[str]:
        """Base64 of each keyframe file, validated before any server work."""
        if len(media) > MAX_KEYFRAMES:
            raise ValueError(
                f"at most {MAX_KEYFRAMES} keyframes (first, last) are supported, "
                f"got {len(media)}"
            )
        encoded = []
        for path in media:
            try:
                with Image.open(path) as image:
                    image.verify()
                encoded.append(base64.b64encode(Path(path).read_bytes()).decode("ascii"))
            except OSError as error:
                raise ValueError(
                    f"cannot read keyframe image {os.fspath(path)}: {error}"
                ) from error
        return encoded

    def _setting(self, config: dict, key: str, default):
        """Request value, else this backend's configured default, else the built-in."""
        for source in (config, self.backend_config):
            if source.get(key) is not None:
                return source[key]
        return default

    def _requested_frames(self, config: dict) -> int:
        # Request-level `frames`/`seconds` outrank the configured default; within
        # one level, explicit frames outrank seconds.
        for source in (config, self.backend_config):
            if source.get("frames") is not None:
                return int(source["frames"])
            if source.get("seconds") is not None:
                return round(float(source["seconds"]) * FPS)
        return DEFAULT_FRAMES

    def _steps(self, config: dict) -> int:
        """Step count for a request (variants with a fixed schedule override this)."""
        return int(self._setting(config, "steps", DEFAULT_STEPS))

    def _sample_params(self, plan: dict) -> dict:
        """The job body's `sample_params` for a planned request."""
        return {"sample_steps": plan["steps"], "guidance": {"txt_cfg": 1.0}}

    def _plan(self, config: dict, batch_id) -> dict:
        width, height = snap_size(
            self._setting(config, "width", DEFAULT_WIDTH),
            self._setting(config, "height", DEFAULT_HEIGHT),
        )
        width, height = cap_pixels(
            width, height, self._setting(config, "max_pixels", DEFAULT_MAX_PIXELS)
        )
        seed = config.get("seed")
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        if batch_id is not None:
            output_file = f"/tmp/ircawp_generated/{self.model_id}.{batch_id}.mp4"
        else:
            output_file = config.get(
                "output_file", f"/tmp/ircawp_generated/{self.model_id}.mp4"
            )
        return {
            "width": width,
            "height": height,
            "frames": snap_frames(self._requested_frames(config)),
            "steps": self._steps(config),
            "seed": int(seed),
            "output_file": output_file,
        }

    # -- progress -------------------------------------------------------------

    @staticmethod
    def _report(progress_state, progress: dict) -> None:
        if progress_state is None:
            return
        stage = progress.get("stage")
        phase = PHASES.get(stage)
        if phase is not None and progress_state.get("phase") != phase:
            progress_state["phase"] = phase
        if stage == "sampling":
            total = progress.get("total")
            if total:
                if progress_state.get("total_steps") != total:
                    progress_state["total_steps"] = total
                completed = progress.get("completed") or 0
                if progress_state.get("step") != completed:
                    progress_state["step"] = completed
        elif stage in AFTER_SAMPLING:
            # The server counts completed steps while sampling and may never
            # report the last one; once it moves on, the schedule is complete.
            total = progress_state.get("total_steps") or 0
            if total and progress_state.get("step") != total:
                progress_state["step"] = total

    # -- generation -----------------------------------------------------------

    def _transcode(self, source: str, output_file: str, record: dict) -> None:
        """WebM (VP8 + PCM) -> MP4 (H.264 + AAC), embedding the generation record."""
        part = f"{output_file}.part.mp4"
        command = [
            self.ffmpeg, "-y", "-loglevel", "error", "-i", source,
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            "-metadata", f"comment={json.dumps(record, separators=(',', ':'))}",
            part,
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True)
            if completed.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {completed.stderr.strip()[-500:]}")
            os.replace(part, output_file)
        finally:
            Path(part).unlink(missing_ok=True)

    def execute(
        self, prompt: str, config: dict = {}, batch_id=None, media=[]
    ) -> tuple[str, str]:
        final_prompt = prompt.strip()
        if not final_prompt:
            raise ValueError("prompt must not be empty")
        keyframes = self._read_keyframes(media)
        plan = self._plan(config, batch_id)
        self.raise_if_cancelled(config)

        body = {
            "prompt": final_prompt,
            "width": plan["width"],
            "height": plan["height"],
            "video_frames": plan["frames"],
            "fps": FPS,
            "seed": plan["seed"],
            "sample_params": self._sample_params(plan),
            "output_format": "webm",
        }
        if keyframes:
            body["init_image"] = keyframes[0]
        if len(keyframes) > 1:
            body["end_image"] = keyframes[1]

        progress_state = config.get("progress_state")
        cancellation_event = config.get("cancellation_event")

        if not self._server.alive:
            self._server.start()

        output_file = plan["output_file"]
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        try:
            result = self._server.run_job(
                body,
                on_progress=lambda progress: self._report(progress_state, progress),
                is_cancelled=lambda: (
                    cancellation_event is not None and cancellation_event.is_set()
                ),
            )
            self.raise_if_cancelled(config)

            with tempfile.TemporaryDirectory(prefix="h3video-") as scratch:
                source = os.path.join(scratch, f"result.{result.get('output_format', 'webm')}")
                with open(source, "wb") as handle:
                    handle.write(base64.b64decode(result["b64_json"]))
                record = {
                    "prompt": final_prompt,
                    "model": self.model_id,
                    "seed": plan["seed"],
                    "steps": plan["steps"],
                    "width": plan["width"],
                    "height": plan["height"],
                    "frames": plan["frames"],
                    "fps": FPS,
                }
                if keyframes:
                    record["keyframes"] = len(keyframes)
                self._transcode(source, output_file, record)
        except BaseException:
            Path(output_file).unlink(missing_ok=True)
            raise
        finally:
            if progress_state is not None:
                progress_state.pop("phase", None)

        self.last_imagegen_prompt = final_prompt
        return output_file, final_prompt

    def dispose(self) -> None:
        self._server.close()
        super().dispose()

"""SenseNova-U1.6 (8B-MoT) text-to-image backend: official Q4_0 GGUF.

Runs the upstream SenseNova-U1 runtime (github.com/OpenSenseNova/SenseNova-U1,
pinned clone in `vendor/SenseNova-U1`, see docs/SENSENOVAU16.md). The model is a
native pixel-space flow-matching model (no VAE): the text/image LLM and the
generator are one network, loaded here from the authors' own GGUF with on-the-fly
dequantization. 50 steps with classifier-free guidance by default; text-to-image
only (the GGUF card validates nothing else, and the merge-style 4/8-step LoRAs
cannot be applied to a quantized checkpoint).
"""

import contextvars
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..MediaBackend import MediaBackend

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = str(PROJECT_ROOT / "models" / "sensenova-u1.6")
DEFAULT_GGUF_NAME = "SenseNova-U1.6-8B-MoT-Q4_0.gguf"
VENDOR_SRC = str(PROJECT_ROOT / "vendor" / "SenseNova-U1" / "src")

DEFAULT_STEPS = 50
DEFAULT_CFG_SCALE = 4.0
DEFAULT_TIMESTEP_SHIFT = 3.0
DEFAULT_MAX_OUTPUT_SIZE = 1024
DEFAULT_ASPECT = 1.0
DEFAULT_VRAM_MODE = "balanced"
# Image patch size (sensenova_u1.utils.profiler.DEFAULT_IMAGE_PATCH_SIZE).
SIZE_MULTIPLE = 32

# Per-request step hook, read by the wrappers installed once at load time.
_step_hook: contextvars.ContextVar = contextvars.ContextVar(
    "sensenovau16_step_hook", default=None
)
# True while inside a wrapped predictor, so nested predictor calls are not steps.
_in_predictor: contextvars.ContextVar = contextvars.ContextVar(
    "sensenovau16_in_predictor", default=False
)


def _import_runtime():
    """Import the vendored runtime (appended to sys.path; the package name is unique)."""
    if not os.path.isdir(VENDOR_SRC):
        raise FileNotFoundError(
            f"SenseNova-U1 code not found at {VENDOR_SRC}; clone it with the pinned "
            "commit shown in docs/SENSENOVAU16.md"
        )
    if VENDOR_SRC not in sys.path:
        sys.path.append(VENDOR_SRC)
    import sensenova_u1
    from sensenova_u1 import utils

    return sensenova_u1, utils


def _install_step_hooks(model) -> None:
    """Report each denoising step and allow cancelling between steps.

    The upstream loop has no callback, but every step calls one predictor on the
    model instance: `_t2i_predict_cfg` (guidance on), which itself calls
    `_t2i_predict_v` once or twice, or `_t2i_predict_v` directly (guidance off).
    Wrapping both and counting only the outermost call gives exactly one hook
    call per step without patching vendored code.
    """
    for name in ("_t2i_predict_cfg", "_t2i_predict_v"):
        original = getattr(model, name)

        def wrapped(*args, __original=original, **kwargs):
            hook = _step_hook.get()
            if hook is None or _in_predictor.get():
                return __original(*args, **kwargs)
            hook()
            token = _in_predictor.set(True)
            try:
                return __original(*args, **kwargs)
            finally:
                _in_predictor.reset(token)

        setattr(model, name, wrapped)


def _to_pil(batch: torch.Tensor) -> Image.Image:
    """[1, 3, H, W] tensor normalized with mean=std=0.5 -> PIL image."""
    arr = (batch.float() * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    return Image.fromarray((arr[0] * 255.0).round().astype(np.uint8))


class sensenovau16(MediaBackend):
    model_id = "sensenovau16"
    # Pixel-space flow model with its own Euler sampler; no swappable scheduler.
    scheduler_family = None

    def __init__(self, backend_config: dict = {}):
        backend_config = dict(backend_config)
        super().__init__(backend_config)

        model_dir = os.path.abspath(
            os.fspath(backend_config.get("model_dir", DEFAULT_MODEL_DIR))
        )
        gguf_path = os.fspath(
            backend_config.get("gguf", os.path.join(model_dir, DEFAULT_GGUF_NAME))
        )
        if "://" in gguf_path or gguf_path.lower().startswith(
            ("hf.co/", "huggingface.co/")
        ):
            raise ValueError("sensenovau16 requires a local GGUF file, not a remote URL")
        gguf_path = os.path.abspath(gguf_path)
        if not os.path.isfile(gguf_path):
            raise FileNotFoundError(gguf_path)
        for required in ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            if not os.path.isfile(os.path.join(model_dir, required)):
                raise FileNotFoundError(os.path.join(model_dir, required))

        self.default_steps = int(backend_config.get("steps", DEFAULT_STEPS))
        self.default_cfg_scale = float(backend_config.get("cfg_scale", DEFAULT_CFG_SCALE))
        self.timestep_shift = float(
            backend_config.get("timestep_shift", DEFAULT_TIMESTEP_SHIFT)
        )
        self.vram_mode = backend_config.get("vram_mode", DEFAULT_VRAM_MODE)
        attn_backend = backend_config.get("attn_backend", "sdpa")

        sensenova_u1, utils = _import_runtime()
        # Validates the mode name before any weights are read.
        self._prefetch_count = utils.vram_mode_to_prefetch_count(self.vram_mode)
        self._keep_resident = utils.vram_mode_keeps_generation_resident(self.vram_mode)
        self._make_offload_ctx = utils.make_offload_ctx
        sensenova_u1.set_attn_backend(attn_backend)

        self.device = "cuda"
        self.model, self.tokenizer = utils.load_model_and_tokenizer_for_format(
            model_dir,
            model_format="gguf",
            dtype=torch.bfloat16,
            device=self.device,
            gguf_checkpoint=gguf_path,
            for_offload=self._prefetch_count > 0,
        )
        _install_step_hooks(self.model)

    @staticmethod
    def _parse_aspect(config: dict) -> float:
        aspect = config.get("aspect", DEFAULT_ASPECT)
        if isinstance(aspect, str):
            if ":" in aspect:
                w, _, h = aspect.partition(":")
                if w.isdigit() and h.isdigit() and int(h) > 0:
                    return int(w) / int(h)
            try:
                return float(aspect)
            except ValueError:
                return DEFAULT_ASPECT
        return float(aspect) if isinstance(aspect, (int, float)) else DEFAULT_ASPECT

    @staticmethod
    def _snap(value: int) -> int:
        """Round to the nearest multiple of the 32-pixel image patch (min one patch)."""
        return max(SIZE_MULTIPLE, round(value / SIZE_MULTIPLE) * SIZE_MULTIPLE)

    def execute(
        self,
        prompt: str,
        config: dict = {},
        batch_id=None,
        media=[],
    ) -> tuple[str, str]:
        if media:
            raise ValueError(
                f"{self.model_id} is text-to-image only; image editing is not supported"
            )

        if batch_id is not None:
            output_file = f"/tmp/ircawp_generated/{self.model_id}.{batch_id}.png"
        else:
            output_file = config.get(
                "output_file", f"/tmp/ircawp_generated/{self.model_id}.png"
            )

        steps = int(config.get("steps") or self.default_steps)
        cfg_scale = float(config.get("cfg_scale", self.default_cfg_scale))
        seed = config.get("seed")
        if seed is None:
            seed = torch.randint(0, 1000000, (1,)).item()
        max_output_size = config.get("max_output_size", DEFAULT_MAX_OUTPUT_SIZE)

        if "width" in config and "height" in config:
            width, height = int(config["width"]), int(config["height"])
        else:
            aspect = self._parse_aspect(config)
            if aspect >= 1.0:
                width, height = max_output_size, int(max_output_size / aspect)
            else:
                width, height = int(max_output_size * aspect), max_output_size
        # The server rounds to 16; the model's patch grid needs 32.
        width, height = self._snap(width), self._snap(height)

        final_prompt = prompt.strip()

        progress_state = config.get("progress_state")
        counter = {"step": 0}

        def on_step():
            self.raise_if_cancelled(config)
            counter["step"] += 1
            if progress_state is not None:
                progress_state["step"] = counter["step"]
                progress_state["total_steps"] = steps

        token = _step_hook.set(on_step)
        try:
            with torch.inference_mode(), self._make_offload_ctx(
                self.model,
                self._prefetch_count,
                self.device,
                keep_generation_resident=self._keep_resident,
            ) as offloaded:
                tensor = offloaded.t2i_generate(
                    self.tokenizer,
                    final_prompt,
                    image_size=(width, height),
                    cfg_scale=cfg_scale,
                    cfg_norm="none",
                    timestep_shift=self.timestep_shift,
                    cfg_interval=(0.0, 1.0),
                    num_steps=steps,
                    batch_size=1,
                    seed=int(seed),
                    think_mode=False,
                    cfg_batching=True,
                )
        finally:
            _step_hook.reset(token)

        image = _to_pil(tensor)
        self._save_image_with_metadata(
            image,
            output_file,
            final_prompt,
            seed=seed,
            model=self.model_id,
            inference_steps=steps,
            guidance_scale=cfg_scale,
            width=width,
            height=height,
            aspect_ratio=f"{width / height:.4f}",
        )

        self.last_imagegen_prompt = final_prompt
        return output_file, final_prompt

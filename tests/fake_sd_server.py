"""A stand-in for stable-diffusion.cpp's `sd-server`, for GPU-free tests.

It speaks the subset of the native async API the video backend uses
(`/sdcpp/v1/models/status`, `vid_gen`, `jobs/{id}`, `jobs/{id}/cancel`,
`models/unload`), with the response shapes observed from the real server.

Run as a script it behaves like the real binary's CLI (`--listen-ip`,
`--listen-port`; every other argument is recorded). Behaviour switches:

* env ``FAKE_SD_DIR``: directory where ``argv.json`` and ``events.jsonl`` go.
* env ``FAKE_SD_VIDEO``: path of the container file returned as ``b64_json``.
* env ``FAKE_SD_FAIL_START``: exit immediately with a message on stderr.
* prompt containing ``HOLD``: the job stays in sampling until cancelled.
* prompt containing ``FAIL``: the job fails once sampling starts.
"""

import base64
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FRAME_COUNT = 39


def _record(event: dict) -> None:
    directory = os.environ.get("FAKE_SD_DIR")
    if directory:
        with open(Path(directory) / "events.jsonl", "a") as handle:
            handle.write(json.dumps(event) + "\n")


class _Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.counter = 0


JOBS = _Jobs()


def _sequence(steps: int):
    seq = [("waiting", None), ("conditioning", None)]
    seq += [("sampling", i) for i in range(steps + 1)]
    seq += [("audio_decode", None), ("vae_decode", None), ("encoding", None)]
    return seq


def _progress(stage: str, completed, steps: int) -> dict:
    return {
        "stage": stage,
        "detail": "video" if stage == "encoding" else "",
        "completed": completed,
        "total": steps if stage == "sampling" else None,
        "unit": "steps" if stage == "sampling" else None,
        "pass": 1 if stage != "waiting" else 0,
        "elapsed_ms": 1,
        "stage_elapsed_ms": 1,
    }


def _job_view(job_id: str) -> dict | None:
    with JOBS.lock:
        job = JOBS.jobs.get(job_id)
        if job is None:
            return None
        job["polls"] += 1
        body = job["body"]
        steps = int((body.get("sample_params") or {}).get("sample_steps") or 20)
        seq = _sequence(steps)
        prompt = body.get("prompt", "")
        index = job["polls"] - 1
        hold_at = seq.index(("sampling", 1))
        view = {"id": job_id, "kind": "vid_gen", "created": 0, "result": None, "error": None}

        if job["cancelled"]:
            view.update(
                status="cancelled",
                error={"code": "cancelled", "message": "job cancelled by client"},
                progress=_progress("sampling", 1, steps),
            )
            return view
        if "HOLD" in prompt:
            index = min(index, hold_at)
        if "FAIL" in prompt and index > hold_at:
            view.update(
                status="failed",
                error={"code": "internal", "message": "boom: out of memory"},
                progress=_progress("sampling", 1, steps),
            )
            return view
        if index >= len(seq):
            video = os.environ["FAKE_SD_VIDEO"]
            with open(video, "rb") as handle:
                encoded = base64.b64encode(handle.read()).decode("ascii")
            view.update(
                status="completed",
                progress=_progress("encoding", None, steps),
                result={
                    "b64_json": encoded,
                    "fps": 24,
                    "frame_count": FRAME_COUNT,
                    "mime_type": "video/webm",
                    "output_format": "webm",
                    "generation_info": {"kind": "video"},
                },
            )
            return view
        stage, completed = seq[index]
        view.update(status="generating", progress=_progress(stage, completed, steps))
        return view


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if self.path == "/sdcpp/v1/models/status":
            self._send(200, {"state": "ready", "error": None})
        elif self.path.startswith("/sdcpp/v1/jobs/"):
            view = _job_view(self.path.rsplit("/", 1)[1])
            if view is None:
                self._send(404, {"error": "job not found"})
            else:
                self._send(200, view)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = self._body()
        if self.path == "/sdcpp/v1/vid_gen":
            _record({"event": "vid_gen", "body": body})
            with JOBS.lock:
                JOBS.counter += 1
                job_id = f"job_{JOBS.counter}"
                JOBS.jobs[job_id] = {"body": body, "polls": 0, "cancelled": False}
            self._send(
                202,
                {
                    "id": job_id,
                    "kind": "vid_gen",
                    "status": "queued",
                    "created": 0,
                    "poll_url": f"/sdcpp/v1/jobs/{job_id}",
                },
            )
        elif self.path.startswith("/sdcpp/v1/jobs/") and self.path.endswith("/cancel"):
            job_id = self.path.split("/")[-2]
            _record({"event": "cancel", "id": job_id})
            with JOBS.lock:
                if job_id in JOBS.jobs:
                    JOBS.jobs[job_id]["cancelled"] = True
            self._send(200, {"cancel_requested": True, "id": job_id})
        elif self.path == "/sdcpp/v1/models/unload":
            _record({"event": "unload"})
            self._send(200, {"state": "empty"})
        else:
            self._send(404, {"error": "not found"})


def main(argv: list[str]) -> int:
    if os.environ.get("FAKE_SD_FAIL_START"):
        print("fake sd-server: cannot load model (simulated)", file=sys.stderr, flush=True)
        return 3
    port = int(argv[argv.index("--listen-port") + 1])
    directory = os.environ.get("FAKE_SD_DIR")
    if directory:
        (Path(directory) / "argv.json").write_text(json.dumps(argv))
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    return 0


# -- helpers used by the tests (not by the server process) ----------------------


def make_wrapper(directory: Path) -> Path:
    """An executable that runs this fake like a real `sd-server` binary."""
    wrapper = directory / "fake-sd-server"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{__file__}" "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return wrapper


def make_webm(path: Path) -> Path:
    """A real 0.5 s VP8 + PCM-stereo-32k container, like sd.cpp's webm output."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000",
            "-t", "0.5", "-c:v", "libvpx", "-c:a", "pcm_s16le", "-ac", "2",
            "-f", "matroska", str(path),
        ],
        check=True,
    )
    return path


def ffmpeg_available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

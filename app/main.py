"""
ircawp media-server: image generation HTTP service.

OpenAI-compatible API:
  POST /images/generations  — text-to-image
  POST /images/edits        — image editing
  POST /videos/generations  — text/keyframe-to-video (MP4, served from /videos/files/)
  POST /audio/speech        — text-to-speech (raw audio bytes; also at /v1/audio/speech)
  GET  /audio/voices        — voices an audio backend offers
  POST /prompt/rewrite      — LLM proxy (prompt rewrite / describe images)

LLM inference (prompt rewriting, describe-from-images) is proxied through
the server to the endpoint configured in config.yml (`llm` section), so the
browser never holds LLM credentials or talks to the LLM directly.
"""

from __future__ import annotations

import asyncio
import base64
import httpx
import logging
import os
import re
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Event
from typing import Literal, Optional

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage
from PIL import ImageOps
from rich.console import Console

# Must be set before torch initializes CUDA; large VAE decodes fragment the allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from app.backends.audio.encoding import encode_speech, media_type
from app.backends.MediaBackend import GenerationCancelled
from app.backends.upscale import (
    DEFAULT_CREATIVITY,
    DEFAULT_MAX_OUTPUT_EDGE,
    DEFAULT_UPSCALE_FACTOR,
    validate_output_size,
)
from app.backends.vector import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_SECONDS,
    DEFAULT_TEMPERATURE,
    VectorizationFailed,
    svgtools,
)
from app.backends.schedulers import scheduler_names
from app.models import (
    Image,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageUpscaleRequest,
    ImageVectorizeRequest,
    ImagesResponse,
    PromptRewriteRequest,
    SpeechRequest,
    VectorizationsResponse,
    VectorizedImage,
    VoiceCreateRequest,
    Video,
    VideoGenerationRequest,
    VideosResponse,
    ensure_divisible_by_16,
    parse_size,
)

console = Console()


class _QuietProgressPolls(logging.Filter):
    """Drop INFO access-log lines for progress-polling requests.

    The frontend polls the progress endpoints continuously during a
    generation, which floods the log with one line per poll. Filtering on
    the formatted message keeps everything else intact.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "/images/progress" not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_QuietProgressPolls())


def _expand_env(value):
    """Expand `${VAR}` / `${VAR:-default}` references in a config string.

    A `${...}` with no matching close brace, or a missing variable without a
    default, expands to the empty string. Unrelated text passes through.
    """
    if not isinstance(value, str):
        return value

    out = []
    i = 0
    while True:
        start = value.find("${", i)
        if start == -1:
            break
        out.append(value[i:start])
        end = value.find("}", start + 2)
        if end == -1:
            out.append(value[start:])
            return "".join(out)
        name, sep, default = value[start + 2 : end].partition(":-")
        env_val = os.environ.get(name.strip())
        out.append(env_val if env_val else (default if sep else ""))
        i = end + 1
    out.append(value[i:])
    return "".join(out)


def _expand_env_recursive(node):
    if isinstance(node, dict):
        return {k: _expand_env_recursive(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_env_recursive(v) for v in node]
    return _expand_env(node)


def load_config(path: str = "config.yml") -> dict:
    config_path = Path(__file__).parent.parent / path
    config = {}
    if config_path.is_file():
        with open(config_path) as f:
            config = _expand_env_recursive(yaml.safe_load(f) or {})
    backend = config.get("backend") if isinstance(config, dict) else None
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError(
            f"{config_path}: 'backend' must be explicitly configured as a non-empty string"
        )
    return config


CONFIG = load_config()
SERVER_CONFIG = CONFIG.get("server", {})
DEFAULT_BACKEND = CONFIG["backend"]
# When true (default), loading a backend first unloads any other loaded
# backend, so at most one model is resident at a time. Set
# `single_model: false` in config.yml to keep every loaded model cached.
SINGLE_MODEL = bool(CONFIG.get("single_model", True))


def _llm_config(config: dict) -> dict:
    """LLM proxy settings with environment-variable fallbacks.

    endpoint / api_key fall back to OPENAI_API_BASE and OPENAI_API_KEY when
    unset (or set to an empty placeholder) in config.yml, so a deployment
    with only those env vars needs no `llm` section at all.
    """
    llm = dict(config.get("llm", {}) or {})
    if not (llm.get("endpoint") or "").strip():
        llm["endpoint"] = (os.environ.get("OPENAI_API_BASE") or "").strip()
    if not (llm.get("api_key") or "").strip():
        llm["api_key"] = (os.environ.get("OPENAI_API_KEY") or "").strip()
    return llm


# LLM proxy settings — all LLM inference (prompt rewriting, prompt-from-images)
# is routed through the backend to this OpenAI-compatible chat endpoint, so the
# browser never talks to the LLM directly (no client-side TLS issues).
LLM_CONFIG = _llm_config(CONFIG)

# Temporary directory for generated images (cleaned up on shutdown)
_TEMP_DIR = Path(tempfile.mkdtemp())


def _new_temp_file(suffix=".png") -> Path:
    """Create a unique temp file path for a generated image."""
    return _TEMP_DIR / f"img_{time.time_ns()}{suffix}"


# Generated videos are too big to inline as base64, so they stay on disk and
# are served by URL. Only the newest few are kept; the rest are pruned.
MAX_STORED_VIDEOS = 20
_VIDEO_NAME = re.compile(r"vid_(\d+)\.mp4")


def _video_dir() -> Path:
    # Created on demand: the shutdown hook removes the whole temp dir.
    directory = _TEMP_DIR / "videos"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _new_video_file() -> Path:
    return _video_dir() / f"vid_{time.time_ns()}.mp4"


def _prune_videos() -> None:
    """Delete all but the newest MAX_STORED_VIDEOS stored videos."""
    stored = sorted(
        (p for p in _video_dir().iterdir() if _VIDEO_NAME.fullmatch(p.name)),
        key=lambda p: int(_VIDEO_NAME.fullmatch(p.name).group(1)),
    )
    for old in stored[: max(0, len(stored) - MAX_STORED_VIDEOS)]:
        old.unlink(missing_ok=True)


# Cache of backend instances (keeps models in memory across requests)
_backend_cache = {}
# Number of in-flight generations per backend id; a backend in use is never
# evicted out from under its worker thread.
_backend_in_use: dict[str, int] = {}
_active_cancellations: dict[str, Event] = {}
_active_progress: dict[str, dict] = {}


def _register_cancellation(request_id: str | None) -> Event | None:
    if request_id is None:
        return None
    cancellation_event = Event()
    _active_cancellations[request_id] = cancellation_event
    return cancellation_event


def _unregister_cancellation(
    request_id: str | None, cancellation_event: Event | None
) -> None:
    if (
        request_id is not None
        and cancellation_event is not None
        and _active_cancellations.get(request_id) is cancellation_event
    ):
        del _active_cancellations[request_id]


def _register_progress(request_id: str | None, n: int) -> dict | None:
    if request_id is None:
        return None
    progress_state = {"n": n, "image_index": 0, "step": 0, "total_steps": 0}
    _active_progress[request_id] = progress_state
    return progress_state


def _unregister_progress(request_id: str | None) -> None:
    if request_id is not None:
        _active_progress.pop(request_id, None)


def _acquire_backend(backend_id: str) -> None:
    """Mark a backend as in use by one in-flight generation."""
    _backend_in_use[backend_id] = _backend_in_use.get(backend_id, 0) + 1


def _release_backend(backend_id: str) -> None:
    """Undo one `_acquire_backend`."""
    remaining = _backend_in_use.get(backend_id, 0) - 1
    if remaining > 0:
        _backend_in_use[backend_id] = remaining
    else:
        _backend_in_use.pop(backend_id, None)


def _unload_backends(exclude: str | None = None, keep_cpu: bool = False) -> list[str]:
    """Dispose every cached backend except `exclude`; returns the ids unloaded.

    `keep_cpu` also spares CPU-only backends: they hold no VRAM, so loading a
    GPU model has no reason to evict them.
    """
    unloaded = []
    for backend_id in list(_backend_cache):
        if backend_id == exclude or (keep_cpu and _is_cpu_backend(backend_id)):
            continue
        backend = _backend_cache.pop(backend_id)
        try:
            backend.dispose()
        except Exception as e:
            console.log(f"[yellow]Backend '{backend_id}' dispose warning: {e}")
        unloaded.append(backend_id)
    return unloaded


def get_backend(backend_id: str):
    """Lazy-load a backend by ID, caching the instance so the model stays in memory.

    In single-model mode, any other loaded backend is unloaded first. If one
    of those is mid-generation, the load is rejected with 409 rather than
    pulling the model out from under it. CPU-only backends (text-to-speech) sit
    outside that rule: they neither evict nor get evicted, since they use no VRAM.
    """
    if backend_id in _backend_cache:
        return _backend_cache[backend_id]

    if SINGLE_MODEL and not _is_cpu_backend(backend_id) and _backend_cache:
        busy = [
            b
            for b in _backend_cache
            if b != backend_id and not _is_cpu_backend(b) and _backend_in_use.get(b)
        ]
        if busy:
            raise HTTPException(
                status_code=409,
                detail=f"backend '{busy[0]}' is busy generating — "
                f"cannot switch to '{backend_id}' until it finishes",
            )
        unloaded = _unload_backends(exclude=backend_id, keep_cpu=True)
        if unloaded:
            console.log(f"[yellow]Unloaded {', '.join(unloaded)} before loading '{backend_id}'")

    import importlib

    # Backends live in a subpackage per output kind: app/backends/image/<id>.py,
    # video/<id>.py or audio/<id>.py (module name always equals the backend id).
    media = _backend_media(backend_id)
    try:
        module = importlib.import_module(f"app.backends.{media}.{backend_id}")
    except ModuleNotFoundError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Backend '{backend_id}' not found: {e}",
        )

    backend_class = getattr(module, backend_id, None)
    if backend_class is None:
        raise HTTPException(
            status_code=400,
            detail=f"Backend module '{backend_id}' has no '{backend_id}' class",
        )

    backend_config = CONFIG.get("backends", {}).get(backend_id, {})
    instance = backend_class(backend_config)
    _backend_cache[backend_id] = instance
    return instance


def _image_to_response(image_path: str, final_prompt: str | None = None) -> Image:
    """Convert a generated image file to an Image response object."""
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    image_b64 = base64.b64encode(image_bytes).decode("ascii")

    img = Image(
        b64_json=image_b64,
    )
    if final_prompt:
        img.revised_prompt = final_prompt
    return img


# Per-backend capabilities — the single source of truth for which knobs each
# model honors, advertised to clients via /backends. `cfg` is the backend
# config key the request's true_cfg_scale is forwarded as (absent: the model
# has no guidance knob); `cfg_experimental` marks CFG-free distillations whose
# pipeline accepts guidance but was never trained with it; `seed` honors a
# deterministic generation seed; `steps` (default True) is False where the step
# count is fixed by the model, hiding the client's steps control;
# `negative_prompt` marks pipelines that accept a negative prompt.
BACKEND_CAPABILITIES = {
    "qwenimage21": {
        "cfg": "true_cfg_scale",
        "seed": True,
        "scheduler_family": "flow",
        "negative_prompt": True,
    },
    "qwenimage21turbo": {
        "cfg": "true_cfg_scale",
        "negative_prompt": True,
        "cfg_experimental": True,
        "seed": True,
        "steps": False,
    },
    "mossimage": {"cfg": "guidance_scale", "seed": True},
    "mossimage8": {"seed": True},
    # Distilled: fixed 8-step, CFG-free; text-to-image only.
    "krea2turbo": {"seed": True, "steps": False},
    # Pixel-space flow model: 50 steps + CFG by default; text-to-image only.
    "sensenovau16": {"cfg": "cfg_scale", "seed": True},
    "flux3klein": {"seed": True},
    "flux2klein": {
        "cfg": "guidance_scale",
        "seed": True,
        "scheduler_family": "flow",
    },
    "sd15": {
        "cfg": "guidance_scale",
        "seed": True,
        "scheduler_family": "sd",
        "negative_prompt": True,
    },
    "sdxs": {"cfg": "guidance_scale", "seed": True, "negative_prompt": True},
    "hyper_sdxl": {
        "cfg": "guidance_scale",
        "cfg_experimental": True,
        "seed": True,
        "negative_prompt": True,
    },
    "zimageturbo": {
        "cfg": "guidance_scale",
        "negative_prompt": True,
        "cfg_experimental": True,
        "seed": True,
        "scheduler_family": "flow",
    },
    "ming_design": {"cfg": "guidance_scale", "cfg_experimental": True, "seed": True},
    "fibo2": {"cfg": "guidance_scale", "seed": True, "negative_prompt": True},
    "fibo2editturbo": {"seed": True, "steps": False},
    # Fixed six-step distilled grid, no guidance or negative prompt.
    "minimaxh3image": {"seed": True, "steps": False},
    # Video (served by /videos/generations, not /images/*). Distilled and
    # CFG-free; `media` marks the output kind (default "image").
    "minimaxh3video": {"seed": True, "media": "video"},
    # Fixed 4/6/8-step grid chosen in config; no per-request steps.
    "minimaxh3flashvideo": {"seed": True, "steps": False, "media": "video"},
    # Text-to-speech (served by /audio/speech). `cpu` marks a backend that uses
    # no VRAM: it is never evicted by, and never evicts, a GPU model.
    "pockettts": {"seed": True, "steps": False, "media": "audio", "cpu": True},
    # Upscaler (served by /images/upscales): one image in, no prompt, no seed
    # (deterministic) and no step count. `upscale` advertises the knobs.
    "kandinskyimagesr": {
        "seed": False,
        "steps": False,
        "media": "upscale",
        "upscale": {"factors": [1, 2, 4], "creativity": [0, 8]},
    },
    # Vectorizer (served by /images/vectorizations): one image in, SVG out. No
    # seed (temperature 0 is greedy) and no step count. `vector` advertises the knobs.
    "unlimitedsvg": {
        "media": "vector",
        "seed": False,
        "steps": False,
        "vector": {"temperature": [0, 1]},
    },
}

# Where each non-image media kind is generated.
MEDIA_ROUTES = {
    "video": "/videos/generations",
    "audio": "/audio/speech",
    "upscale": "/images/upscales",
    "vector": "/images/vectorizations",
}


def _backend_media(backend_id: str) -> str:
    return BACKEND_CAPABILITIES.get(backend_id, {}).get("media", "image")


def _is_video_backend(backend_id: str) -> bool:
    return _backend_media(backend_id) == "video"


def _is_audio_backend(backend_id: str) -> bool:
    return _backend_media(backend_id) == "audio"


def _is_cpu_backend(backend_id: str) -> bool:
    return bool(BACKEND_CAPABILITIES.get(backend_id, {}).get("cpu"))


def _reject_non_image_backend(backend_id: str) -> None:
    """Image routes would hand a video or audio file to clients expecting PNG bytes."""
    media = _backend_media(backend_id)
    if media != "image":
        raise HTTPException(
            status_code=400,
            detail=f"'{backend_id}' is an {media} backend — use POST {MEDIA_ROUTES[media]}"
            if media[0] in "aeiou"
            else f"'{backend_id}' is a {media} backend — use POST {MEDIA_ROUTES[media]}",
        )


def _default_backend_for(media: str) -> str:
    """The configured backend of this media kind, when exactly one exists."""
    candidates = [
        backend_id
        for backend_id in (CONFIG.get("backends") or {})
        if _backend_media(backend_id) == media
    ]
    if len(candidates) != 1:
        raise HTTPException(
            status_code=400,
            detail="'model' is required: "
            + (
                f"choose one of {sorted(candidates)}"
                if candidates
                else f"no {media} backend is configured"
            ),
        )
    return candidates[0]


def _upscale_capabilities(backend_id: str, caps: dict) -> dict:
    """Static ranges plus this deployment's defaults and output cap, so a client
    can pre-fill its form and warn before the server would reject a request."""
    configured = (CONFIG.get("backends") or {}).get(backend_id) or {}
    return {
        **caps["upscale"],
        "default_factor": configured.get("upscale_factor", DEFAULT_UPSCALE_FACTOR),
        "default_creativity": configured.get("creativity", DEFAULT_CREATIVITY),
        "max_output_edge": configured.get("max_output_edge", DEFAULT_MAX_OUTPUT_EDGE),
    }


def _vector_capabilities(backend_id: str, caps: dict) -> dict:
    """Static ranges plus this deployment's defaults and limits."""
    configured = (CONFIG.get("backends") or {}).get(backend_id) or {}
    return {
        **caps["vector"],
        "default_temperature": configured.get("temperature", DEFAULT_TEMPERATURE),
        "max_new_tokens": configured.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS),
        "max_seconds": configured.get("max_seconds", DEFAULT_MAX_SECONDS),
    }


def _backend_capabilities(backend_id: str) -> dict:
    """Client-facing capability flags for one backend (see BACKEND_CAPABILITIES)."""
    caps = BACKEND_CAPABILITIES.get(backend_id, {})
    return {
        "media": caps.get("media", "image"),
        "cfg": "cfg" in caps,
        "cfg_experimental": caps.get("cfg_experimental", False),
        "seed": caps.get("seed", False),
        "steps": caps.get("steps", True),
        "negative_prompt": caps.get("negative_prompt", False),
        "schedulers": scheduler_names(caps.get("scheduler_family")),
        **({"upscale": _upscale_capabilities(backend_id, caps)} if "upscale" in caps else {}),
        **({"vector": _vector_capabilities(backend_id, caps)} if "vector" in caps else {}),
    }


def _request_extra(req) -> dict:
    """Optional per-request params (steps, lora, lora_scale, scheduler) for backend config."""
    extra: dict = {}
    if req.steps is not None:
        extra["steps"] = req.steps
    if req.scheduler is not None:
        extra["scheduler"] = req.scheduler
    if req.negative_prompt is not None:
        extra["negative_prompt"] = req.negative_prompt
    if req.lora is not None:
        extra["lora"] = req.lora
    if req.lora_scale is not None:
        extra["lora_scale"] = req.lora_scale
    return extra


def _build_backend_config(
    *,
    backend_id: str,
    size: Optional[str],
    output_size: Optional[int],
    true_cfg_scale: Optional[float],
    seed: Optional[int],
    quality: Optional[str],
    batch_id=None,
    output_file: Optional[str] = None,
    extra: dict | None = None,
) -> dict:
    """Build the config dict passed to backend.execute() from request params.

    Per-backend settings from config.yml (backends.<id>) form the base;
    request-derived values (size, quality, output_file) override them.
    """
    config = dict(CONFIG.get("backends", {}).get(backend_id, {}))
    # `lora` in the base config holds adapter *definitions* (loaded by the
    # backend at startup); per-request `lora` carries an adapter *name*.
    config.pop("lora", None)

    if extra:
        config.update(extra)

    if output_file:
        config["output_file"] = output_file

    if output_size is not None:
        config["max_output_size"] = output_size

    caps = BACKEND_CAPABILITIES.get(backend_id, {})
    if true_cfg_scale is not None and caps.get("cfg"):
        config[caps["cfg"]] = true_cfg_scale
    if seed is not None and caps.get("seed"):
        config["seed"] = seed

    negative_prompt = (config.pop("negative_prompt", None) or "").strip()
    if negative_prompt and caps.get("negative_prompt"):
        config["negative_prompt"] = negative_prompt

    scheduler = config.get("scheduler")
    if scheduler is not None:
        family = caps.get("scheduler_family")
        if family is None:
            config.pop("scheduler")
        elif scheduler != "default" and scheduler not in scheduler_names(family):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown scheduler '{scheduler}' for {backend_id} "
                    f"(available: default, {', '.join(scheduler_names(family))})"
                ),
            )
    # Parse size into width/height if provided
    parsed = parse_size(size)
    if parsed:
        width, height = ensure_divisible_by_16(*parsed)
        config["width"] = width
        config["height"] = height
    elif size:
        # Invalid size string — let the backend use its default
        pass

    # Map quality to remaster flag
    if quality == "high":
        config["remaster"] = True
    elif quality == "low":
        config["remaster"] = False
    # "standard", "medium", "auto", "hd" — don't set remaster

    if batch_id is not None:
        config["batch_id"] = batch_id

    return config


def _input_max_edge(media_paths: list[str]) -> Optional[int]:
    """Default max output edge from the first readable input image.

    Rounded to the nearest multiple of 16 and clamped to the API's allowed
    [256, 4096] range. Returns None if no dimensions can be read, in which
    case the backend's own default applies.
    """
    from PIL import Image

    for path in media_paths:
        try:
            with Image.open(path) as img:
                longest = max(img.width, img.height)
        except Exception:
            continue
        edge = round(longest / 16) * 16
        return min(4096, max(256, edge))
    return None


# Smaller than the image default (1024): video cost scales with pixels x frames.
DEFAULT_VIDEO_MATCH_EDGE = 640


def _match_source_size(keyframe: str, edge: Optional[int]) -> Optional[tuple[int, int]]:
    """Canvas for a video that follows its first keyframe's shape.

    Returns None when the keyframe cannot be read, so the backend's own default
    size applies (and the backend then rejects the unreadable keyframe itself).
    """
    from .backends.video.sizing import fit_longest_edge

    try:
        with PILImage.open(keyframe) as image:
            width, height = image.size
    except Exception:
        return None
    return fit_longest_edge(width, height, edge or DEFAULT_VIDEO_MATCH_EDGE)


def _write_input_image(
    image_bytes: bytes,
    temp_path: Path,
    *,
    resize: bool,
    max_input_edge: int,
) -> None:
    """Write input bytes, proportionally downsizing oversized images when enabled."""
    if not resize:
        temp_path.write_bytes(image_bytes)
        return

    with PILImage.open(BytesIO(image_bytes)) as image:
        if max(image.size) <= max_input_edge:
            temp_path.write_bytes(image_bytes)
            return

        image.thumbnail((max_input_edge, max_input_edge), PILImage.Resampling.LANCZOS)
        image.save(temp_path, format=image.format)


def _decode_audio_url(audio_url: str) -> bytes:
    """Bytes of a base64 data URL (raw base64 also accepted); never fetches URLs."""
    if audio_url.startswith("data:"):
        audio_url = audio_url.split(",", 1)[1]
    elif audio_url.startswith(("http://", "https://")):
        raise ValueError("external URLs are not supported")
    return base64.b64decode(audio_url, validate=True)


def _decode_image_url(image_url: str) -> bytes:
    """Decode a data URL or return raw bytes for a base64 string."""
    if image_url.startswith("data:"):
        # data:image/png;base64,...
        header, b64_data = image_url.split(",", 1)
        return base64.b64decode(b64_data)
    elif image_url.startswith("http://") or image_url.startswith("https://"):
        raise HTTPException(
            status_code=400,
            detail="External URLs are not supported for image input. Use base64 data URLs.",
        )
    else:
        # Assume it's a raw base64 string
        return base64.b64decode(image_url)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ssl_cert = SERVER_CONFIG.get("ssl_cert")
    ssl_key = SERVER_CONFIG.get("ssl_key")
    scheme = "https" if (ssl_cert and ssl_key) else "http"

    console.log("[green]Media server starting")
    console.log(f"  backend: {DEFAULT_BACKEND}")
    console.log(f"  temp_dir: {_TEMP_DIR}")
    console.log(
        f"  {scheme}://{SERVER_CONFIG.get('host', '0.0.0.0')}:{SERVER_CONFIG.get('port', 8100)}"
    )
    yield
    console.log("[yellow]Media server shutting down")
    # Release loaded backends so any child process they own (sd-server) goes too.
    _unload_backends()
    shutil.rmtree(_TEMP_DIR, ignore_errors=True)


app = FastAPI(
    title="ircawp Media Server",
    description="OpenAI-compatible image generation service for ircawp bot",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    #    allow_origins=["http://localhost:5173", "https://fortyseven.github.io/chit-v2/"],
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ──────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {"status": "ok", "backend": DEFAULT_BACKEND}


@app.get("/backends")
async def backends(media: Literal["image", "video", "audio", "upscale", "vector", "all"] = "image"):
    """Configured backends. Image backends by default, so existing clients never
    see a model they cannot drive; `?media=video`, `?media=audio`, `?media=upscale`,
    `?media=vector` or `?media=all` widens it."""
    configured = sorted(
        backend_id
        for backend_id in (CONFIG.get("backends") or {})
        if media == "all"
        or _backend_capabilities(backend_id)["media"] == media
    )
    return {
        "default": DEFAULT_BACKEND,
        "backends": configured,
        "capabilities": {
            backend_id: _backend_capabilities(backend_id) for backend_id in configured
        },
    }


@app.post("/backends/unload")
async def unload_backends():
    """Unload all loaded backends, freeing the model(s) from memory.

    The next generation will lazily re-load the backend. Rejects with 409
    if a generation is still in flight for the loaded backend(s).
    """
    if not _backend_cache:
        return {"unloaded": [], "message": "no backends loaded"}
    if _active_progress or _backend_in_use:
        raise HTTPException(
            status_code=409,
            detail="a generation is in flight — cancel it first",
        )

    return {"unloaded": _unload_backends()}


# ── LLM proxy ───────────────────────────────────────────────────
# All LLM inference (prompt rewriting, describe-images) is routed through
# here so the browser never talks to the LLM endpoint directly. Credentials
# live in config.yml (`llm` section), never in the frontend.


async def _llm_chat_completions(messages: list[dict]) -> str:
    """Call the configured OpenAI-compatible chat endpoint, return completion text."""
    endpoint = (LLM_CONFIG.get("endpoint") or "").strip()
    api_key = (LLM_CONFIG.get("api_key") or "").strip()
    if not endpoint:
        raise HTTPException(
            status_code=503,
            detail="LLM endpoint is not configured (config.yml: llm.endpoint)",
        )
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="LLM API key is not configured (config.yml: llm.api_key)",
        )

    completion_url = (
        endpoint
        if endpoint.endswith("/chat/completions")
        else f"{endpoint.rstrip('/')}/chat/completions"
    )
    body = {"messages": messages}
    model = (LLM_CONFIG.get("model") or "").strip()
    if model:
        body["model"] = model

    verify = LLM_CONFIG.get("ssl_verify", True)
    timeout = LLM_CONFIG.get("timeout", 300)
    try:
        async with httpx.AsyncClient(
            verify=verify,
            timeout=httpx.Timeout(float(timeout)),
        ) as client:
            response = await client.post(
                completion_url,
                json=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
    except httpx.HTTPError as e:
        console.log(f"[red]LLM request to {completion_url} failed: {e}")
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")

    try:
        data = response.json()
    except (httpx.DecodingError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"LLM response was not JSON: {e}")
    if response.status_code >= 400:
        detail = (data.get("detail") if isinstance(data, dict) else None) or str(data)
        raise HTTPException(
            status_code=response.status_code,
            detail=f"LLM endpoint error ({response.status_code}): {detail}",
        )

    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as e:
        raise HTTPException(status_code=502, detail=f"LLM response was malformed: {e}")


@app.post("/prompt/rewrite")
async def prompt_rewrite(req: PromptRewriteRequest):
    """Proxy an LLM call (prompt rewrite / describe-images) to the
    configured endpoint and return the completion text."""
    from app.prompt_prompts import system_prompt_for

    if req.mode == "describe" and not req.images:
        raise HTTPException(
            status_code=400, detail="mode 'describe' requires at least one image"
        )
    if req.mode in ("generate", "edit") and not (req.prompt or "").strip():
        raise HTTPException(
            status_code=400, detail=f"mode '{req.mode}' requires a prompt"
        )
    if req.mode == "edit" and not req.images:
        raise HTTPException(
            status_code=400, detail="mode 'edit' requires at least one image"
        )

    # Build the user message: text (if any) + images in upload order,
    # matching the content shape the frontend used to send directly.
    user_content: list[dict] = []
    if req.mode != "describe" and (req.prompt or "").strip():
        user_content.append({"type": "text", "text": req.prompt.strip()})
    user_content.extend(
        {"type": "image_url", "image_url": {"url": img.image_url}}
        for img in req.images
        if img.image_url
    )

    messages = [
        {"role": "system", "content": system_prompt_for(req.mode)},
        {"role": "user", "content": user_content},
    ]
    text = await _llm_chat_completions(messages)
    return {"prompt": text}


@app.post("/audio/cancellations/{request_id}", status_code=202)
@app.post("/videos/cancellations/{request_id}", status_code=202)
@app.post("/images/cancellations/{request_id}", status_code=202)
async def cancel_image_request(request_id: str):
    cancellation_event = _active_cancellations.get(request_id)
    if cancellation_event is None:
        raise HTTPException(status_code=404, detail="Request not found")
    cancellation_event.set()
    return {"request_id": request_id, "status": "cancelling"}


@app.get("/audio/progress/{request_id}")
@app.get("/videos/progress/{request_id}")
@app.get("/images/progress/{request_id}")
async def get_image_progress(request_id: str):
    progress_state = _active_progress.get(request_id)
    if progress_state is None:
        raise HTTPException(status_code=404, detail="Request not found")
    return {"request_id": request_id, **progress_state}


# ── POST /images/generations ────────────────────────────────────


@app.post("/images/generations", response_model=ImagesResponse)
async def images_generations(req: ImageGenerationRequest) -> ImagesResponse:
    """Create images from a text prompt (OpenAI-compatible)."""
    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt is required")

    backend_id = req.model or DEFAULT_BACKEND
    _reject_non_image_backend(backend_id)
    n = req.n

    # Validate n cap
    if n > 4:
        raise HTTPException(status_code=400, detail="n must be between 1 and 4")

    cancellation_event = _register_cancellation(req.request_id)
    progress_state = _register_progress(req.request_id, n)
    _acquire_backend(backend_id)
    try:
        try:
            backend = get_backend(backend_id)
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Backend '{backend_id}' failed to load: {e}")
            raise HTTPException(status_code=500, detail=f"Backend load failed: {e}")

        results = []

        for i in range(n):
            batch_id = i if n > 1 else None
            output_file = str(_new_temp_file())
            config = _build_backend_config(
                backend_id=backend_id,
                size=req.size,
                output_size=req.output_size,
                true_cfg_scale=req.true_cfg_scale,
                seed=req.seed,
                quality=req.quality,
                batch_id=batch_id,
                output_file=output_file,
                extra=_request_extra(req),
            )
            config["cancellation_event"] = cancellation_event
            if progress_state is not None:
                progress_state.update(image_index=i, step=0, total_steps=0)
            config["progress_state"] = progress_state

            console.log(
                f"[cyan]Generating ({i + 1}/{n}) with {backend_id}"
                + (f": {req.prompt}" if req.verbose else "")
            )

            try:
                result = await asyncio.to_thread(
                    backend.execute,
                    prompt=req.prompt.strip(),
                    config=config,
                    media=[],
                )

                # Handle both (path, prompt) tuple and single path return
                if isinstance(result, tuple):
                    image_path, final_prompt = result
                else:
                    image_path = result
                    final_prompt = None

                console.log(f"[green]Generated ({i + 1}/{n})")

                img = _image_to_response(image_path, final_prompt)
                results.append(img)

                # Remove temp file — image is already encoded in the response
                Path(image_path).unlink(missing_ok=True)

            except GenerationCancelled:
                Path(output_file).unlink(missing_ok=True)
                raise HTTPException(status_code=409, detail="Generation cancelled")
            except HTTPException:
                raise
            except Exception as e:
                console.log(f"[red]Generation ({i + 1}/{n}) failed: {e}")
                Path(output_file).unlink(missing_ok=True)
                raise HTTPException(status_code=500, detail=str(e))

        return ImagesResponse(
            created=int(time.time()),
            data=results,
        )
    finally:
        _release_backend(backend_id)
        _unregister_cancellation(req.request_id, cancellation_event)
        _unregister_progress(req.request_id)


# ── POST /videos/generations ────────────────────────────────────


@app.post("/videos/generations", response_model=VideosResponse)
async def videos_generations(req: VideoGenerationRequest) -> VideosResponse:
    """Create a video (with audio) from a prompt and optional first/last keyframes.

    Like the image routes this holds the request open for the whole generation;
    poll /videos/progress/{request_id} and cancel via /videos/cancellations/{id}
    using the `request_id` you supplied. The MP4 is served from the returned URL.
    """
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt is required")

    backend_id = req.model or _default_backend_for("video")
    if not _is_video_backend(backend_id):
        raise HTTPException(
            status_code=400,
            detail=f"'{backend_id}' is not a video backend — use /images/generations",
        )

    cancellation_event = _register_cancellation(req.request_id)
    progress_state = _register_progress(req.request_id, 1)
    temp_dir = Path(tempfile.mkdtemp())
    output_file = None
    _acquire_backend(backend_id)
    try:
        try:
            backend = get_backend(backend_id)
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Backend '{backend_id}' failed to load: {e}")
            raise HTTPException(status_code=500, detail=f"Backend load failed: {e}")

        keyframes = []
        for index, img_ref in enumerate(req.images):
            if not img_ref.image_url:
                continue
            keyframe = temp_dir / f"keyframe_{index}.png"
            keyframe.write_bytes(_decode_image_url(img_ref.image_url))
            keyframes.append(str(keyframe))

        output_file = str(_new_video_file())
        extra = {"steps": req.steps} if req.steps is not None else None
        config = _build_backend_config(
            backend_id=backend_id,
            size=req.size,
            output_size=req.output_size,
            true_cfg_scale=None,
            seed=req.seed,
            quality=None,
            output_file=output_file,
            extra=extra,
        )
        if not req.size and keyframes:
            # Match source: the first keyframe's shape at the requested edge.
            # Decided here, not in the backend, because `config` already holds
            # the backend's configured width/height as defaults.
            matched = _match_source_size(keyframes[0], config.get("max_output_size"))
            if matched:
                config["width"], config["height"] = matched
        if req.frames is not None:
            config["frames"] = req.frames
        elif req.seconds is not None:
            # A request's length outranks the backend's configured default frames.
            config.pop("frames", None)
            config["seconds"] = req.seconds
        config["cancellation_event"] = cancellation_event
        config["progress_state"] = progress_state

        console.log(
            f"[cyan]Generating video with {backend_id}"
            + (f": {req.prompt}" if req.verbose else "")
        )
        try:
            result = await asyncio.to_thread(
                backend.execute,
                prompt=req.prompt.strip(),
                config=config,
                media=keyframes,
            )
        except GenerationCancelled:
            Path(output_file).unlink(missing_ok=True)
            raise HTTPException(status_code=409, detail="Generation cancelled")
        except Exception as e:
            console.log(f"[red]Video generation failed: {e}")
            Path(output_file).unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=str(e))

        video_path, final_prompt = result if isinstance(result, tuple) else (result, None)
        console.log("[green]Generated video")
        _prune_videos()
        return VideosResponse(
            created=int(time.time()),
            data=[
                Video(
                    url=f"/videos/files/{Path(video_path).name}",
                    revised_prompt=final_prompt,
                )
            ],
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        _release_backend(backend_id)
        _unregister_cancellation(req.request_id, cancellation_event)
        _unregister_progress(req.request_id)


@app.get("/videos/files/{name}")
async def get_video_file(name: str):
    """Serve a generated MP4 by the name in a /videos/generations response."""
    if not _VIDEO_NAME.fullmatch(name):
        raise HTTPException(status_code=404, detail="Video not found")
    path = _video_dir() / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(path, media_type="video/mp4")


# ── POST /audio/speech ──────────────────────────────────────────


def _audio_backend(model: Optional[str]) -> tuple[str, object]:
    """Resolve and load the audio backend a voice route addresses."""
    backend_id = model or _default_backend_for("audio")
    if not _is_audio_backend(backend_id):
        raise HTTPException(status_code=400, detail=f"'{backend_id}' is not an audio backend")
    try:
        return backend_id, get_backend(backend_id)
    except HTTPException:
        raise
    except Exception as e:
        console.log(f"[red]Backend '{backend_id}' failed to load: {e}")
        raise HTTPException(status_code=500, detail=f"Backend load failed: {e}")


@app.get("/audio/voices")
async def audio_voices(model: Optional[str] = None):
    """Voices an audio backend offers, as an OpenAI-style list.

    Cloned voices (see POST /audio/voices) carry `custom: true` and a `name`.
    """
    backend_id, backend = _audio_backend(model)
    return {
        "object": "list",
        "model": backend_id,
        "default": backend.default_voice,
        "data": [{"id": voice, "object": "voice"} for voice in backend.voices()]
        + [
            {"id": v["id"], "object": "voice", "name": v["name"], "custom": True}
            for v in backend.custom_voices()
        ],
    }


# A 30 s sample is ~1.4 MB as WAV; this leaves room for lossless and long files.
MAX_VOICE_SAMPLE_BYTES = 25 * 1024 * 1024


@app.post("/audio/voices")
async def audio_voice_create(req: VoiceCreateRequest):
    """Clone a voice from an uploaded sample; use the returned id as `voice`.

    The id is a hash of the sample, so repeating the call is cheap and returns
    the same id. Cloned voices live in memory only (newest few are kept), so
    clients should register right before use rather than store the id.
    """
    backend_id, backend = _audio_backend(req.model)
    try:
        audio = _decode_audio_url(req.audio)
    except Exception:
        raise HTTPException(status_code=400, detail="audio must be a base64 data URL")
    if not audio or len(audio) > MAX_VOICE_SAMPLE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"audio sample must be 1 byte to {MAX_VOICE_SAMPLE_BYTES // 2**20} MB",
        )
    try:
        voice = await asyncio.to_thread(backend.add_voice, audio, req.name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        console.log(f"[red]Voice creation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    return {"object": "voice", **voice, "model": backend_id}


@app.post("/v1/audio/speech")
@app.post("/audio/speech")
async def audio_speech(req: SpeechRequest) -> Response:
    """Text-to-speech, mirroring OpenAI's POST /v1/audio/speech.

    The response body is the audio itself (no JSON envelope), with a matching
    Content-Type. Poll /audio/progress/{request_id} and cancel via
    /audio/cancellations/{id} using the `request_id` you supplied.
    """
    text = req.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="input is required")
    if req.stream_format == "sse":
        raise HTTPException(
            status_code=400, detail="stream_format 'sse' is not supported; use 'audio'"
        )

    backend_id = req.model or _default_backend_for("audio")
    if not _is_audio_backend(backend_id):
        raise HTTPException(
            status_code=400,
            detail=f"'{backend_id}' is not an audio backend",
        )

    cancellation_event = _register_cancellation(req.request_id)
    progress_state = _register_progress(req.request_id, 1)
    temp_dir = Path(tempfile.mkdtemp())
    _acquire_backend(backend_id)
    try:
        try:
            backend = get_backend(backend_id)
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Backend '{backend_id}' failed to load: {e}")
            raise HTTPException(status_code=500, detail=f"Backend load failed: {e}")

        voice = req.voice_id
        if voice is not None and not backend.has_voice(voice):
            raise HTTPException(
                status_code=400,
                detail=f"Unknown voice '{voice}' (available: {', '.join(backend.voices())})",
            )

        output_file = str(temp_dir / "speech.wav")
        config = _build_backend_config(
            backend_id=backend_id,
            size=None,
            output_size=None,
            true_cfg_scale=None,
            seed=req.seed,
            quality=None,
            output_file=output_file,
            extra={"voice": voice} if voice else None,
        )
        config["cancellation_event"] = cancellation_event
        config["progress_state"] = progress_state

        console.log(
            f"[cyan]Speaking {len(text)} chars with {backend_id}"
            + (f": {text}" if req.verbose else "")
        )
        try:
            result = await asyncio.to_thread(
                backend.execute, prompt=text, config=config, media=[]
            )
            wav_path = result[0] if isinstance(result, tuple) else result
            audio = await asyncio.to_thread(
                encode_speech, wav_path, req.response_format, req.speed
            )
        except GenerationCancelled:
            raise HTTPException(status_code=409, detail="Generation cancelled")
        except Exception as e:
            console.log(f"[red]Speech generation failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

        console.log("[green]Generated speech")
        return Response(content=audio, media_type=media_type(req.response_format))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        _release_backend(backend_id)
        _unregister_cancellation(req.request_id, cancellation_event)
        _unregister_progress(req.request_id)


# ── POST /images/edits ──────────────────────────────────────────


@app.post("/images/edits", response_model=ImagesResponse)
async def images_edits(req: ImageEditRequest) -> ImagesResponse:
    """Create edited/extended images from input images + prompt (OpenAI-compatible)."""
    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt is required")

    if not req.images:
        raise HTTPException(
            status_code=400, detail="At least one input image is required"
        )

    backend_id = req.model or DEFAULT_BACKEND
    _reject_non_image_backend(backend_id)
    n = req.n

    if n > 4:
        raise HTTPException(status_code=400, detail="n must be between 1 and 4")

    cancellation_event = _register_cancellation(req.request_id)
    progress_state = _register_progress(req.request_id, n)
    # Decode input images to temp files
    temp_dir = Path(tempfile.mkdtemp())
    temp_media_paths = []
    _acquire_backend(backend_id)
    try:
        try:
            backend = get_backend(backend_id)
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Backend '{backend_id}' failed to load: {e}")
            raise HTTPException(status_code=500, detail=f"Backend load failed: {e}")

        backend_config = CONFIG.get("backends", {}).get(backend_id, {})
        max_input_edge = backend_config.get("max_input_edge", 1440)

        for img_ref in req.images:
            if not img_ref.image_url:
                continue

            image_bytes = _decode_image_url(img_ref.image_url)
            temp_path = temp_dir / f"input_{len(temp_media_paths)}.png"
            _write_input_image(
                image_bytes,
                temp_path,
                resize=req.resize_input_images,
                max_input_edge=max_input_edge,
            )
            temp_media_paths.append(str(temp_path))

        if not temp_media_paths:
            raise HTTPException(
                status_code=400, detail="No valid input images provided"
            )

        # Blank output size: match the input image's native longest edge.
        output_size = req.output_size
        if output_size is None:
            output_size = _input_max_edge(temp_media_paths)

        results = []

        for i in range(n):
            batch_id = i if n > 1 else None
            output_file = str(_new_temp_file())
            config = _build_backend_config(
                backend_id=backend_id,
                size=req.size,
                output_size=output_size,
                true_cfg_scale=req.true_cfg_scale,
                seed=req.seed,
                quality=req.quality,
                batch_id=batch_id,
                output_file=output_file,
                extra=_request_extra(req),
            )
            config["cancellation_event"] = cancellation_event
            if progress_state is not None:
                progress_state.update(image_index=i, step=0, total_steps=0)
            config["progress_state"] = progress_state

            console.log(
                f"[cyan]Editing ({i + 1}/{n}) with {backend_id}"
                + (f": {req.prompt}" if req.verbose else "")
            )

            try:
                result = await asyncio.to_thread(
                    backend.execute,
                    prompt=req.prompt.strip(),
                    config=config,
                    media=temp_media_paths,
                )

                if isinstance(result, tuple):
                    image_path, final_prompt = result
                else:
                    image_path = result
                    final_prompt = None

                console.log(f"[green]Edited ({i + 1}/{n})")

                img = _image_to_response(image_path, final_prompt)
                results.append(img)

                # Remove temp file — image is already encoded in the response
                Path(image_path).unlink(missing_ok=True)

            except GenerationCancelled:
                Path(output_file).unlink(missing_ok=True)
                raise HTTPException(status_code=409, detail="Generation cancelled")
            except HTTPException:
                raise
            except Exception as e:
                console.log(f"[red]Edit ({i + 1}/{n}) failed: {e}")
                Path(output_file).unlink(missing_ok=True)
                raise HTTPException(status_code=500, detail=str(e))

        return ImagesResponse(
            created=int(time.time()),
            data=results,
        )

    finally:
        # Cleanup input temp files
        shutil.rmtree(temp_dir, ignore_errors=True)
        _release_backend(backend_id)
        _unregister_cancellation(req.request_id, cancellation_event)
        _unregister_progress(req.request_id)


@app.post("/images/upscales", response_model=ImagesResponse)
async def images_upscales(req: ImageUpscaleRequest) -> ImagesResponse:
    """Upscale or enhance one image (no prompt). Returns the same ImagesResponse
    as the other image routes; the output is always an RGB PNG (alpha is dropped).

    Held open for the whole job; progress is reported per tile at
    /images/progress/{request_id} and cancellation works like the other routes.
    """
    if not req.image.image_url:
        raise HTTPException(status_code=400, detail="An input image is required")

    backend_id = req.model or _default_backend_for("upscale")
    if _backend_media(backend_id) != "upscale":
        raise HTTPException(
            status_code=400,
            detail=f"'{backend_id}' is not an upscaler — "
            f"use {MEDIA_ROUTES.get(_backend_media(backend_id), '/images/generations')}",
        )

    backend_config = CONFIG.get("backends", {}).get(backend_id, {})
    factor = req.upscale_factor or backend_config.get(
        "upscale_factor", DEFAULT_UPSCALE_FACTOR
    )
    image_bytes = _decode_image_url(req.image.image_url)
    try:
        with PILImage.open(BytesIO(image_bytes)) as source:
            width, height = source.size
    except Exception:
        raise HTTPException(status_code=400, detail="Input is not a readable image")
    # Checked before the (slow) model load so an oversized request fails fast.
    try:
        validate_output_size(
            width,
            height,
            factor,
            backend_config.get("max_output_edge", DEFAULT_MAX_OUTPUT_EDGE),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    cancellation_event = _register_cancellation(req.request_id)
    progress_state = _register_progress(req.request_id, 1)
    temp_dir = Path(tempfile.mkdtemp())
    output_file = str(_new_temp_file())
    _acquire_backend(backend_id)
    try:
        try:
            backend = get_backend(backend_id)
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Backend '{backend_id}' failed to load: {e}")
            raise HTTPException(status_code=500, detail=f"Backend load failed: {e}")

        input_path = temp_dir / "input.png"
        input_path.write_bytes(image_bytes)

        extra: dict = {}
        if req.upscale_factor is not None:
            extra["upscale_factor"] = req.upscale_factor
        if req.creativity is not None:
            extra["creativity"] = req.creativity
        config = _build_backend_config(
            backend_id=backend_id,
            size=None,
            output_size=None,
            true_cfg_scale=None,
            seed=None,
            quality=None,
            output_file=output_file,
            extra=extra,
        )
        config["cancellation_event"] = cancellation_event
        if progress_state is not None:
            progress_state.update(image_index=0, step=0, total_steps=0)
        config["progress_state"] = progress_state

        console.log(
            f"[cyan]Upscaling {width}x{height} x{factor} with {backend_id}"
            + (f" (creativity {req.creativity})" if req.verbose else "")
        )
        try:
            result = await asyncio.to_thread(
                backend.execute, prompt="", config=config, media=[str(input_path)]
            )
            image_path = result[0] if isinstance(result, tuple) else result
            console.log("[green]Upscaled")
            return ImagesResponse(
                created=int(time.time()), data=[_image_to_response(image_path)]
            )
        except GenerationCancelled:
            raise HTTPException(status_code=409, detail="Generation cancelled")
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Upscale failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(output_file).unlink(missing_ok=True)
        shutil.rmtree(temp_dir, ignore_errors=True)
        _release_backend(backend_id)
        _unregister_cancellation(req.request_id, cancellation_event)
        _unregister_progress(req.request_id)


@app.post("/images/vectorizations", response_model=VectorizationsResponse)
async def images_vectorizations(req: ImageVectorizeRequest) -> VectorizationsResponse:
    """Vectorize one image into an SVG (no prompt). Returns the sanitized SVG
    plus a PNG preview of it and the source image's size.

    Held open for the whole job. Progress is polled at /images/progress/{request_id}
    and counts generated tokens against the `max_new_tokens` limit, an upper bound:
    generation stops early once the SVG is complete, so progress may never reach
    100%. Cancellation works like the other routes.
    """
    if not req.image.image_url:
        raise HTTPException(status_code=400, detail="An input image is required")

    backend_id = req.model or _default_backend_for("vector")
    if _backend_media(backend_id) != "vector":
        raise HTTPException(
            status_code=400,
            detail=f"'{backend_id}' is not a vectorizer — "
            f"use {MEDIA_ROUTES.get(_backend_media(backend_id), '/images/generations')}",
        )

    # Everything is validated before the (slow) model load.
    try:
        image_bytes = _decode_image_url(req.image.image_url)
    except HTTPException:
        raise
    except ValueError:  # includes binascii.Error
        raise HTTPException(status_code=400, detail="Input image is not valid base64")
    try:
        with PILImage.open(BytesIO(image_bytes)) as source:
            width, height = ImageOps.exif_transpose(source).size
    except Exception:
        raise HTTPException(status_code=400, detail="Input is not a readable image")

    cancellation_event = _register_cancellation(req.request_id)
    progress_state = _register_progress(req.request_id, 1)
    temp_dir = Path(tempfile.mkdtemp())
    output_file = str(_new_temp_file(".svg"))
    _acquire_backend(backend_id)
    try:
        try:
            backend = get_backend(backend_id)
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Backend '{backend_id}' failed to load: {e}")
            raise HTTPException(status_code=500, detail=f"Backend load failed: {e}")

        input_path = temp_dir / "input.png"
        input_path.write_bytes(image_bytes)

        extra: dict = {}
        if req.temperature is not None:
            extra["temperature"] = req.temperature
        config = _build_backend_config(
            backend_id=backend_id,
            size=None,
            output_size=None,
            true_cfg_scale=None,
            seed=None,
            quality=None,
            output_file=output_file,
            extra=extra,
        )
        config["cancellation_event"] = cancellation_event
        if progress_state is not None:
            progress_state.update(image_index=0, step=0, total_steps=0)
        config["progress_state"] = progress_state

        console.log(
            f"[cyan]Vectorizing {width}x{height} with {backend_id}"
            + (
                f" (temperature {req.temperature})"
                if req.verbose and req.temperature is not None
                else ""
            )
        )
        try:
            await asyncio.to_thread(
                backend.execute, prompt="", config=config, media=[str(input_path)]
            )
            # The HTTP layer ships these bytes to browsers: sanitize again rather
            # than trust whatever file the backend left behind.
            try:
                raw_svg = Path(output_file).read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raise VectorizationFailed("backend output is not valid UTF-8 text")
            svg = svgtools.sanitize_svg(raw_svg)
            preview = await asyncio.to_thread(svgtools.render_preview, svg, 1024)
            console.log("[green]Vectorized")
            return VectorizationsResponse(
                created=int(time.time()),
                data=[
                    VectorizedImage(
                        svg=svg,
                        b64_json=base64.b64encode(preview).decode("ascii"),
                        width=width,
                        height=height,
                    )
                ],
            )
        except VectorizationFailed as e:
            console.log(f"[yellow]Vectorization failed: {e}")
            raise HTTPException(status_code=422, detail=str(e))
        except GenerationCancelled:
            raise HTTPException(status_code=409, detail="Generation cancelled")
        except HTTPException:
            raise
        except Exception as e:
            console.log(f"[red]Vectorization failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(output_file).unlink(missing_ok=True)
        shutil.rmtree(temp_dir, ignore_errors=True)
        _release_backend(backend_id)
        _unregister_cancellation(req.request_id, cancellation_event)
        _unregister_progress(req.request_id)


# ── Static Frontend Mount ───────────────────────────────────────
# Serve the built Svelte frontend (media-server/frontend/dist) at `/`.
# Mounted AFTER all API routes so API routes take precedence.
_FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
else:
    console.log(
        f"[yellow]Frontend dist not found at {_FRONTEND_DIST} — serving API only"
    )


# ── CLI Entry Point ─────────────────────────────────────────────


def start():
    """CLI entry point."""
    import uvicorn

    ssl_cert = SERVER_CONFIG.get("ssl_cert")
    ssl_key = SERVER_CONFIG.get("ssl_key")

    # Expand ~ in paths — YAML stores them literally, ssl module won't
    if ssl_cert:
        ssl_cert = os.path.expanduser(ssl_cert)
    if ssl_key:
        ssl_key = os.path.expanduser(ssl_key)

    config = uvicorn.Config(
        app=app,
        host=SERVER_CONFIG.get("host", "0.0.0.0"),
        port=SERVER_CONFIG.get("port", 8100),
        ssl_certfile=ssl_cert or None,
        ssl_keyfile=ssl_key or None,
    )

    server = uvicorn.Server(config)
    server.run()


if __name__ == "__main__":
    start()

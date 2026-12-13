"""Unlimited-SVG (baidu): raster image in, SVG out, 6.7 GB bf16 vision-language model.

A vectorizer, not a generator: it takes exactly one input image and no prompt. The
runtime is vendored in `unlimited_svg/` (patched for transformers 5.x, see its
PATCHES.md); weights are a local bundle in `models/unlimited-svg`. The model draws on a
2048-square gray-padded canvas and answers with raw text; `svgtools` prepares that input,
extracts the SVG, makes it safe to serve and crops it back to the source aspect ratio.
"""

import logging
import math
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from ..MediaBackend import MediaBackend
from . import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_SECONDS,
    DEFAULT_TEMPERATURE,
    VectorizationFailed,
)
from .svgtools import PAD_SIZE, extract_svg, fit_to_source, partial_svg, prepare_input, sanitize_svg

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "unlimited-svg"

PROMPT = "<image> SVG:"
MIN_NEW_TOKENS = 256
MAX_NEW_TOKENS = DEFAULT_MAX_NEW_TOKENS  # the model README's budget; long drawings really use it
PROGRESS_EVERY = 16  # tokens between progress updates (the first token always reports)
SNAPSHOT_EVERY = 32  # tokens between live-preview SVG snapshots (decoding the text so far is not free)


def _max_new_tokens(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_NEW_TOKENS <= value <= MAX_NEW_TOKENS:
        raise ValueError(f"{name} must be an integer from {MIN_NEW_TOKENS} to {MAX_NEW_TOKENS}, got {value!r}")
    return value


def _temperature(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number from 0 to 1 (0 = greedy), got {value!r}")
    return value


def _max_seconds(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        raise ValueError(f"{name} must be a positive number of seconds, got {value!r}")
    return value


class ProgressTracker(LogitsProcessor):
    """Counts generated tokens, reports progress and observes cancellation. Never edits scores.

    Every `SNAPSHOT_EVERY` tokens it also decodes what has been generated so far and
    publishes the drawable part as `progress_state["partial_svg"]` (sanitized, closed,
    cropped to the source aspect ratio; absent until something is drawable). The shared
    progress endpoint serves it, which powers the web UI's live preview. Snapshots need
    both `tokenizer` and `source_size` (width, height); a failing snapshot is skipped and
    never affects generation.
    """

    def __init__(self, backend: MediaBackend, config: dict, max_new_tokens: int, tokenizer=None, source_size=None):
        self.backend = backend
        self.config = config
        self.max_new_tokens = max_new_tokens
        self.tokenizer = tokenizer
        self.source_size = source_size
        self.count = 0
        self.prompt_len = None
        self.last_svg = None

    def __call__(self, input_ids, scores):
        self.count += 1
        self.backend.raise_if_cancelled(self.config)
        if self.prompt_len is None:
            self.prompt_len = input_ids.shape[-1]  # the first call sees only the prompt
        progress_state = self.config.get("progress_state")
        if progress_state is not None:
            if self.count == 1 or self.count % PROGRESS_EVERY == 0:
                progress_state["step"] = self.count
                progress_state["total_steps"] = self.max_new_tokens
            if self.count % SNAPSHOT_EVERY == 0 and self.tokenizer is not None and self.source_size is not None:
                self._publish_snapshot(progress_state, input_ids)
        return scores

    def _publish_snapshot(self, progress_state: dict, input_ids) -> None:
        try:
            ids = input_ids[0, self.prompt_len:].tolist()
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            svg = partial_svg(text, *self.source_size)
            if svg is not None and svg != self.last_svg:
                progress_state["partial_svg"] = svg
                self.last_svg = svg
        except Exception:
            log.debug("live SVG snapshot skipped", exc_info=True)


class TimeLimit(StoppingCriteria):
    """Stops generation once `max_seconds` have passed since construction (None = never)."""

    def __init__(self, max_seconds: float | None, clock=time.monotonic):
        self.clock = clock
        self.deadline = None if max_seconds is None else clock() + max_seconds
        self.timed_out = False

    def __call__(self, input_ids, scores, **kwargs):
        if self.deadline is not None and self.clock() > self.deadline:
            self.timed_out = True
        return torch.full((input_ids.shape[0],), self.timed_out, dtype=torch.bool, device=input_ids.device)


class unlimitedsvg(MediaBackend):
    def __init__(self, backend_config: dict = {}):
        super().__init__(dict(backend_config))
        cfg = self.backend_config

        # Validated before any GPU work so a typo never starts a 6.7 GB load.
        self.model_dir = self._resolve_model_dir(cfg.get("model"))
        self.default_max_new_tokens = _max_new_tokens("max_new_tokens", cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        self.default_temperature = _temperature("temperature", cfg.get("temperature", DEFAULT_TEMPERATURE))
        self.max_seconds = _max_seconds("max_seconds", cfg.get("max_seconds", DEFAULT_MAX_SECONDS))

        self.model = None
        self.tokenizer = None
        self._load()

    @staticmethod
    def _resolve_model_dir(value) -> Path:
        if value is None:
            path = DEFAULT_MODEL_DIR
        else:
            text = str(value)
            if "://" in text:
                raise ValueError(f"model must be a local directory, not a URL: {text!r}")
            # Relative paths resolve against the server's working directory.
            path = Path(text).expanduser().resolve()
        missing = [name for name in ("config.json", "tokenizer.json") if not (path / name).is_file()]
        if not any(path.glob("*.safetensors")):
            missing.append("*.safetensors weights")
        if missing:
            raise FileNotFoundError(f"Unlimited-SVG bundle at {path} is missing {', '.join(missing)}")
        return path

    def _load(self) -> None:
        from .unlimited_svg import runtime

        self.model, self.tokenizer = runtime.load(self.model_dir)

    def dispose(self) -> None:
        self.tokenizer = None
        super().dispose()

    def execute(self, prompt: str = "", config: dict = {}, batch_id=None, media=[]):
        if len(media) != 1:
            raise ValueError(f"a vectorizer takes exactly one input image, got {len(media)}")
        # Per-request values override the backend config; None means "not given".
        max_new_tokens = _max_new_tokens("max_new_tokens", self._given(config, "max_new_tokens", self.default_max_new_tokens))
        temperature = _temperature("temperature", self._given(config, "temperature", self.default_temperature))
        self.raise_if_cancelled(config)

        with Image.open(media[0]) as source:
            upright = ImageOps.exif_transpose(source)
            width, height = upright.size
            padded = prepare_input(upright, PAD_SIZE)

        tracker = ProgressTracker(
            self, config, max_new_tokens, tokenizer=self.tokenizer, source_size=(width, height)
        )
        generation_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
        if temperature > 0:
            generation_kwargs.update(do_sample=True, temperature=temperature)

        with tempfile.TemporaryDirectory(prefix="unlimitedsvg_") as scratch:
            image_file = Path(scratch) / "input.png"
            output_path = Path(scratch) / "output"
            output_path.mkdir()
            padded.save(image_file, format="PNG")

            limit = TimeLimit(self.max_seconds)
            generation_kwargs["logits_processor"] = LogitsProcessorList([tracker])
            generation_kwargs["stopping_criteria"] = StoppingCriteriaList([limit])
            with torch.inference_mode():
                raw = self.model.infer(
                    self.tokenizer,
                    prompt=PROMPT,
                    image_file=str(image_file),
                    output_path=str(output_path),
                    base_size=PAD_SIZE,
                    image_size=PAD_SIZE,
                    crop_mode=False,
                    eval_mode=True,
                    generation_kwargs=generation_kwargs,
                )

        svg = self._extract(raw, limit, max_new_tokens)
        svg = fit_to_source(sanitize_svg(svg), width, height, PAD_SIZE)

        output_file = Path(config.get("output_file") or PROJECT_ROOT / "tmp" / "unlimitedsvg_output.svg")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(svg, encoding="utf-8")
        self.last_imagegen_prompt = None
        return str(output_file)

    @staticmethod
    def _given(config: dict, key: str, default):
        value = config.get(key)
        return default if value is None else value

    def _extract(self, raw: str, limit: TimeLimit, max_new_tokens: int) -> str:
        try:
            return extract_svg(raw)
        except VectorizationFailed as exc:
            if "<svg" not in raw.lower():
                raise
            why = "the time limit was hit" if limit.timed_out else "the output was cut off"
            raise VectorizationFailed(
                f"{exc}: {why}; raise max_new_tokens (now {max_new_tokens}) "
                f"or max_seconds (now {self.max_seconds:g}) and retry"
            ) from exc

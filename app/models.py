"""Pydantic models for the OpenAI-compatible images API."""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


InferenceSteps = Annotated[int, Field(ge=1, le=100)]


# ── Request Models ──────────────────────────────────────────────


class ImageRef(BaseModel):
    """A reference to an input image (base64 data URL)."""

    image_url: Optional[str] = None

    def __bool__(self):
        return self.image_url is not None


class ImageGenerationRequest(BaseModel):
    """Request body for POST /images/generations."""

    request_id: Optional[str] = Field(
        None, description="Optional identifier used to cancel this request."
    )
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32000,
        description="Text description of the desired image(s).",
    )
    model: Optional[str] = Field(
        None,
        description="Backend/model to use (e.g. 'flux2klein'). Defaults to server default.",
    )
    steps: Optional[InferenceSteps] = Field(
        None, description="Number of inference steps (1-100)."
    )
    n: int = Field(1, ge=1, le=4, description="Number of images to generate (1-4).")
    size: Optional[str] = Field(
        None, description="Image size as 'WIDTHxHEIGHT', e.g. '1024x1024'."
    )
    output_size: Optional[int] = Field(
        None,
        ge=256,
        le=4096,
        description="Maximum output edge in pixels, preserving the selected aspect ratio.",
    )
    true_cfg_scale: Optional[float] = Field(
        None,
        ge=0,
        description=(
            "Optional classifier-free guidance scale, forwarded to the "
            "backend's native guidance parameter (model default applies when "
            "omitted). Experimental on CFG-free distillations (hyper_sdxl, "
            "zimageturbo)."
        ),
    )
    seed: Optional[int] = Field(
        None,
        ge=0,
        le=4294967295,
        description="Optional deterministic generation seed (all backends).",
    )
    quality: Optional[Literal["standard", "hd", "low", "medium", "high", "auto"]] = (
        Field(
            None, description="Image quality. Maps to remaster flag for our backends."
        )
    )
    lora: Optional[str] = Field(
        None,
        description="Optional LoRA adapter name for backends that support LoRA "
        "(e.g. qwenimage21). 'none' disables the backend's default LoRA.",
    )
    lora_scale: Optional[float] = Field(
        None,
        ge=0.0,
        description="Optional LoRA scale; overrides the adapter's configured scale.",
    )
    scheduler: Optional[str] = Field(
        None,
        description="Optional scheduler name (see /backends capabilities). "
        "'default' or omitted uses the model's own.",
    )
    negative_prompt: Optional[str] = Field(
        None,
        max_length=32000,
        description="Optional negative prompt (see /backends capabilities). "
        "Ignored by backends that don't support one.",
    )
    response_format: Optional[Literal["url", "b64_json"]] = Field(
        None, description="Response format. We always return b64_json."
    )
    user: Optional[str] = Field(None, description="End-user identifier (ignored).")
    verbose: Optional[bool] = Field(
        False,
        description="If true, include the full prompt in server logs. Default: false (privacy-first).",
    )


class ImageEditRequest(BaseModel):
    """Request body for POST /images/edits."""

    request_id: Optional[str] = Field(
        None, description="Optional identifier used to cancel this request."
    )
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32000,
        description="Text description of the desired edit.",
    )
    images: list[ImageRef] = Field(
        ..., min_length=1, description="Input image(s) to edit."
    )
    model: Optional[str] = Field(None, description="Backend/model to use.")
    resize_input_images: bool = Field(
        True,
        description="Downsize input images to the selected backend's maximum edge.",
    )
    steps: Optional[InferenceSteps] = Field(
        None, description="Number of inference steps (1-100)."
    )
    n: int = Field(
        1, ge=1, le=4, description="Number of edited images to generate (1-4)."
    )
    size: Optional[str] = Field(
        None, description="Output image size as 'WIDTHxHEIGHT'."
    )
    output_size: Optional[int] = Field(
        None,
        ge=256,
        le=4096,
        description=(
            "Maximum output edge in pixels, preserving the source or selected "
            "aspect ratio. Defaults to the input image's max edge when omitted."
        ),
    )
    true_cfg_scale: Optional[float] = Field(
        None,
        ge=0,
        description=(
            "Optional classifier-free guidance scale, forwarded to the "
            "backend's native guidance parameter (model default applies when "
            "omitted). Experimental on CFG-free distillations (hyper_sdxl, "
            "zimageturbo)."
        ),
    )
    seed: Optional[int] = Field(
        None,
        ge=0,
        le=4294967295,
        description="Optional deterministic generation seed (all backends).",
    )
    quality: Optional[Literal["standard", "hd", "low", "medium", "high", "auto"]] = (
        Field(None, description="Image quality.")
    )
    lora: Optional[str] = Field(
        None,
        description="Optional LoRA adapter name for backends that support LoRA "
        "(e.g. qwenimage21). 'none' disables the backend's default LoRA.",
    )
    lora_scale: Optional[float] = Field(
        None,
        ge=0.0,
        description="Optional LoRA scale; overrides the adapter's configured scale.",
    )
    scheduler: Optional[str] = Field(
        None,
        description="Optional scheduler name (see /backends capabilities). "
        "'default' or omitted uses the model's own.",
    )
    negative_prompt: Optional[str] = Field(
        None,
        max_length=32000,
        description="Optional negative prompt (see /backends capabilities). "
        "Ignored by backends that don't support one.",
    )
    input_fidelity: Optional[Literal["high", "low"]] = Field(
        None, description="Fidelity to original input."
    )
    mask: Optional[ImageRef] = Field(None, description="Mask image for inpainting.")
    user: Optional[str] = Field(None, description="End-user identifier (ignored).")
    verbose: Optional[bool] = Field(
        False,
        description="If true, include the full prompt in server logs. Default: false (privacy-first).",
    )


class ImageUpscaleRequest(BaseModel):
    """Request body for POST /images/upscales (upscaler backends; no prompt)."""

    request_id: Optional[str] = Field(
        None, description="Optional identifier used to cancel this request."
    )
    image: ImageRef = Field(..., description="Input image (base64 data URL).")
    model: Optional[str] = Field(
        None,
        description="Upscaler backend. Optional when exactly one is configured.",
    )
    upscale_factor: Optional[Literal[1, 2, 4]] = Field(
        None,
        description="Output scale: 1 enhances at native resolution, 2 or 4 upscales. "
        "Defaults to the backend's configured factor.",
    )
    creativity: Optional[int] = Field(
        None,
        ge=0,
        le=8,
        description="0 (faithful to the input) to 8 (more generated detail). "
        "Defaults to the backend's configured level.",
    )
    user: Optional[str] = Field(None, description="End-user identifier (ignored).")
    verbose: Optional[bool] = Field(
        False, description="If true, log request details. Default: false."
    )


class ImageVectorizeRequest(BaseModel):
    """Request body for POST /images/vectorizations (vectorizer backends; no prompt)."""

    request_id: Optional[str] = Field(
        None, description="Optional identifier used to cancel this request."
    )
    image: ImageRef = Field(..., description="Input image (base64 data URL).")
    model: Optional[str] = Field(
        None,
        description="Vectorizer backend. Optional when exactly one is configured.",
    )
    temperature: Optional[float] = Field(
        None,
        ge=0,
        le=1,
        description="Sampling temperature, 0 (greedy, repeatable) to 1 (more varied). "
        "Defaults to the backend's configured temperature.",
    )
    user: Optional[str] = Field(None, description="End-user identifier (ignored).")
    verbose: Optional[bool] = Field(
        False, description="If true, log request details. Default: false."
    )


VIDEO_FPS = 24
# 17k+5 frame grid: 362 frames (~15.1 s) is the longest clip the model supports.
MAX_VIDEO_FRAMES = 362
MAX_VIDEO_SECONDS = 15.0


class VideoGenerationRequest(BaseModel):
    """Request body for POST /videos/generations."""

    request_id: Optional[str] = Field(
        None, description="Optional identifier used to cancel this request."
    )
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32000,
        description="Text description of the video, including any audio you want.",
    )
    model: Optional[str] = Field(
        None,
        description="Video backend to use (e.g. 'minimaxh3video'). Optional when "
        "exactly one video backend is configured.",
    )
    steps: Optional[InferenceSteps] = Field(
        None, description="Number of inference steps (1-100)."
    )
    size: Optional[str] = Field(
        None,
        description="Frame size as 'WIDTHxHEIGHT'. The backend snaps it up to "
        "multiples of 32.",
    )
    output_size: Optional[int] = Field(
        None,
        ge=256,
        le=4096,
        description="Longest edge in pixels for a match-source canvas: used only "
        "when `size` is omitted and a first keyframe is given, in which case the "
        "canvas takes the keyframe's shape. Defaults to 640 (the backend may "
        "configure another).",
    )
    frames: Optional[int] = Field(
        None,
        ge=5,
        le=MAX_VIDEO_FRAMES,
        description="Frame count at 24 fps. Snapped up to the model's 17k+5 grid.",
    )
    seconds: Optional[float] = Field(
        None,
        gt=0,
        le=MAX_VIDEO_SECONDS,
        description="Clip length in seconds (alternative to `frames`).",
    )
    seed: Optional[int] = Field(
        None,
        ge=0,
        le=4294967295,
        description="Optional deterministic generation seed.",
    )
    images: list[ImageRef] = Field(
        default_factory=list,
        max_length=2,
        description="Optional keyframes as base64 data URLs: the first frame, "
        "then optionally the last frame.",
    )
    user: Optional[str] = Field(None, description="End-user identifier (ignored).")
    verbose: Optional[bool] = Field(
        False,
        description="If true, include the full prompt in server logs. Default: false (privacy-first).",
    )

    @model_validator(mode="after")
    def _frames_or_seconds(self):
        if self.frames is not None and self.seconds is not None:
            raise ValueError("give either `frames` or `seconds`, not both")
        return self


SpeechFormat = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]


class SpeechVoice(BaseModel):
    """The `{"id": ...}` voice form of the OpenAI speech API."""

    id: str = Field(..., min_length=1)


class SpeechRequest(BaseModel):
    """Request body for POST /audio/speech (mirrors OpenAI's createSpeech).

    Unknown fields are ignored, so clients written for OpenAI work unchanged.
    """

    model: Optional[str] = Field(
        None,
        description="Audio backend to use (e.g. 'pockettts'). Optional when "
        "exactly one audio backend is configured.",
    )
    input: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The text to generate audio for (max 4096 characters).",
    )
    voice: Optional[Union[str, SpeechVoice]] = Field(
        None,
        description="Voice name, or {'id': name}. Defaults to the backend's "
        "configured voice. See GET /audio/voices.",
    )
    response_format: SpeechFormat = Field(
        "mp3", description="mp3, opus, aac, flac, wav or pcm (raw 16-bit LE mono)."
    )
    speed: float = Field(
        1.0, ge=0.25, le=4.0, description="Playback speed; pitch is preserved."
    )
    instructions: Optional[str] = Field(
        None, max_length=4096, description="Accepted for compatibility; ignored."
    )
    stream_format: Optional[Literal["audio", "sse"]] = Field(
        None, description="Only 'audio' (the default) is supported."
    )
    request_id: Optional[str] = Field(
        None, description="Optional identifier used to cancel this request."
    )
    seed: Optional[int] = Field(
        None,
        ge=0,
        le=4294967295,
        description="Optional deterministic generation seed.",
    )
    user: Optional[str] = Field(None, description="End-user identifier (ignored).")
    verbose: Optional[bool] = Field(
        False,
        description="If true, include the input text in server logs. Default: false (privacy-first).",
    )

    @property
    def voice_id(self) -> Optional[str]:
        voice = self.voice.id if isinstance(self.voice, SpeechVoice) else self.voice
        return voice.strip() or None if voice else None


class VoiceCreateRequest(BaseModel):
    """Request body for POST /audio/voices: clone a voice from an audio sample."""

    audio: str = Field(
        ...,
        min_length=1,
        description="The sample as a base64 data URL (any common audio format, "
        "5-30 s of clean speech works best).",
    )
    name: Optional[str] = Field(
        None, max_length=64, description="Display name for the voice."
    )
    model: Optional[str] = Field(
        None, description="Audio backend to add the voice to."
    )


class PromptRewriteRequest(BaseModel):
    """Request body for POST /prompt/rewrite.

    The server proxies this to the configured LLM endpoint (config.yml
    `llm` section) and returns the LLM's completion text.
    """

    mode: Literal["generate", "edit", "describe"] = Field(
        "generate",
        description=(
            "generate: rewrite a text-to-image prompt · edit: rewrite an "
            "image-edit instruction (requires images) · describe: write a "
            "prompt from the attached images (no user text)."
        ),
    )
    prompt: Optional[str] = Field(
        None, max_length=32000, description="User prompt text."
    )
    images: list[ImageRef] = Field(
        default_factory=list, description="Input image(s) (base64 data URLs)."
    )


# ── Response Models ─────────────────────────────────────────────


class Image(BaseModel):
    """A single generated/edited image in the response."""

    b64_json: Optional[str] = Field(None, description="Base64-encoded image data.")
    url: Optional[str] = Field(
        None, description="URL of the generated image (not used)."
    )
    revised_prompt: Optional[str] = Field(
        None, description="Revised prompt used for generation."
    )


class ImagesResponse(BaseModel):
    """Response body for image generation/edit endpoints."""

    created: int = Field(
        ..., description="Unix timestamp (seconds) when the response was created."
    )
    data: list[Image] = Field(
        default_factory=list, description="List of generated images."
    )


class Video(BaseModel):
    """A generated video, served from /videos/files/ as MP4 (H.264 + AAC)."""

    url: str = Field(..., description="Path of the MP4, relative to the server root.")
    mime_type: str = Field("video/mp4", description="Media type of the file at `url`.")
    fps: int = Field(VIDEO_FPS, description="Frame rate of the video.")
    revised_prompt: Optional[str] = Field(
        None, description="Prompt used for generation."
    )


class VideosResponse(BaseModel):
    """Response body for POST /videos/generations."""

    created: int = Field(
        ..., description="Unix timestamp (seconds) when the response was created."
    )
    data: list[Video] = Field(
        default_factory=list, description="List of generated videos."
    )


class VectorizedImage(BaseModel):
    """One vectorized image: the SVG source plus a PNG preview of it."""

    svg: str = Field(..., description="Sanitized SVG document.")
    b64_json: str = Field(
        ...,
        description="Base64-encoded PNG preview of the SVG (longest edge 1024 pixels, "
        "aspect ratio kept).",
    )
    width: int = Field(
        ..., description="Width of the source image in pixels (after EXIF rotation)."
    )
    height: int = Field(
        ..., description="Height of the source image in pixels (after EXIF rotation)."
    )


class VectorizationsResponse(BaseModel):
    """Response body for POST /images/vectorizations."""

    created: int = Field(
        ..., description="Unix timestamp (seconds) when the response was created."
    )
    data: list[VectorizedImage] = Field(
        ..., description="The vectorized image (always exactly one entry)."
    )


# ── Size Parsing ────────────────────────────────────────────────


def parse_size(size_str: Optional[str]) -> tuple[int, int] | None:
    """Parse a 'WIDTHxHEIGHT' string into (width, height) ints.

    Returns None if size_str is None or invalid.
    """
    if not size_str:
        return None

    parts = size_str.split("x")
    if len(parts) != 2:
        return None

    try:
        width = int(parts[0])
        height = int(parts[1])
        if width <= 0 or height <= 0:
            return None
        return width, height
    except ValueError:
        return None


def ensure_divisible_by_16(width: int, height: int) -> tuple[int, int]:
    """Round dimensions to nearest multiple of 16 (required by diffusion models)."""
    return round(width / 16) * 16, round(height / 16) * 16

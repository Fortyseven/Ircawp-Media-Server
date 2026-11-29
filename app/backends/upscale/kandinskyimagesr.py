"""Kandinsky ImageSR 2.0: one-step tiled super-resolution (x1 enhance, x2, x4).

An upscaler, not a generator: it takes exactly one input image and no prompt.
The runtime is vendored in `kandinsky_sr/`; weights are a local bundle made by
`scripts/download_kandinsky_imagesr.py`. See docs/KANDINSKY-IMAGESR.md.
"""

from pathlib import Path

from PIL import Image

from ..MediaBackend import MediaBackend
from . import DEFAULT_MAX_OUTPUT_EDGE, DEFAULT_UPSCALE_FACTOR, validate_output_size

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "kandinsky-imagesr-2.0"


def _positive_int(name: str, value, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


class kandinskyimagesr(MediaBackend):
    def __init__(self, backend_config: dict = {}):
        super().__init__(dict(backend_config))
        from .kandinsky_sr import (
            CREATIVITY_RANGE,
            DEFAULT_CREATIVITY,
            UPSCALE_FACTORS,
            KandinskyImageSRPipeline,
        )

        cfg = self.backend_config
        # Validated before any GPU work so a typo never starts a download or a load.
        self.model_dir = self._resolve_model_dir(cfg.get("model"))
        self.max_output_edge = _positive_int(
            "max_output_edge", cfg.get("max_output_edge", DEFAULT_MAX_OUTPUT_EDGE), 64
        )
        self.default_factor = cfg.get("upscale_factor", DEFAULT_UPSCALE_FACTOR)
        if self.default_factor not in UPSCALE_FACTORS:
            raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {self.default_factor!r}")
        self.default_creativity = cfg.get("creativity", DEFAULT_CREATIVITY)
        low, high = CREATIVITY_RANGE
        if isinstance(self.default_creativity, bool) or not (
            isinstance(self.default_creativity, int) and low <= self.default_creativity <= high
        ):
            raise ValueError(f"creativity must be an integer from {low} to {high}, got {self.default_creativity!r}")

        self.pipe = KandinskyImageSRPipeline.from_local(self.model_dir, device="cuda")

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
        missing = [
            name
            for name in (
                "model_index.json",
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
            )
            if not (path / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Kandinsky ImageSR bundle at {path} is missing {', '.join(missing)}; "
                "run scripts/download_kandinsky_imagesr.py"
            )
        return path

    def execute(self, prompt: str = "", config: dict = {}, batch_id=None, media=[]):
        if len(media) != 1:
            raise ValueError(f"an upscaler takes exactly one input image, got {len(media)}")
        factor = config.get("upscale_factor", self.default_factor)
        creativity = config.get("creativity", self.default_creativity)
        max_edge = config.get("max_output_edge", self.max_output_edge)

        with Image.open(media[0]) as source:
            width, height = source.size
        validate_output_size(width, height, factor, max_edge)
        self.raise_if_cancelled(config)

        progress_state = config.get("progress_state")

        def on_tile(done: int, total: int) -> None:
            self.raise_if_cancelled(config)
            if progress_state is not None:
                progress_state["step"] = done
                progress_state["total_steps"] = total

        from .kandinsky_sr import resolve_timestep

        timestep = resolve_timestep(factor, creativity)
        result = self.pipe(
            media[0], upscale_factor=factor, creativity=creativity, on_tile=on_tile
        )

        output_file = config.get("output_file") or str(
            PROJECT_ROOT / "tmp" / "kandinskyimagesr_output.png"
        )
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        self._save_image_with_metadata(
            result,
            output_file,
            "",
            backend="kandinskyimagesr",
            upscale_factor=factor,
            creativity=creativity,
            timestep=timestep,
            source_size=f"{width}x{height}",
            width=result.width,
            height=result.height,
        )
        self.last_imagegen_prompt = None
        return output_file

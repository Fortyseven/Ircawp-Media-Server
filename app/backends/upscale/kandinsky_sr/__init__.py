"""Vendored Kandinsky ImageSR 2.0 runtime (tiled one-step super-resolution).

`transformer.py`, `tiling.py` and `imageio.py` come unchanged from upstream's
`kandinsky-image-sr` wheel; `pipeline.py` is a trimmed, non-Diffusers rewrite of
upstream's pipeline (no multi-GPU replicas, no torch.compile, no model-index
loader that needs the wheel installed).
"""

from .pipeline import (
    CREATIVITY_RANGE,
    DEFAULT_CREATIVITY,
    UPSCALE_FACTORS,
    KandinskyImageSRPipeline,
    resolve_timestep,
)

__all__ = [
    "CREATIVITY_RANGE",
    "DEFAULT_CREATIVITY",
    "UPSCALE_FACTORS",
    "KandinskyImageSRPipeline",
    "resolve_timestep",
]

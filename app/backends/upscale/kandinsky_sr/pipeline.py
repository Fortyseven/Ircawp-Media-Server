"""Tiled one-step super-resolution pipeline for Kandinsky ImageSR 2.0.

Trimmed from upstream's `KandinskyImageSRPipeline` (MIT, see LICENSE): the
algorithm and numerics are unchanged, but this is a plain class rather than a
`DiffusionPipeline`, so it loads from a local bundle without the upstream wheel,
and it reports per-tile progress so the server can cancel between tiles.

Each tile is bicubic-resized to 1024 px, VAE-encoded, corrected by one forward
pass of the baked DiT (`latent - t * prediction`) and decoded; overlapping
tiles are blended with a boundary-aware Hann window.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from .imageio import image_to_tensor, tensor_to_pil
from .tiling import boundary_aware_window, pad_to_min_tile, tile_positions
from .transformer import KandinskyImageSRBakedTransformer3DModel

UPSCALE_FACTORS = (1, 2, 4)
CREATIVITY_RANGE = (0, 8)
DEFAULT_CREATIVITY = 4
# Calibrated flow timesteps per creativity level 0..8, per upscale factor; every
# value must exist in the transformer's `baked_timesteps`.
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


def resolve_timestep(
    upscale_factor: int,
    creativity: int,
    baked_timesteps: tuple[float, ...] | list[float] | None = None,
) -> float:
    """Flow timestep for a (factor, creativity) pair; raises ValueError if invalid."""
    if upscale_factor not in CREATIVITY_TIMESTEPS:
        raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor!r}")
    low, high = CREATIVITY_RANGE
    if type(creativity) is not int or not low <= creativity <= high:
        raise ValueError(f"creativity must be an integer from {low} to {high}, got {creativity!r}")
    timestep = CREATIVITY_TIMESTEPS[upscale_factor][creativity]
    if baked_timesteps is not None and not any(abs(timestep - float(v)) <= 1e-6 for v in baked_timesteps):
        raise ValueError(f"timestep {timestep} is not baked into this model: {list(baked_timesteps)}")
    return timestep


class KandinskyImageSRPipeline:
    def __init__(self, transformer: torch.nn.Module, vae: torch.nn.Module, config: dict[str, Any]):
        self.transformer = transformer
        self.vae = vae
        self.config = dict(config)
        self.tile_size = int(self.config.get("tile_size", 1024))
        self.overlap = float(self.config.get("overlap", 0.25))
        self.scale_factor = tuple(float(v) for v in self.config.get("scale_factor", (1.0, 1.0, 1.0)))
        self.device = next(vae.parameters()).device

    @classmethod
    def from_local(
        cls,
        path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> KandinskyImageSRPipeline:
        """Load a local bundle (model_index.json, transformer/, vae/); never touches the network."""
        from diffusers import AutoencoderKL

        path = Path(path)
        config = json.loads((path / "model_index.json").read_text())
        device = torch.device(device)
        transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
            str(path / "transformer"),
            dtype=dtype,
            device_map={"": str(device)},
            local_files_only=True,
        )
        vae = AutoencoderKL.from_pretrained(str(path / "vae"), dtype=dtype, local_files_only=True)
        vae.to(device)
        transformer.eval().requires_grad_(False)
        vae.eval().requires_grad_(False)
        return cls(transformer, vae, config)

    # -- numerics (unchanged from upstream) ----------------------------------

    def _model_dtype(self) -> torch.dtype:
        # Time/modulation parameters stay FP32 by design, so the first parameter
        # of the whole model is not representative; use the visual embeddings.
        return next(self.transformer.visual_embeddings.parameters()).dtype

    def _vae_dtype(self) -> torch.dtype:
        return next(self.vae.parameters()).dtype

    @staticmethod
    def _autocast(device: torch.device, dtype: torch.dtype) -> Any:
        if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
            return torch.autocast(device_type="cuda", dtype=dtype)
        return nullcontext()

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        vae_input = (pixels * 2.0 - 1.0).to(device=self.device, dtype=self._vae_dtype())
        latents = self.vae.encode(vae_input).latent_dist.mode()
        return latents.float() * float(self.vae.config.scaling_factor)

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        scaled = (latents / float(self.vae.config.scaling_factor)).to(dtype=self._vae_dtype())
        with self._autocast(self.device, self._vae_dtype()):
            decoded = self.vae.decode(scaled).sample
        return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5

    def _infer_tile(self, pixels: torch.Tensor, timestep: float, timestep_index: torch.Tensor) -> torch.Tensor:
        lq = self._encode(pixels)
        batch, _, height, width = lq.shape
        hidden_states = lq.permute(0, 2, 3, 1).unsqueeze(1)
        model_dtype = self._model_dtype()
        patch_t, patch_h, patch_w = (int(v) for v in self.transformer.config.patch_size)
        visual_rope_pos = (
            torch.arange(1 // patch_t, device=self.device),
            torch.arange(height // patch_h, device=self.device),
            torch.arange(width // patch_w, device=self.device),
        )
        model_t = torch.full((batch,), timestep * 1000.0, device=self.device, dtype=torch.float32)
        with self._autocast(self.device, model_dtype):
            prediction = self.transformer(
                hidden_states=hidden_states.to(dtype=model_dtype),
                encoder_hidden_states=None,
                timestep=model_t,
                pooled_projections=None,
                visual_rope_pos=visual_rope_pos,
                text_rope_pos=None,
                scale_factor=self.scale_factor,
                return_dict=False,
                baked_timestep_indices=timestep_index.expand(batch),
            )
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        prediction = prediction.squeeze(1).permute(0, 3, 1, 2).float()
        return self._decode(lq - timestep * prediction)

    # -- public --------------------------------------------------------------

    def plan(self, width: int, height: int, upscale_factor: int) -> tuple[int, int]:
        """Number of (rows, cols) of tiles an image of this size needs."""
        lq_tile = self.tile_size // upscale_factor
        stride = max(1, int(lq_tile * (1.0 - self.overlap)))
        return (
            len(tile_positions(max(height, lq_tile), lq_tile, stride)),
            len(tile_positions(max(width, lq_tile), lq_tile, stride)),
        )

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image | str | Path,
        *,
        upscale_factor: int = 2,
        creativity: int = DEFAULT_CREATIVITY,
        on_tile: Callable[[int, int], None] | None = None,
    ) -> Image.Image:
        """Super-resolve one image to `upscale_factor` times its size.

        `on_tile(done, total)` is called before each tile (done=0 first) and may
        raise to abort. Alpha is discarded: the model works on sRGB RGB.
        """
        upscale_factor = int(upscale_factor)
        timestep = resolve_timestep(
            upscale_factor, creativity, self.transformer.config.baked_timesteps
        )
        tile_size, overlap = self.tile_size, self.overlap
        if tile_size % upscale_factor:
            raise ValueError("tile_size must be divisible by upscale_factor")
        if tile_size != int(self.transformer.config.baked_latent_size) * 8:
            raise ValueError(
                f"this baked model requires tile_size={int(self.transformer.config.baked_latent_size) * 8}"
            )

        input_tensor = image_to_tensor(image)
        lq_tile = tile_size // upscale_factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))
        padded, original_h, original_w = pad_to_min_tile(input_tensor, lq_tile)
        tops = tile_positions(padded.shape[-2], lq_tile, stride)
        lefts = tile_positions(padded.shape[-1], lq_tile, stride)
        cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]

        model_t = torch.tensor([timestep * 1000.0], dtype=torch.float32)
        timestep_index = self.transformer._timestep_indices(model_t).to(self.device)

        out_h, out_w = padded.shape[-2] * upscale_factor, padded.shape[-1] * upscale_factor
        accumulator = torch.zeros(1, 3, out_h, out_w, device=self.device)
        weights = torch.zeros(1, 1, out_h, out_w, device=self.device)

        for done, (row, col) in enumerate(cells):
            if on_tile is not None:
                on_tile(done, len(cells))
            top, left = tops[row], lefts[col]
            tile = padded[:, :, top : top + lq_tile, left : left + lq_tile]
            if upscale_factor != 1:
                tile = F.interpolate(tile, size=(tile_size, tile_size), mode="bicubic", align_corners=False)
            prediction = self._infer_tile(tile.clamp(0.0, 1.0), timestep, timestep_index)
            window = boundary_aware_window(
                tile_size,
                tile_size,
                top=row == 0,
                bottom=row == len(tops) - 1,
                left=col == 0,
                right=col == len(lefts) - 1,
                device=self.device,
            )[None, None]
            top_hr, left_hr = top * upscale_factor, left * upscale_factor
            accumulator[:, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += prediction * window
            weights[:, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += window
        if on_tile is not None:
            on_tile(len(cells), len(cells))

        tensor = (accumulator / weights.clamp_min(1e-6))[
            :, :, : original_h * upscale_factor, : original_w * upscale_factor
        ].cpu()
        return tensor_to_pil(tensor)

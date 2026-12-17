"""Krea-2-Turbo backend (krea/Krea-2-Turbo): local Q4_K_S GGUF transformer.

The 13B transformer is a local GGUF (see docs/KREA2TURBO.md); the Qwen3-VL text
encoder is loaded 4-bit (bitsandbytes NF4) and the VAE/tokenizer/scheduler come
from the base repo. Turbo is a few-step distillation: 8 steps, no classifier-free
guidance (the pipeline fixes the timestep shift mu=1.15 for `is_distilled`
checkpoints). Text-to-image only; no negative prompt, no scheduler choice.
"""

import os
from pathlib import Path

import torch
from diffusers import Krea2Pipeline, Krea2Transformer2DModel
from diffusers.quantizers.quantization_config import GGUFQuantizationConfig

from ..MediaBackend import MediaBackend
from ..cpu_mirror import install_fast_offload

BASE_MODEL = "krea/Krea-2-Turbo"
DEFAULT_GGUF = str(
    Path(__file__).resolve().parents[3] / "models" / "krea2_turbo_Q4_K_S.gguf"
)
DEFAULT_STEPS = 8
DEFAULT_MAX_OUTPUT_SIZE = 1024
DEFAULT_ASPECT = 1.0
# Pipeline requires multiples of vae_scale_factor (8) * patch_size (2).
SIZE_MULTIPLE = 16


def _load_gguf_state_dict(path: str) -> dict:
    """Read the GGUF the way Diffusers does, restoring the one flattened shape.

    The GGUF keeps Diffusers tensor names, so no key conversion is needed (and
    Diffusers skips its single-file mapping function in that case). But
    `text_fusion.projector.weight` is (1, 12) and GGUF drops a trailing unit
    dimension when llama-quantize rewrites the file, so it comes back as (12,)
    and would fail the shape check on load.
    """
    from diffusers.models.model_loading_utils import load_gguf_checkpoint

    state_dict = load_gguf_checkpoint(path)
    key = "text_fusion.projector.weight"
    if key in state_dict and state_dict[key].ndim == 1:
        state_dict[key] = state_dict[key].reshape(1, -1)
    return state_dict


class krea2turbo(MediaBackend):
    model_id = "krea2turbo"
    # Distilled with its own fixed shift; a swappable scheduler is not valid.
    scheduler_family = None

    def __init__(self, backend_config: dict = {}):
        backend_config = dict(backend_config)
        super().__init__(backend_config)

        gguf_path = os.fspath(backend_config.get("gguf", DEFAULT_GGUF))
        if "://" in gguf_path or gguf_path.lower().startswith(
            ("hf.co/", "huggingface.co/")
        ):
            raise ValueError("krea2turbo requires a local GGUF file, not a remote URL")
        if not os.path.isfile(gguf_path):
            raise FileNotFoundError(gguf_path)
        gguf_path = os.path.abspath(gguf_path)
        base_model = backend_config.get("base_model", BASE_MODEL)
        # self.default_steps = int(backend_config.get("steps", DEFAULT_STEPS))
        self.default_steps = DEFAULT_STEPS  # Distilled checkpoints are tuned for 8 steps; don't override.

        transformer = Krea2Transformer2DModel.from_single_file(
            _load_gguf_state_dict(gguf_path),
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            config=base_model,
            subfolder="transformer",
        )

        pipe_kwargs = {"transformer": transformer, "torch_dtype": torch.bfloat16}
        if backend_config.get("text_encoder_4bit", True):
            from diffusers.quantizers import PipelineQuantizationConfig

            # The text encoder is a transformers model, so it needs transformers'
            # BitsAndBytesConfig, not diffusers'.
            from transformers.utils.quantization_config import BitsAndBytesConfig

            pipe_kwargs["quantization_config"] = PipelineQuantizationConfig(
                quant_mapping={
                    "text_encoder": BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                }
            )
        self.pipe = Krea2Pipeline.from_pretrained(base_model, **pipe_kwargs)
        if backend_config.get("vae_tiling", False):
            self.pipe.vae.enable_tiling()

        self.pipe.enable_model_cpu_offload()
        # Offload by dropping the GPU copy instead of copying back (cpu_mirror.py);
        # `fast_offload: false` restores the stock behaviour.
        self.fast_offload = (
            install_fast_offload(self.pipe)
            if backend_config.get("fast_offload", True)
            else None
        )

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

    def execute(
        self,
        prompt: str,
        config: dict = {},
        batch_id=None,
        media=[],
    ) -> tuple[str, str]:
        if media:
            raise ValueError(
                "krea2turbo is text-to-image only; it does not take input images"
            )

        if batch_id is not None:
            output_file = f"/tmp/ircawp_generated/{self.model_id}.{batch_id}.png"
        else:
            output_file = config.get(
                "output_file", f"/tmp/ircawp_generated/{self.model_id}.png"
            )

        # steps = int(config.get("steps") or self.default_steps)
        steps = int(
            DEFAULT_STEPS
        )  # Distilled checkpoints are tuned for 8 steps; don't override.
        seed = config.get("seed")
        if seed is None:
            seed = torch.randint(0, 1000000, (1,)).item()
        max_output_size = config.get("max_output_size", DEFAULT_MAX_OUTPUT_SIZE)

        if "width" in config and "height" in config:
            width, height = config["width"], config["height"]
        else:
            aspect = self._parse_aspect(config)
            if aspect >= 1.0:
                width, height = max_output_size, int(max_output_size / aspect)
            else:
                width, height = int(max_output_size * aspect), max_output_size
            width = round(width / SIZE_MULTIPLE) * SIZE_MULTIPLE
            height = round(height / SIZE_MULTIPLE) * SIZE_MULTIPLE
        if width % SIZE_MULTIPLE or height % SIZE_MULTIPLE:
            raise ValueError(
                f"width and height must be multiples of {SIZE_MULTIPLE}, got {width}x{height}"
            )

        final_prompt = prompt.strip()

        image = self.pipe(
            prompt=final_prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            # Distilled checkpoint: guidance_scale=0 disables CFG entirely.
            guidance_scale=0.0,
            generator=torch.Generator("cpu").manual_seed(seed),
            callback_on_step_end=self.cancellation_callback(config, steps),
        ).images[0]

        self._save_image_with_metadata(
            image,
            output_file,
            final_prompt,
            seed=seed,
            model=self.model_id,
            inference_steps=steps,
            guidance_scale=0.0,
            width=width,
            height=height,
            aspect_ratio=f"{width / height:.4f}",
        )

        self.last_imagegen_prompt = final_prompt
        return output_file, final_prompt

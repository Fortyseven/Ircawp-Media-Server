"""SDXS backend for media-server."""

from ..MediaBackend import MediaBackend

import torch
import random

from diffusers import StableDiffusionPipeline


DEFAULT_FILENAME = "/tmp/ircawp_generated/sdxs.png"


class sdxs(MediaBackend):
    def __init__(self, backend_config: dict = {}):
        super().__init__(backend_config)

        self.repo = "IDKiro/sdxs-512-dreamshaper"
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.repo,
            torch_dtype=torch.float32,
            safety_checker=None,
        )
        self.pipe.to("cpu")

    def execute(
        self,
        prompt: str,
        config: dict = {},
        batch_id=None,
        media=[],
    ) -> tuple[str, str]:
        if batch_id is not None:
            output_file = f"/tmp/ircawp_generated/sdxs.{batch_id}.png"
        else:
            output_file = config.get("output_file", DEFAULT_FILENAME)

        seed = config.get("seed")
        if seed is None:
            seed = random.randint(0, 100000)
        steps = config.get("steps", 1)
        guidance = config.get("guidance_scale", 0.5)
        image = self.pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            safety_checker=None,
            callback_on_step_end=self.cancellation_callback(config, steps),
            **self._negative_prompt_kwargs(config),
        ).images[0]

        self._save_image_with_metadata(
            image,
            output_file,
            prompt,
            seed=seed,
            model="sdxs",
            guidance_scale=guidance,
            negative_prompt=config.get("negative_prompt"),
            inference_steps=steps,
            width=image.width,
            height=image.height,
        )

        return output_file, prompt

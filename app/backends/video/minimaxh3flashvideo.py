"""Few-step HyperFlow H3 Flash variant of the MiniMax-H3 video backend.

A separate backend because the model file is fixed when the sd-server starts
and the distilled checkpoint owns its schedule: instead of a free step count,
a 4, 6 or 8 step sigma preset is chosen in the backend config and sent as
`custom_sigmas` with the euler sampler (same pattern as qwenimage21turbo).
Everything else is the parent's, so per-request `steps` is ignored.
"""

from .minimaxh3video import DEFAULT_FILES, DEFAULT_MODEL_DIR, minimaxh3video

DEFAULT_FLASH_FILES = {
    **DEFAULT_FILES,
    "diffusion_model": (
        f"{DEFAULT_MODEL_DIR}/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
    ),
}

# sd.cpp's `hyperflow-h3-flash-4/6/8` presets, which already include flow
# shift 12 (stable-diffusion.cpp 532d2c15c430a785a712b2d94281f04e733008a4,
# examples/common/common.cpp).
SIGMA_PRESETS = {
    4: [1.0, 0.962575853, 0.755781889, 0.312497854, 0.0],
    6: [1.0, 0.982655942, 0.914642572, 0.674755692, 0.385223746, 0.159055337, 0.0],
    8: [
        1.0, 0.993909776, 0.9842875, 0.966063678,
        0.923076928, 0.834942341, 0.696852028, 0.468753338, 0.0,
    ],
}
DEFAULT_FLASH_STEPS = 6


def _configured_steps(value) -> int:
    """Validate the backend-config step count (None means the default)."""
    if value is None:
        return DEFAULT_FLASH_STEPS
    steps = None
    if isinstance(value, int) and not isinstance(value, bool):
        steps = value
    elif isinstance(value, str) and value.strip().isdigit():
        steps = int(value)
    if steps not in SIGMA_PRESETS:
        valid = ", ".join(str(key) for key in SIGMA_PRESETS)
        raise ValueError(f"steps must be one of {valid}, got {value!r}")
    return steps


class minimaxh3flashvideo(minimaxh3video):
    model_id = "minimaxh3flashvideo"
    default_files = DEFAULT_FLASH_FILES

    def __init__(self, backend_config: dict = {}):
        # Validated first so a bad value never starts the server.
        self.steps = _configured_steps(dict(backend_config).get("steps"))
        super().__init__(backend_config)

    def _steps(self, config: dict) -> int:
        return self.steps

    def _sample_params(self, plan: dict) -> dict:
        return {
            "sample_method": "euler",
            "custom_sigmas": SIGMA_PRESETS[plan["steps"]],
            "guidance": {"txt_cfg": 1.0},
        }

"""Upscaler backends (served by POST /images/upscales).

An upscaler takes one input image and no prompt. This module holds the pieces
the server and every upscaler share; it must stay free of heavy imports.
"""

DEFAULT_MAX_OUTPUT_EDGE = 8192
DEFAULT_UPSCALE_FACTOR = 2
DEFAULT_CREATIVITY = 4


def validate_output_size(width: int, height: int, factor: int, max_edge: int) -> None:
    """Reject an upscale whose longest output edge would exceed `max_edge`."""
    longest = max(width, height) * factor
    if longest > max_edge:
        raise ValueError(
            f"x{factor} of a {width}x{height} image is {longest}px on its longest edge; "
            f"the limit is {max_edge}px (max_output_edge)"
        )

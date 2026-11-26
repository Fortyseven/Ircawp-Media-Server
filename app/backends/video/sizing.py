"""Canvas sizing for video backends: match-source fitting and a pixel cap.

Pure functions, no model or GPU dependencies. The H3 model works on a 32-pixel
grid and its cost scales with total pixels (times frames), not with the
longest edge, so a plain edge limit is not enough to keep a request on the card.
"""

import math

GRID = 32


def _nearest(value: float) -> int:
    # Half-up, not round(): banker's rounding would send ties to either side.
    return max(GRID, math.floor(value / GRID + 0.5) * GRID)


def fit_longest_edge(width: int, height: int, edge: int) -> tuple[int, int]:
    """A canvas with the source's shape whose longest side is ~`edge`.

    Both sides snap to the *nearest* multiple of 32. The model otherwise snaps
    up (640x360 -> 640x384), which would quietly distort the source's shape.
    """
    longest = _nearest(edge)
    if width >= height:
        return longest, _nearest(longest * height / width)
    return _nearest(longest * width / height), longest


def cap_pixels(width: int, height: int, max_pixels) -> tuple[int, int]:
    """Shrink a canvas to at most `max_pixels`, keeping its shape on the 32 grid.

    `None` or 0 disables the cap. Sizes already within it are returned as-is.
    """
    if not max_pixels or width * height <= max_pixels:
        return width, height
    scale = math.sqrt(max_pixels / (width * height))
    width = max(GRID, int(width * scale) // GRID * GRID)
    height = max(GRID, int(height * scale) // GRID * GRID)
    # Flooring both sides can leave the area just over (or a thin canvas far
    # over); trim the longer side until it fits or both sides hit the minimum.
    while width * height > max_pixels and max(width, height) > GRID:
        if width >= height:
            width -= GRID
        else:
            height -= GRID
    return width, height

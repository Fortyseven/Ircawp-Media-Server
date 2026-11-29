// Click-to-zoom steps for a generated image.
//
// A zoom level is the displayed size as a multiple of the image's own pixels
// (1 = 1:1). `null` means "fit the window", which is the resting state; a
// level is only ever stored while it is meaningfully bigger than the fit.

export const ZOOM_STEP = 1.5;
export const ZOOM_MAX = 8;

// Within this much of the fit scale, zooming out lands back on "fit".
const FIT_EPSILON = 1.02;

/**
 * The level after one step in or out.
 *
 * @param {number|null} current  current level, null when fitting the window
 * @param {number} fit           the scale at which the image fits the window
 * @param {"in"|"out"} direction
 * @returns {number|null} the new level; null means fit the window
 */
export function stepZoom(current, fit, direction) {
    if (!(fit > 0)) return current;

    const from = current ?? fit;
    let next = direction === "in" ? from * ZOOM_STEP : from / ZOOM_STEP;

    // Pause on 1:1 when a step would jump over it.
    if ((from < 1 && next > 1) || (from > 1 && next < 1)) next = 1;

    if (next <= fit * FIT_EPSILON) return null;
    return Math.min(next, ZOOM_MAX);
}

export function zoomLabel(level) {
    return `${Math.round(level * 100)}%`;
}

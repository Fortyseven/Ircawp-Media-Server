// Rescale a drawable to a target size, one canvas at a time.
//
// A single drawImage from 4× the target aliases badly: whatever the
// browser's imageSmoothingQuality ("high" is implementation-defined,
// roughly bilinear) does in one step, it has to average 4×4 source pixels
// into one destination pixel. Halving repeatedly — 4096 → 2048 → 1024 —
// gives each pass only a 2×2 average, which is far less rough. The final
// pass lands exactly on the target, even for odd sizes, by clamping the
// halved size up to the target.

function drawRescaled(source, width, height) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, 0, 0, width, height);
    return canvas;
}

export function rescaleDrawable(drawable, sourceWidth, sourceHeight, targetWidth, targetHeight) {
    let source = drawable;
    let width = sourceWidth;
    let height = sourceHeight;
    while (width > targetWidth || height > targetHeight) {
        const nextWidth = Math.max(targetWidth, Math.ceil(width / 2));
        const nextHeight = Math.max(targetHeight, Math.ceil(height / 2));
        if (nextWidth === width && nextHeight === height) break;
        source = drawRescaled(source, nextWidth, nextHeight);
        width = nextWidth;
        height = nextHeight;
    }
    // No shrinking step was needed (target at or above the source size):
    // one direct draw, rather than returning the drawable itself.
    if (source === drawable) {
        return drawRescaled(drawable, targetWidth, targetHeight);
    }
    return source;
}

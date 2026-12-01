// ── staged image crops ─────────────────────────────────────────
// A staged tray image can carry a normalized crop: {x, y, w, h} with
// every value in 0..1, relative to the full image. The crop is applied
// at the API edge (see resolveTrayImages in media-bin.svelte.js); the
// media bin always keeps the full image. The crop is staging state —
// it lives on the tray item and dies with it.

// Validate a crop that round-tripped through the draft store. Returns
// the rectangle unchanged when usable, or null when absent or unusable
// (corrupt drafts must not block the form).
export function sanitizeCrop(value) {
    if (!value || typeof value !== "object") return null;
    const { x, y, w, h } = value;
    if (![x, y, w, h].every((n) => typeof n === "number" && Number.isFinite(n))) {
        return null;
    }
    if (w <= 0 || h <= 0 || x < 0 || y < 0) return null;
    // Allow float noise at the image edge, nothing further out.
    if (x + w > 1 + 1e-9 || y + h > 1 + 1e-9) return null;
    return { x, y, w: Math.min(1, w), h: Math.min(1, h) };
}

function loadImage(dataUrl) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("could not decode the image"));
        img.src = dataUrl;
    });
}

// PNG stays PNG (lossless, keeps alpha); JPEG stays JPEG (re-encoding a
// photo as PNG would balloon the request); anything else exports as PNG.
function exportMime(dataUrl) {
    const mime = (dataUrl.slice(5, dataUrl.indexOf(";")) || "").toLowerCase();
    return mime === "image/jpeg" ? "image/jpeg" : "image/png";
}

// Crop a data URL to a normalized rectangle and return a NEW data URL.
// The source is never mutated. Rejects when the image cannot be decoded.
export async function cropDataUrl(dataUrl, crop) {
    const img = await loadImage(dataUrl);
    const w = img.naturalWidth;
    const h = img.naturalHeight;
    const x0 = Math.round(Math.min(1, Math.max(0, crop.x)) * w);
    const y0 = Math.round(Math.min(1, Math.max(0, crop.y)) * h);
    const x1 = Math.min(w, Math.round(Math.min(1, Math.max(0, crop.x + crop.w)) * w));
    const y1 = Math.min(h, Math.round(Math.min(1, Math.max(0, crop.y + crop.h)) * h));
    const outW = Math.max(1, x1 - x0);
    const outH = Math.max(1, y1 - y0);
    const canvas = document.createElement("canvas");
    canvas.width = outW;
    canvas.height = outH;
    canvas.getContext("2d").drawImage(img, x0, y0, x1 - x0, y1 - y0, 0, 0, outW, outH);
    const mime = exportMime(dataUrl);
    return canvas.toDataURL(mime, mime === "image/jpeg" ? 0.92 : undefined);
}

// Poster thumbnails for video history entries. Videos live in IndexedDB as
// Blobs, so a small still is kept alongside for the filmstrip.

const TIMEOUT_MS = 8000;

// Dark tile with a signal-yellow play mark, for videos with no usable poster.
export const POSTER_PLACEHOLDER =
    "data:image/svg+xml;utf8," +
    encodeURIComponent(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 120">' +
            '<rect width="160" height="120" fill="#0d0d0d"/>' +
            '<path d="M64 40v40l36-20z" fill="#ffbb00"/></svg>',
    );

function withTimeout(promise, ms, message) {
    let timer;
    const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(message)), ms);
    });
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

// A JPEG data URL of an early frame, or null if the browser cannot decode it
// (best effort: a missing poster must never fail a generation).
export async function capturePoster(blob, maxWidth = 320) {
    if (!blob) return null;
    const url = URL.createObjectURL(blob);
    try {
        const video = document.createElement("video");
        video.muted = true;
        video.preload = "auto";
        video.playsInline = true;

        const loaded = new Promise((resolve, reject) => {
            video.onloadeddata = resolve;
            video.onerror = () => reject(new Error("cannot decode video"));
        });
        video.src = url;
        await withTimeout(loaded, TIMEOUT_MS, "timed out reading video");

        // A moment in, to skip a black first frame.
        const seeked = new Promise((resolve) => {
            video.onseeked = resolve;
        });
        video.currentTime = Math.min(0.2, (video.duration || 0.4) / 2);
        await withTimeout(seeked, TIMEOUT_MS, "timed out seeking video");

        if (!video.videoWidth || !video.videoHeight) return null;
        const scale = Math.min(1, maxWidth / video.videoWidth);
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(video.videoWidth * scale);
        canvas.height = Math.round(video.videoHeight * scale);
        canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
        return canvas.toDataURL("image/jpeg", 0.7);
    } catch {
        return null;
    } finally {
        URL.revokeObjectURL(url);
    }
}

// Video-mode options and helpers. The server is authoritative (it snaps size
// and length itself); these mirror its rules so the form can show what a
// request will really produce.

export const FPS = 24;
// The model renders 17k+5 frames; 362 (~15.1 s) is the longest clip accepted.
const FRAME_STRIDE = 17;
const MIN_FRAMES = 5;
export const MAX_VIDEO_FRAMES = 362;
export const MIN_VIDEO_SECONDS = 0.5;
export const MAX_VIDEO_SECONDS = 15;
export const DEFAULT_VIDEO_SECONDS = 3;

// All multiples of 32, which is the canvas grid the model snaps to.
export const VIDEO_SIZES = [
    { value: "864x480", label: "864×480 · 16:9" },
    { value: "640x384", label: "640×384 · draft" },
    { value: "960x544", label: "960×544 · 16:9 · tight on 24 GB" },
    { value: "480x864", label: "480×864 · 9:16" },
    { value: "384x640", label: "384×640 · draft" },
    { value: "512x512", label: "512×512 · 1:1" },
];
export const DEFAULT_VIDEO_SIZE = "864x480";

// Match source: the canvas follows the first keyframe's shape, with its
// longest edge set by `output`. Smaller default than images (1024): video cost
// scales with pixels x frames, and the server shrinks anything over its cap.
export const DEFAULT_VIDEO_OUTPUT_SIZE = 640;
export const MIN_VIDEO_OUTPUT_SIZE = 256;
export const MAX_VIDEO_OUTPUT_SIZE = 4096;

export function snapFrames(frames) {
    if (frames <= MIN_FRAMES) return MIN_FRAMES;
    const snapped =
        MIN_FRAMES +
        Math.ceil((frames - MIN_FRAMES) / FRAME_STRIDE) * FRAME_STRIDE;
    return Math.min(snapped, MAX_VIDEO_FRAMES);
}

export function framesForSeconds(seconds) {
    return snapFrames(Math.round(Number(seconds) * FPS));
}

// "124 frames · 5.17 s", or "" when the length is not a usable number.
export function lengthSummary(seconds) {
    const value = Number(seconds);
    if (seconds === "" || seconds == null || !(value > 0)) return "";
    const frames = framesForSeconds(value);
    return `${frames} frames · ${(frames / FPS).toFixed(2)} s`;
}

// Anything the server does not mark as video, audio, upscale or vector is an image backend.
export function splitBackends(backends, capabilities) {
    const groups = { image: [], video: [], audio: [], upscale: [], vector: [] };
    for (const backend of backends) {
        const media = capabilities[backend]?.media;
        groups[Object.hasOwn(groups, media) ? media : "image"].push(backend);
    }
    return groups;
}

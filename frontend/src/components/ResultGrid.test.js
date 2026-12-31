// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ResultGrid from "./ResultGrid.svelte";

const videoResult = (overrides = {}) => ({
    kind: "video",
    model: "minimaxh3video",
    prompt: "a cat surfing",
    size: "864x480",
    seconds: 3,
    seed: 11,
    created: 1700000000,
    images: [],
    poster: "data:image/jpeg;base64,POSTER",
    video: { blob: new Blob(["clip"], { type: "video/mp4" }), fps: 24 },
    ...overrides,
});

let urlCounter;
beforeEach(() => {
    urlCounter = 0;
    URL.createObjectURL = vi.fn(() => `blob:fake-${++urlCounter}`);
    URL.revokeObjectURL = vi.fn();
    HTMLMediaElement.prototype.play = vi.fn(() => Promise.resolve());
});

describe("ResultGrid · images (unchanged)", () => {
    it("still renders a generated image from base64", () => {
        const { container } = render(ResultGrid, {
            result: {
                model: "qwenimage21",
                prompt: "a fox",
                created: 1700000000,
                images: [{ b64_json: "AAAA" }],
            },
        });

        const img = container.querySelector(".shot img");
        expect(img.getAttribute("src")).toBe("data:image/png;base64,AAAA");
        expect(container.querySelector("video")).toBeNull();
    });
});

describe("ResultGrid · video", () => {
    it("plays the stored file with controls and looping", () => {
        const { container } = render(ResultGrid, { result: videoResult() });

        const video = container.querySelector("video");
        expect(video).not.toBeNull();
        expect(video.getAttribute("src")).toBe("blob:fake-1");
        expect(video.controls).toBe(true);
        expect(video.loop).toBe(true);
        expect(video.playsInline).toBe(true);
        expect(video.getAttribute("poster")).toBe("data:image/jpeg;base64,POSTER");
    });

    it("tries to start playback, tolerating a blocked autoplay", async () => {
        HTMLMediaElement.prototype.play = vi.fn(() =>
            Promise.reject(new DOMException("blocked", "NotAllowedError")),
        );

        render(ResultGrid, { result: videoResult() });
        await Promise.resolve();

        expect(HTMLMediaElement.prototype.play).toHaveBeenCalled();
    });

    it("offers the clip as an .mp4 download", () => {
        render(ResultGrid, { result: videoResult() });

        const link = screen.getByRole("link", { name: /download/i });
        expect(link.getAttribute("href")).toBe("blob:fake-1");
        expect(link.getAttribute("download")).toBe("ircawp-1700000000.mp4");
    });

    it("shows model, size, seed and the prompt", () => {
        const { container } = render(ResultGrid, { result: videoResult() });

        const meta = container.querySelector(".result-meta").textContent;
        expect(meta).toContain("minimaxh3video");
        expect(meta).toContain("864x480");
        expect(meta).toContain("seed 11");
        expect(container.querySelector(".prompt-line").textContent).toContain(
            "a cat surfing",
        );
    });

    it("reports the real duration and frame size once metadata loads", async () => {
        const { container } = render(ResultGrid, { result: videoResult() });
        const video = container.querySelector("video");
        Object.defineProperty(video, "videoWidth", { value: 864 });
        Object.defineProperty(video, "videoHeight", { value: 480 });
        Object.defineProperty(video, "duration", { value: 3.04 });

        await fireEvent(video, new Event("loadedmetadata"));

        expect(container.querySelector(".result-meta").textContent).toContain(
            "864×480 · 3.04 s · 24 fps",
        );
    });

    it("revokes its object URL when the result changes or goes away", async () => {
        const { rerender, unmount } = render(ResultGrid, {
            result: videoResult(),
        });
        expect(URL.createObjectURL).toHaveBeenCalledTimes(1);

        await rerender({ result: videoResult({ created: 1700000001 }) });
        expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:fake-1");

        unmount();
        expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:fake-2");
    });

    it("explains an expired video instead of showing a broken player", () => {
        const { container } = render(ResultGrid, {
            result: videoResult({ video: { blob: null, expired: true, fps: 24 } }),
        });

        expect(container.querySelector("video")).toBeNull();
        expect(screen.getByText(/no longer stored/i)).toBeTruthy();
        expect(container.querySelector(".video-expired img").getAttribute("src")).toBe(
            "data:image/jpeg;base64,POSTER",
        );
        expect(container.querySelector(".prompt-line").textContent).toContain(
            "a cat surfing",
        );
        expect(screen.queryByRole("link", { name: /download/i })).toBeNull();
    });
});

const audioResult = (overrides = {}) => ({
    kind: "audio",
    model: "pockettts",
    prompt: "Hello there.",
    voice: "alba",
    speed: 1,
    format: "mp3",
    seed: 4,
    created: 1700000000,
    images: [],
    audio: { blob: new Blob(["mp3"], { type: "audio/mpeg" }), mime: "audio/mpeg" },
    ...overrides,
});

describe("ResultGrid · audio", () => {
    it("plays the clip in a player, not an image or video", () => {
        const { container } = render(ResultGrid, { result: audioResult() });

        const player = container.querySelector(".shot audio");
        expect(player.getAttribute("src")).toBe("blob:fake-1");
        expect(player.hasAttribute("controls")).toBe(true);
        expect(container.querySelector(".shot img")).toBeNull();
        expect(container.querySelector(".shot video")).toBeNull();
    });

    it("starts playing a fresh result", async () => {
        render(ResultGrid, { result: audioResult() });
        await Promise.resolve();

        expect(HTMLMediaElement.prototype.play).toHaveBeenCalled();
    });

    it("offers the clip as a download in the format it was made in", () => {
        render(ResultGrid, { result: audioResult({ format: "wav" }) });

        const link = screen.getByRole("link", { name: /download/i });
        expect(link.getAttribute("href")).toBe("blob:fake-1");
        expect(link.getAttribute("download")).toBe("ircawp-1700000000.wav");
    });

    it("shows model, voice, a changed speed and seed, and the text", () => {
        const { container } = render(ResultGrid, {
            result: audioResult({ speed: 1.5 }),
        });

        const meta = container.querySelector(".result-meta").textContent;
        expect(meta).toContain("pockettts");
        expect(meta).toContain("alba");
        expect(meta).toContain("1.5×");
        expect(meta).toContain("seed 4");
        expect(container.querySelector(".prompt-line").textContent).toContain(
            "Hello there.",
        );
    });

    it("leaves out the speed when it is normal", () => {
        const { container } = render(ResultGrid, { result: audioResult() });

        expect(container.querySelector(".result-meta").textContent).not.toContain("×");
    });

    it("reports the real duration once metadata loads", async () => {
        const { container } = render(ResultGrid, { result: audioResult() });
        const player = container.querySelector("audio");
        Object.defineProperty(player, "duration", { value: 3.2 });

        await fireEvent(player, new Event("loadedmetadata"));

        expect(container.querySelector("figcaption").textContent).toContain("mp3 · 3.2 s");
    });

    it("revokes its object URL when the result changes or goes away", async () => {
        const { rerender, unmount } = render(ResultGrid, { result: audioResult() });

        await rerender({ result: audioResult({ created: 1700000001 }) });
        expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:fake-1");

        unmount();
        expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:fake-2");
    });

    it("explains a missing file instead of showing a dead player", () => {
        const { container } = render(ResultGrid, {
            result: audioResult({ audio: { blob: null } }),
        });

        expect(container.querySelector("audio")).toBeNull();
        expect(screen.getByText(/no longer stored/i)).toBeTruthy();
        expect(container.querySelector(".prompt-line").textContent).toContain(
            "Hello there.",
        );
    });
});


describe("ResultGrid · upscale", () => {
    const upscaleResult = (overrides = {}) => ({
        kind: "upscale",
        model: "kandinskyimagesr",
        prompt: "",
        upscaleFactor: 2,
        creativity: 4,
        sourceImage: "data:image/png;base64,SRC",
        created: 1700000000,
        images: [{ b64_json: "OUT" }],
        ...overrides,
    });

    it("shows the image, the scale and creativity, and no empty prompt quotes", () => {
        const { container } = render(ResultGrid, { result: upscaleResult() });

        expect(container.querySelector(".shot img").getAttribute("src")).toBe(
            "data:image/png;base64,OUT",
        );
        expect(screen.getByText("×2 · creativity 4")).toBeTruthy();
        expect(container.querySelector(".prompt-line")).toBeNull();
    });

    it("reads the source size up front and shows before and after", async () => {
        vi.stubGlobal(
            "Image",
            class {
                set src(value) {
                    queueMicrotask(() => {
                        this.naturalWidth = 512;
                        this.naturalHeight = 307;
                        this.onload?.();
                    });
                }
            },
        );
        const { container } = render(ResultGrid, { result: upscaleResult() });
        const img = container.querySelector(".shot img");
        Object.defineProperty(img, "naturalWidth", { value: 1024 });
        Object.defineProperty(img, "naturalHeight", { value: 614 });
        await fireEvent.load(img);

        expect(await screen.findByText("512×307 → 1024×614")).toBeTruthy();
        vi.unstubAllGlobals();
    });

    it("compares against the original while z is held", async () => {
        const { container } = render(ResultGrid, { result: upscaleResult() });

        await fireEvent.keyDown(window, { key: "z" });
        expect(container.querySelector(".shot img").getAttribute("src")).toBe(
            "data:image/png;base64,SRC",
        );
        await fireEvent.keyUp(window, { key: "z" });
        expect(container.querySelector(".shot img").getAttribute("src")).toBe(
            "data:image/png;base64,OUT",
        );
    });
});

describe("ResultGrid · upscale · copy original size", () => {
    // Fake images are 512×307 when their src is the source (…base64,SRC)
    // and 1024×614 for the upscaled output (…base64,OUT), so ×2 divides
    // back to the source size while a ×4 factor would not.
    const upscaleResult = (overrides = {}) => ({
        kind: "upscale",
        model: "kandinskyimagesr",
        prompt: "",
        upscaleFactor: 2,
        creativity: 4,
        sourceImage: "data:image/png;base64,SRC",
        created: 1700000000,
        images: [{ b64_json: "OUT" }],
        ...overrides,
    });

    let restore;
    let canvases;
    let drawImage;
    let clipboardWrite;

    function installFakes({ clipboard = true } = {}) {
        restore = [];
        const patch = (obj, key, descriptor) => {
            const original = Object.getOwnPropertyDescriptor(obj, key);
            Object.defineProperty(obj, key, { configurable: true, ...descriptor });
            restore.push(() =>
                original
                    ? Object.defineProperty(obj, key, original)
                    : delete obj[key],
            );
        };
        const proto = HTMLImageElement.prototype;
        const src = Object.getOwnPropertyDescriptor(proto, "src");
        patch(proto, "src", {
            get() {
                return src.get.call(this);
            },
            set(value) {
                src.set.call(this, value);
                this._fakeSize = value.includes("SRC")
                    ? { width: 512, height: 307 }
                    : { width: 1024, height: 614 };
                queueMicrotask(() => {
                    if (!this.isConnected) this.dispatchEvent(new Event("load"));
                });
            },
        });
        patch(proto, "naturalWidth", { get() { return this._fakeSize?.width ?? 0; } });
        patch(proto, "naturalHeight", { get() { return this._fakeSize?.height ?? 0; } });
        canvases = [];
        drawImage = vi.fn();
        patch(HTMLCanvasElement.prototype, "getContext", {
            value() {
                canvases.push(this);
                return { drawImage };
            },
        });
        patch(HTMLCanvasElement.prototype, "toBlob", {
            value(callback, type) {
                callback(new Blob(["png"], { type }));
            },
        });
        clipboardWrite = vi.fn(() => Promise.resolve());
        if (clipboard) {
            patch(navigator, "clipboard", { value: { write: clipboardWrite } });
            vi.stubGlobal(
                "ClipboardItem",
                class {
                    constructor(items) {
                        this.items = items;
                    }
                },
            );
        } else {
            patch(navigator, "clipboard", { value: undefined });
        }
    }

    beforeEach(() => installFakes());
    afterEach(() => {
        restore.reverse().forEach((undo) => undo());
        vi.unstubAllGlobals();
    });

    const originalSizeButton = () =>
        screen.getByRole("button", { name: /copy original size/i });

    it("offers the button next to copy and download when the scale is above ×1", () => {
        render(ResultGrid, { result: upscaleResult() });

        expect(originalSizeButton()).toBeTruthy();
        expect(screen.getByRole("button", { name: "copy" })).toBeTruthy();
        expect(screen.getByRole("link", { name: /download/i })).toBeTruthy();
    });

    it("hides the button at ×1, where the output already is the original size", () => {
        render(ResultGrid, { result: upscaleResult({ upscaleFactor: 1 }) });

        expect(screen.queryByRole("button", { name: /copy original size/i })).toBeNull();
    });

    it("hides the button for non-upscale results", () => {
        render(ResultGrid, {
            result: {
                model: "qwenimage21",
                prompt: "a fox",
                created: 1700000000,
                images: [{ b64_json: "AAAA" }],
            },
        });

        expect(screen.queryByRole("button", { name: /copy original size/i })).toBeNull();
    });

    it("copies the whole upscaled image resized back to the original size", async () => {
        render(ResultGrid, { result: upscaleResult() });

        await fireEvent.click(originalSizeButton());

        expect(await screen.findByText("copied at 512×307")).toBeTruthy();
        expect(canvases).toHaveLength(1);
        expect(canvases[0].width).toBe(512);
        expect(canvases[0].height).toBe(307);
        expect(drawImage).toHaveBeenCalledTimes(1);
        const [image, dx, dy, dw, dh] = drawImage.mock.calls[0];
        expect(image.src).toBe("data:image/png;base64,OUT");
        expect([dx, dy, dw, dh]).toEqual([0, 0, 512, 307]);
        expect(clipboardWrite).toHaveBeenCalledTimes(1);
        const [[item]] = clipboardWrite.mock.calls[0];
        expect(item.items["image/png"].type).toBe("image/png");
    });

    it("prefers the probed source size over dividing the output by the factor", async () => {
        const { container } = render(ResultGrid, {
            result: upscaleResult({ upscaleFactor: 4 }),
        });
        // The displayed <img> reports the output size, as it does in a real
        // browser; the detached source probe reports 512×307.
        const img = container.querySelector(".shot img");
        Object.defineProperty(img, "naturalWidth", { value: 1024 });
        Object.defineProperty(img, "naturalHeight", { value: 614 });
        await fireEvent.load(img);
        expect(await screen.findByText("512×307 → 1024×614")).toBeTruthy();

        await fireEvent.click(originalSizeButton());

        expect(await screen.findByText("copied at 512×307")).toBeTruthy();
        expect(canvases[0].width).toBe(512);
        expect(canvases[0].height).toBe(307);
    });

    it("reports a failed copy as before when the clipboard is unavailable", async () => {
        restore.reverse().forEach((undo) => undo());
        installFakes({ clipboard: false });
        render(ResultGrid, { result: upscaleResult() });

        await fireEvent.click(originalSizeButton());

        expect(
            await screen.findByText("copy failed: clipboard needs https or localhost"),
        ).toBeTruthy();
        expect(clipboardWrite).not.toHaveBeenCalled();
    });
});

describe("ResultGrid · upscale · shift+z rescale view", () => {
    // Same fake sizes as the copy-original-size suite: source 512×307,
    // output 1024×614, so a ×2 rescale lands on 512×307 in one pass.
    const upscaleResult = (overrides = {}) => ({
        kind: "upscale",
        model: "kandinskyimagesr",
        prompt: "",
        upscaleFactor: 2,
        creativity: 4,
        sourceImage: "data:image/png;base64,SRC",
        created: 1700000000,
        images: [{ b64_json: "OUT" }],
        ...overrides,
    });
    const OUT = "data:image/png;base64,OUT";
    const SRC = "data:image/png;base64,SRC";
    const RESCALED = "data:image/png;base64,RESCALED";

    let restore;
    let drawImage;

    function installFakes() {
        restore = [];
        const patch = (obj, key, descriptor) => {
            const original = Object.getOwnPropertyDescriptor(obj, key);
            Object.defineProperty(obj, key, { configurable: true, ...descriptor });
            restore.push(() =>
                original
                    ? Object.defineProperty(obj, key, original)
                    : delete obj[key],
            );
        };
        const proto = HTMLImageElement.prototype;
        const src = Object.getOwnPropertyDescriptor(proto, "src");
        patch(proto, "src", {
            get() {
                return src.get.call(this);
            },
            set(value) {
                src.set.call(this, value);
                this._fakeSize = value.includes("SRC")
                    ? { width: 512, height: 307 }
                    : { width: 1024, height: 614 };
                queueMicrotask(() => {
                    if (!this.isConnected) this.dispatchEvent(new Event("load"));
                });
            },
        });
        patch(proto, "naturalWidth", { get() { return this._fakeSize?.width ?? 0; } });
        patch(proto, "naturalHeight", { get() { return this._fakeSize?.height ?? 0; } });
        drawImage = vi.fn();
        patch(HTMLCanvasElement.prototype, "getContext", {
            value() {
                return { drawImage };
            },
        });
        patch(HTMLCanvasElement.prototype, "toDataURL", {
            value() {
                return RESCALED;
            },
        });
    }

    beforeEach(() => installFakes());
    afterEach(() => {
        restore.reverse().forEach((undo) => undo());
        vi.unstubAllGlobals();
    });

    const shotImg = (container) => container.querySelector(".shot img");
    async function pressShiftZ() {
        await fireEvent.keyDown(window, { key: "Z", shiftKey: true });
    }
    async function releaseZ() {
        await fireEvent.keyUp(window, { key: "Z", shiftKey: true });
    }

    it("shows the 1× rescale while shift+z is held, then restores the output", async () => {
        const { container } = render(ResultGrid, { result: upscaleResult() });
        expect(shotImg(container).getAttribute("src")).toBe(OUT);

        await pressShiftZ();
        expect(screen.getByText("rescaled to original size · release shift+z")).toBeTruthy();
        await vi.waitFor(() =>
            expect(shotImg(container).getAttribute("src")).toBe(RESCALED),
        );
        expect(shotImg(container).getAttribute("alt")).toBe(
            "Upscaled image resized back to original size",
        );

        await releaseZ();
        expect(shotImg(container).getAttribute("src")).toBe(OUT);
        expect(screen.queryByText(/rescaled to original size/)).toBeNull();
    });

    it("keeps plain z on the original, distinct from the rescale", async () => {
        const { container } = render(ResultGrid, { result: upscaleResult() });

        await fireEvent.keyDown(window, { key: "z" });
        expect(shotImg(container).getAttribute("src")).toBe(SRC);
        expect(screen.getByText("original · release z")).toBeTruthy();
        await fireEvent.keyUp(window, { key: "z" });

        await pressShiftZ();
        await vi.waitFor(() =>
            expect(shotImg(container).getAttribute("src")).toBe(RESCALED),
        );
        expect(screen.queryByText("original · release z")).toBeNull();
        await releaseZ();
    });

    it("does nothing at ×1, where the output already is the original size", async () => {
        const { container } = render(ResultGrid, {
            result: upscaleResult({ upscaleFactor: 1 }),
        });

        await pressShiftZ();

        expect(shotImg(container).getAttribute("src")).toBe(OUT);
        expect(screen.queryByText(/rescaled to original size/)).toBeNull();
        expect(drawImage).not.toHaveBeenCalled();
    });

    it("generates the rescale once and reuses it on the next press", async () => {
        const { container } = render(ResultGrid, { result: upscaleResult() });

        await pressShiftZ();
        await vi.waitFor(() =>
            expect(shotImg(container).getAttribute("src")).toBe(RESCALED),
        );
        await releaseZ();
        await pressShiftZ();
        await vi.waitFor(() =>
            expect(shotImg(container).getAttribute("src")).toBe(RESCALED),
        );

        expect(drawImage).toHaveBeenCalledTimes(1);
        await releaseZ();
    });
});

describe("ResultGrid · vector", () => {
    const SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="6"><path d="M0 0L10 6" fill="#f00"/></svg>';
    const svgHref = (svg) => `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
    const vectorResult = (overrides = {}) => ({
        kind: "vector",
        model: "unlimitedsvg",
        prompt: "",
        temperature: 0.3,
        sourceImage: "data:image/png;base64,SRC",
        created: 1700000000,
        images: [{ svg: SVG, b64_json: "PREVIEW", width: 1000, height: 600 }],
        ...overrides,
    });
    const downloads = (container) =>
        [...container.querySelectorAll(".shot a[download]")];
    // A <style> element cannot be inlined safely, so this SVG always takes the
    // <img>-of-the-PNG-preview path.
    const STYLED_SVG =
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="6"><style>path{fill:red}</style><path d="M0 0L10 6"/></svg>';
    const fallbackResult = () =>
        vectorResult({
            images: [{ svg: STYLED_SVG, b64_json: "PREVIEW", width: 1000, height: 600 }],
        });

    it("shows the PNG preview as the image and has no prompt line", () => {
        const { container } = render(ResultGrid, { result: fallbackResult() });

        expect(container.querySelector(".shot img").getAttribute("src")).toBe(
            "data:image/png;base64,PREVIEW",
        );
        expect(container.querySelector(".prompt-line")).toBeNull();
    });

    it("summarises the format, the source size and the temperature", () => {
        render(ResultGrid, { result: vectorResult() });

        expect(screen.getByText("SVG · 1000×600 · temperature 0.3")).toBeTruthy();
    });

    it("leaves out the temperature when none was set", () => {
        render(ResultGrid, { result: vectorResult({ temperature: undefined }) });

        expect(screen.getByText("SVG · 1000×600")).toBeTruthy();
        expect(screen.queryByText(/temperature/i)).toBeNull();
    });

    it("still shows a temperature of zero", () => {
        render(ResultGrid, { result: vectorResult({ temperature: 0 }) });

        expect(screen.getByText("SVG · 1000×600 · temperature 0")).toBeTruthy();
    });

    it("offers the SVG as a download next to the PNG preview", () => {
        const { container } = render(ResultGrid, { result: vectorResult() });

        const svgLink = screen.getByRole("link", { name: /svg/i });
        expect(svgLink.getAttribute("download")).toBe("ircawp-1700000000-1.svg");
        expect(svgLink.getAttribute("href")).toBe(svgHref(SVG));

        const png = downloads(container).find((a) =>
            a.getAttribute("download").endsWith(".png"),
        );
        expect(png.getAttribute("download")).toBe("ircawp-1700000000-1.png");
        expect(png.getAttribute("href")).toBe("data:image/png;base64,PREVIEW");
    });

    it("gives every image its own SVG download", () => {
        render(ResultGrid, {
            result: vectorResult({
                images: [
                    { svg: SVG, b64_json: "ONE", width: 1000, height: 600 },
                    { svg: "<svg>two</svg>", b64_json: "TWO", width: 1000, height: 600 },
                ],
            }),
        });

        const links = screen.getAllByRole("link", { name: /svg/i });
        expect(links.map((a) => a.getAttribute("download"))).toEqual([
            "ircawp-1700000000-1.svg",
            "ircawp-1700000000-2.svg",
        ]);
        expect(links[1].getAttribute("href")).toBe(svgHref("<svg>two</svg>"));
    });

    it("compares against the original while z is held", async () => {
        const { container } = render(ResultGrid, { result: fallbackResult() });

        await fireEvent.keyDown(window, { key: "z" });
        expect(container.querySelector(".shot img").getAttribute("src")).toBe(
            "data:image/png;base64,SRC",
        );
        await fireEvent.keyUp(window, { key: "z" });
        expect(container.querySelector(".shot img").getAttribute("src")).toBe(
            "data:image/png;base64,PREVIEW",
        );
    });

    it("gives other kinds no SVG download", () => {
        render(ResultGrid, {
            result: {
                model: "qwenimage21",
                prompt: "a fox",
                created: 1700000000,
                images: [{ b64_json: "AAAA" }],
            },
        });

        expect(screen.queryByRole("link", { name: /svg/i })).toBeNull();
    });
});

// ── vector results drawn as a real inline <svg> ──────────────────────────
//
// Contract pinned here (ResultGrid + lib/svg-inline.js prepareInlineSvg):
//  - frame: `.shot-view` > wrapper element > inline <svg>. The wrapper is the
//    element that used to be the <img>: it carries the click/pointer handlers
//    and the zoom `style`. It (or the svg) is named after the model.
//  - output size comes from the record (images[i].width/height), never from a
//    load event, so no layout engine is needed to zoom.
//  - copy rasterizes the SVG: an Image whose src is a `data:image/svg+xml...`
//    URL is what gets drawn on the canvas, never the PNG preview.
describe("ResultGrid · vector, inline svg", () => {
    const NS = "http://www.w3.org/2000/svg";
    // Same size as the record's width/height so either source of dimensions
    // gives the same answer.
    const INLINE_SVG = `<svg xmlns="${NS}" width="1000" height="600"><defs><linearGradient id="g"><stop offset="0" stop-color="red"/><stop offset="1" stop-color="blue"/></linearGradient></defs><rect width="1000" height="600" fill="url(#g)"/></svg>`;
    const STYLED_SVG = `<svg xmlns="${NS}" width="1000" height="600"><style>rect{fill:red}</style><rect width="1000" height="600"/></svg>`;
    const vectorResult = (overrides = {}) => ({
        kind: "vector",
        model: "unlimitedsvg",
        prompt: "",
        temperature: 0.3,
        sourceImage: "data:image/png;base64,SRC",
        created: 1700000000,
        images: [
            { svg: INLINE_SVG, b64_json: "PREVIEW", width: 1000, height: 600 },
        ],
        ...overrides,
    });
    const twoImages = () => [
        { svg: INLINE_SVG, b64_json: "ONE", width: 1000, height: 600 },
        { svg: INLINE_SVG, b64_json: "TWO", width: 1000, height: 600 },
    ];

    const inlineSvg = (container, n = 0) =>
        container.querySelectorAll(".shot-view svg")[n] ?? null;
    const wrapperOf = (svg) => {
        // Fail on the missing inline svg, not on a TypeError further down.
        expect(svg, "an inline <svg> in the frame").not.toBeNull();
        return svg.parentElement;
    };
    const idsIn = (root) =>
        [...root.querySelectorAll("[id]")].map((el) => el.getAttribute("id"));
    const byLocalName = (root, name) =>
        [...root.querySelectorAll("*")].find((el) => el.localName === name);
    const urlRef = (el, attr) =>
        /^url\(#(.+)\)$/.exec(el.getAttribute(attr) ?? "")?.[1] ?? null;

    // ---- fakes (no real layout, canvas or clipboard in jsdom) ----------
    const FRAME = { left: 0, top: 0, width: 500, height: 300 };
    // At fit (0.5) the 1000x600 picture is 500x300; one zoom step in is 75%,
    // i.e. 750x450, here scrolled 100px right and 50px down.
    const BOX = { left: -100, top: -50, width: 750, height: 450 };
    const rect = ({ left, top, width, height }) => ({
        left,
        top,
        width,
        height,
        right: left + width,
        bottom: top + height,
        x: left,
        y: top,
        toJSON() {},
    });
    const ZERO = { left: 0, top: 0, width: 0, height: 0 };

    let restore;
    let canvases;
    let drawImage;
    let clipboardWrite;

    function installFakes({ clipboard = true } = {}) {
        restore = [];
        const patch = (obj, key, descriptor) => {
            const original = Object.getOwnPropertyDescriptor(obj, key);
            Object.defineProperty(obj, key, { configurable: true, ...descriptor });
            restore.push(() =>
                original
                    ? Object.defineProperty(obj, key, original)
                    : delete obj[key],
            );
        };

        // Layout: the frame is 500x300; the picture (the wrapper or the svg
        // inside it, or the compared <img>) is the zoomed box.
        patch(HTMLElement.prototype, "offsetWidth", { get: () => FRAME.width });
        patch(HTMLElement.prototype, "offsetHeight", { get: () => FRAME.height });
        patch(Element.prototype, "clientWidth", { get: () => FRAME.width });
        patch(Element.prototype, "clientHeight", { get: () => FRAME.height });
        patch(Element.prototype, "getBoundingClientRect", {
            value() {
                if (this.classList?.contains("shot-view")) return rect(FRAME);
                const frame = this.closest?.(".shot-view");
                const isPicture =
                    frame &&
                    (this.localName === "svg" ||
                        this.localName === "img" ||
                        this.parentElement === frame);
                return rect(isPicture ? BOX : ZERO);
            },
        });

        // Images: a detached image (the copy code's rasterization source)
        // "loads" as soon as it has a src. Every image is 1000x600.
        const proto = HTMLImageElement.prototype;
        const src = Object.getOwnPropertyDescriptor(proto, "src");
        patch(proto, "src", {
            get() {
                return src.get.call(this);
            },
            set(value) {
                src.set.call(this, value);
                queueMicrotask(() => {
                    if (!this.isConnected) this.dispatchEvent(new Event("load"));
                });
            },
        });
        patch(proto, "naturalWidth", { get: () => 1000 });
        patch(proto, "naturalHeight", { get: () => 600 });
        patch(proto, "decode", { value: () => Promise.resolve() });

        // Canvas: record what is drawn, encode to a fake PNG.
        canvases = [];
        drawImage = vi.fn();
        patch(HTMLCanvasElement.prototype, "getContext", {
            value() {
                canvases.push(this);
                return { drawImage };
            },
        });
        patch(HTMLCanvasElement.prototype, "toBlob", {
            value(callback, type) {
                callback(new Blob(["png"], { type }));
            },
        });

        // Clipboard.
        clipboardWrite = vi.fn(() => Promise.resolve());
        if (clipboard) {
            patch(navigator, "clipboard", {
                value: { write: clipboardWrite },
            });
            vi.stubGlobal(
                "ClipboardItem",
                class {
                    constructor(items) {
                        this.items = items;
                    }
                },
            );
        } else {
            patch(navigator, "clipboard", { value: undefined });
        }
    }

    beforeEach(() => installFakes());
    afterEach(() => {
        restore.reverse().forEach((undo) => undo());
        vi.unstubAllGlobals();
    });

    async function zoomIn(container) {
        const wrapper = wrapperOf(inlineSvg(container));
        await fireEvent.keyDown(window, { code: "Space", key: " ", ctrlKey: true });
        await fireEvent.click(wrapper, { clientX: 250, clientY: 150 });
        return wrapper;
    }

    const drawnSources = () => drawImage.mock.calls.map((call) => call[0].src);

    // ---- 1. rendering ---------------------------------------------------

    it("draws the output as an inline <svg> in the frame, with no <img>", () => {
        const { container } = render(ResultGrid, { result: vectorResult() });

        const svg = inlineSvg(container);
        expect(svg).not.toBeNull();
        expect(svg.namespaceURI).toBe(NS);
        expect(svg.getAttribute("viewBox")).toBe("0 0 1000 600");
        expect(wrapperOf(svg).parentElement.classList.contains("shot-view")).toBe(
            true,
        );
        expect(container.querySelector(".shot-view img")).toBeNull();
        expect(container.querySelector(".shot img")).toBeNull();
    });

    it("names the picture after the model, as the <img> alt did", () => {
        const { container } = render(ResultGrid, { result: vectorResult() });

        const named = screen.getByRole("img", { name: "unlimitedsvg" });
        expect(named.localName).not.toBe("img");
        expect(named.closest(".shot-view")).toBe(container.querySelector(".shot-view"));
        expect(inlineSvg(container)).not.toBeNull();
    });

    it("keeps the SVG download, the PNG download and the meta line unchanged", () => {
        const { container } = render(ResultGrid, { result: vectorResult() });

        expect(inlineSvg(container)).not.toBeNull();
        const svgLink = screen.getByRole("link", { name: /svg/i });
        expect(svgLink.getAttribute("download")).toBe("ircawp-1700000000-1.svg");
        expect(svgLink.getAttribute("href")).toBe(
            `data:image/svg+xml;charset=utf-8,${encodeURIComponent(INLINE_SVG)}`,
        );
        const png = [...container.querySelectorAll(".shot a[download]")].find(
            (a) => a.getAttribute("download").endsWith(".png"),
        );
        expect(png.getAttribute("href")).toBe("data:image/png;base64,PREVIEW");
        expect(screen.getByText("SVG · 1000×600 · temperature 0.3")).toBeTruthy();
    });

    it("gives each image its own ids, with references pointing at its own gradient", () => {
        const { container } = render(ResultGrid, {
            result: vectorResult({ images: twoImages() }),
        });

        const first = inlineSvg(container, 0);
        const second = inlineSvg(container, 1);
        expect(first).not.toBeNull();
        expect(second).not.toBeNull();

        // Per svg: the gradient's id plus the generated viewBox-clip id.
        const all = idsIn(document.body);
        expect(all.length).toBe(4);
        expect(new Set(all).size).toBe(all.length);

        for (const svg of [first, second]) {
            const gradient = byLocalName(svg, "linearGradient");
            const rect = svg.querySelector("rect[fill]");
            expect(gradient.id).not.toBe("g");
            expect(urlRef(rect, "fill")).toBe(gradient.id);
            expect(document.getElementById(urlRef(rect, "fill"))).toBe(gradient);
        }
    });

    it("never reuses an id when the result is replaced by another one", async () => {
        const { container, rerender } = render(ResultGrid, {
            result: vectorResult(),
        });
        const before = idsIn(container);
        expect(before.length).toBe(2);

        await rerender({ result: vectorResult() });

        const after = idsIn(container);
        expect(after.length).toBe(2);
        expect(after.filter((id) => before.includes(id))).toEqual([]);
        const svg = inlineSvg(container);
        expect(document.getElementById(urlRef(svg.querySelector("rect[fill]"), "fill"))).toBe(
            byLocalName(svg, "linearGradient"),
        );
    });

    // ---- 2. fallback ----------------------------------------------------

    it("falls back to the PNG preview when the SVG has a <style>", () => {
        const { container } = render(ResultGrid, {
            result: vectorResult({
                images: [
                    { svg: STYLED_SVG, b64_json: "PREVIEW", width: 1000, height: 600 },
                ],
            }),
        });

        expect(container.querySelector(".shot-view svg")).toBeNull();
        expect(container.querySelector(".shot-view img").getAttribute("src")).toBe(
            "data:image/png;base64,PREVIEW",
        );
    });

    it("falls back to the PNG preview when the SVG is garbage", () => {
        const { container } = render(ResultGrid, {
            result: vectorResult({
                images: [
                    { svg: "<svg><rect", b64_json: "PREVIEW", width: 1000, height: 600 },
                ],
            }),
        });

        expect(container.querySelector(".shot-view svg")).toBeNull();
        expect(container.querySelector(".shot-view img").getAttribute("src")).toBe(
            "data:image/png;base64,PREVIEW",
        );
    });

    it("inlines the good image and falls back for the bad one in the same result", () => {
        const { container } = render(ResultGrid, {
            result: vectorResult({
                images: [
                    { svg: INLINE_SVG, b64_json: "ONE", width: 1000, height: 600 },
                    { svg: STYLED_SVG, b64_json: "TWO", width: 1000, height: 600 },
                ],
            }),
        });

        const frames = container.querySelectorAll(".shot-view");
        expect(frames[0].querySelector("svg")).not.toBeNull();
        expect(frames[0].querySelector("img")).toBeNull();
        expect(frames[1].querySelector("svg")).toBeNull();
        expect(frames[1].querySelector("img").getAttribute("src")).toBe(
            "data:image/png;base64,TWO",
        );
    });

    it("leaves non-vector results on a plain <img>", () => {
        const { container } = render(ResultGrid, {
            result: {
                model: "qwenimage21",
                prompt: "a fox",
                created: 1700000000,
                images: [{ b64_json: "AAAA", svg: INLINE_SVG }],
            },
        });

        expect(container.querySelector(".shot-view svg")).toBeNull();
        expect(container.querySelector(".shot-view img").getAttribute("src")).toBe(
            "data:image/png;base64,AAAA",
        );
    });

    // ---- 3. safety ------------------------------------------------------

    it("never puts a script element or an on* attribute in the document", () => {
        const hostile = `<svg xmlns="${NS}" width="1000" height="600" onload="window.__pwned = 1"><script>window.__pwned = 2</script><rect width="10" height="10" onclick="window.__pwned = 3" onmouseover="window.__pwned = 4"/></svg>`;
        const { container } = render(ResultGrid, {
            result: vectorResult({
                images: [
                    { svg: hostile, b64_json: "PREVIEW", width: 1000, height: 600 },
                ],
            }),
        });

        // Still drawn inline (sanitized), not silently dropped...
        expect(inlineSvg(container)).not.toBeNull();
        // ...but nothing executable survived.
        expect(document.body.querySelector("script")).toBeNull();
        for (const el of document.body.querySelectorAll("*")) {
            for (const attr of el.attributes) {
                expect(attr.name.toLowerCase().startsWith("on"), attr.name).toBe(
                    false,
                );
            }
        }
        expect(window.__pwned).toBeUndefined();
    });

    // ---- 4. compare -----------------------------------------------------

    it("swaps the svg for the original <img> while z is held", async () => {
        const { container } = render(ResultGrid, { result: vectorResult() });
        const frame = container.querySelector(".shot-view");

        await fireEvent.keyDown(window, { key: "z" });
        expect(frame.querySelector("svg")).toBeNull();
        const original = frame.querySelector("img");
        expect(original.getAttribute("src")).toBe("data:image/png;base64,SRC");
        expect(original.parentElement).toBe(frame);
        expect(screen.getByText("original · release z")).toBeTruthy();

        await fireEvent.keyUp(window, { key: "z" });
        expect(frame.querySelector("img")).toBeNull();
        expect(frame.querySelector("svg")).not.toBeNull();
        expect(screen.getByRole("img", { name: "unlimitedsvg" })).toBeTruthy();
    });

    // ---- 5. sizing and zoom --------------------------------------------

    it("zooms by steps from the record's size, with no image load event", async () => {
        const { container } = render(ResultGrid, { result: vectorResult() });
        expect(container.querySelector(".zoom-label")).toBeNull();

        const wrapper = await zoomIn(container);

        // fit = min(500/1000, 300/600) = 0.5; one step in is 0.75.
        expect(wrapper.style.width).toBe("750px");
        expect(wrapper.style.maxWidth).toBe("none");
        expect(screen.getByText("75%")).toBeTruthy();
        expect(container.querySelector(".shot-view").classList.contains("zoomed")).toBe(
            true,
        );
        expect(container.querySelector(".shot-view img")).toBeNull();
    });

    it("does not zoom without the armed Ctrl+Space", async () => {
        const { container } = render(ResultGrid, { result: vectorResult() });

        await fireEvent.click(wrapperOf(inlineSvg(container)));

        expect(screen.queryByText("75%")).toBeNull();
        expect(wrapperOf(inlineSvg(container)).style.width).toBe("");
    });

    it("zooms back out to fit with Alt-click", async () => {
        const { container } = render(ResultGrid, { result: vectorResult() });
        const wrapper = await zoomIn(container);
        expect(screen.getByText("75%")).toBeTruthy();

        await fireEvent.keyDown(window, { code: "Space", key: " ", ctrlKey: true, altKey: true });
        await fireEvent.click(wrapper, { clientX: 250, clientY: 150, altKey: true });

        expect(screen.queryByText("75%")).toBeNull();
        expect(wrapper.style.width).toBe("");
    });

    it("shows the original at the same zoomed width while z is held", async () => {
        const { container } = render(ResultGrid, { result: vectorResult() });
        await zoomIn(container);
        const frame = container.querySelector(".shot-view");

        await fireEvent.keyDown(window, { key: "z" });
        const original = frame.querySelector("img");
        expect(original.getAttribute("src")).toBe("data:image/png;base64,SRC");
        expect(original.style.width).toBe("750px");
        expect(original.style.maxWidth).toBe("none");
        expect(frame.querySelector("svg")).toBeNull();

        await fireEvent.keyUp(window, { key: "z" });
        const restored = inlineSvg(container);
        expect(restored).not.toBeNull();
        expect(wrapperOf(restored).style.width).toBe("750px");
        expect(frame.querySelector("img")).toBeNull();
    });

    // ---- 6. copy --------------------------------------------------------

    it("copies the whole picture rasterized from the SVG, not from the PNG preview", async () => {
        render(ResultGrid, { result: vectorResult() });

        await fireEvent.click(screen.getByRole("button", { name: "copy" }));
        expect(await screen.findByText("copied view")).toBeTruthy();

        expect(drawImage).toHaveBeenCalledTimes(1);
        expect(drawnSources()[0].startsWith("data:image/svg+xml")).toBe(true);
        expect(drawnSources().some((src) => src.includes("PREVIEW"))).toBe(false);
        // The whole picture at its own resolution.
        expect(canvases).toHaveLength(1);
        expect(canvases[0].width).toBe(1000);
        expect(canvases[0].height).toBe(600);

        expect(clipboardWrite).toHaveBeenCalledTimes(1);
        const [[item]] = clipboardWrite.mock.calls[0];
        expect(Object.keys(item.items)).toEqual(["image/png"]);
        expect(item.items["image/png"].type).toBe("image/png");
    });

    it("copies the zoomed view with Ctrl+C, rasterized from the SVG", async () => {
        const { container } = render(ResultGrid, { result: vectorResult() });
        await zoomIn(container);

        await fireEvent.keyDown(window, { key: "c", ctrlKey: true });
        expect(await screen.findByText("copied view")).toBeTruthy();

        expect(drawImage).toHaveBeenCalledTimes(1);
        const [image, sx, sy, sw, sh, dx, dy, dw, dh] = drawImage.mock.calls[0];
        expect(image.src.startsWith("data:image/svg+xml")).toBe(true);
        expect(drawnSources().some((src) => src.includes("PREVIEW"))).toBe(false);

        // The frame (500x300 at 0,0) shows the 750x450 picture (1000x600
        // natural) from (-100,-50): the visible part is the picture's pixels
        // starting at (100,50) screen px, i.e. scaled by 1000/750.
        const scale = 1000 / 750;
        expect(sx).toBeCloseTo(100 * scale, 3);
        expect(sy).toBeCloseTo(50 * scale, 3);
        expect(sw).toBeCloseTo(500 * scale, 3);
        expect(sh).toBeCloseTo(300 * scale, 3);
        expect([dx, dy, dw, dh]).toEqual([0, 0, 500, 300]);
        expect(canvases[0].width).toBe(500);
        expect(canvases[0].height).toBe(300);

        const [[item]] = clipboardWrite.mock.calls[0];
        expect(item.items["image/png"].type).toBe("image/png");
    });

    it("copies the zoomed view from the copy button too", async () => {
        const { container } = render(ResultGrid, { result: vectorResult() });
        await zoomIn(container);

        await fireEvent.click(screen.getByRole("button", { name: "copy" }));
        expect(await screen.findByText("copied view")).toBeTruthy();

        expect(drawImage).toHaveBeenCalledTimes(1);
        expect(drawnSources()[0].startsWith("data:image/svg+xml")).toBe(true);
        expect(canvases[0].width).toBe(500);
        expect(canvases[0].height).toBe(300);
    });

    it("reports a failed copy as before when the clipboard is unavailable", async () => {
        restore.reverse().forEach((undo) => undo());
        installFakes({ clipboard: false });
        const { container } = render(ResultGrid, { result: vectorResult() });
        expect(inlineSvg(container)).not.toBeNull();

        await fireEvent.click(screen.getByRole("button", { name: "copy" }));

        expect(
            await screen.findByText("copy failed: clipboard needs https or localhost"),
        ).toBeTruthy();
        expect(clipboardWrite).not.toHaveBeenCalled();
    });

    it("still copies the PNG preview for an image that fell back to <img>", async () => {
        render(ResultGrid, {
            result: vectorResult({
                images: [
                    { svg: STYLED_SVG, b64_json: "PREVIEW", width: 1000, height: 600 },
                ],
            }),
        });

        await fireEvent.click(screen.getByRole("button", { name: "copy" }));
        expect(await screen.findByText("copied view")).toBeTruthy();

        expect(drawnSources()).toEqual(["data:image/png;base64,PREVIEW"]);
    });
});

describe("ResultGrid · prompt line", () => {
    const LONG = "a very long prompt about a fox in the rain ".repeat(30);
    const imageResult = (prompt) => ({
        model: "qwenimage21",
        prompt,
        created: 1700000000,
        images: [{ b64_json: "AAAA" }],
    });

    it("keeps the whole prompt in the DOM even when it is long", () => {
        const { container } = render(ResultGrid, { result: imageResult(LONG) });

        // The clamp is visual only: selection, copying and tests still see
        // the full text.
        expect(container.querySelector(".prompt-line").textContent).toContain(
            LONG,
        );
    });

    it("opens the full prompt in a dialog when the line is clicked", async () => {
        const { container } = render(ResultGrid, { result: imageResult(LONG) });

        await fireEvent.click(container.querySelector(".prompt-line"));

        const dialog = screen.getByRole("dialog", { name: "prompt" });
        expect(dialog.textContent).toContain(LONG);
    });

    it("opens the dialog from the keyboard too", async () => {
        const { container } = render(ResultGrid, { result: imageResult(LONG) });

        await fireEvent.keyDown(container.querySelector(".prompt-line"), {
            key: "Enter",
        });

        expect(screen.getByRole("dialog", { name: "prompt" })).toBeTruthy();
    });

    it("closes the dialog with Escape, the close button and the backdrop", async () => {
        const { container } = render(ResultGrid, { result: imageResult(LONG) });
        const line = container.querySelector(".prompt-line");

        await fireEvent.click(line);
        expect(screen.getByRole("dialog", { name: "prompt" })).toBeTruthy();

        await fireEvent.keyDown(window, { key: "Escape" });
        expect(screen.queryByRole("dialog")).toBeNull();

        await fireEvent.click(line);
        await fireEvent.click(screen.getByRole("button", { name: "Close prompt" }));
        expect(screen.queryByRole("dialog")).toBeNull();

        await fireEvent.click(line);
        await fireEvent.click(document.querySelector(".modal-backdrop"));
        expect(screen.queryByRole("dialog")).toBeNull();
    });

    it("closes the dialog when a new result arrives", async () => {
        const { container, rerender } = render(ResultGrid, {
            result: imageResult(LONG),
        });
        await fireEvent.click(container.querySelector(".prompt-line"));
        expect(screen.getByRole("dialog", { name: "prompt" })).toBeTruthy();

        await rerender({ result: imageResult("a short prompt") });

        expect(screen.queryByRole("dialog")).toBeNull();
    });
});

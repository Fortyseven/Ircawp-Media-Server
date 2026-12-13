// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";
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

    it("shows the PNG preview as the image and has no prompt line", () => {
        const { container } = render(ResultGrid, { result: vectorResult() });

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
        const { container } = render(ResultGrid, { result: vectorResult() });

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

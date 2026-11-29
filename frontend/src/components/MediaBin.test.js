// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";

const bin = vi.hoisted(() => ({ entries: [] }));

vi.mock("../lib/media-bin.svelte.js", () => ({
    getEntries: () => bin.entries,
    getTrayIds: () => [],
    getInitError: () => "",
    retryInit: vi.fn(),
    addFiles: vi.fn(),
    isAudioEntry: (entry) => entry?.mime?.startsWith("audio/"),
    entryKind: (entry) =>
        entry?.mime?.startsWith("audio/")
            ? "audio"
            : entry?.mime?.startsWith("video/")
              ? "video"
              : "image",
    remove: vi.fn(),
    clear: vi.fn(),
}));

import MediaBin from "./MediaBin.svelte";
import { clear } from "../lib/media-bin.svelte.js";

const image = { id: "i1", mime: "image/png", dataUrl: "data:image/png;base64,AAAA" };
const clip = {
    id: "a1",
    name: "me.wav",
    mime: "audio/wav",
    dataUrl: "data:audio/wav;base64,BBBB",
};

beforeEach(() => {
    bin.entries = [image, clip];
});

function dragTypes(frame) {
    const set = {};
    const dataTransfer = {
        setData: (type, value) => (set[type] = value),
        effectAllowed: "",
    };
    fireEvent.dragStart(frame, { dataTransfer });
    return set;
}

describe("MediaBin · audio clips", () => {
    it("draws a clip as a play tile with its name, and an image as a picture", () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });

        const frames = [...container.querySelectorAll(".frame")];
        expect(frames[0].querySelector("img").getAttribute("src")).toBe(image.dataUrl);
        expect(frames[1].querySelector("img")).toBeNull();
        expect(frames[1].querySelector(".audio-thumb")).not.toBeNull();
        expect(frames[1].querySelector(".frame-label").textContent).toBe("me.wav");
        expect(frames[1].classList.contains("audio")).toBe(true);
    });

    it("drags an image as an image and a clip under its own type", () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });
        const [imageFrame, clipFrame] = container.querySelectorAll(".frame");

        // A clip must not carry the image type: the editing tray and the
        // describe-from-image prompt would otherwise accept it.
        expect(dragTypes(imageFrame)).toEqual({
            "application/x-ircawp-bin": JSON.stringify(["i1"]),
        });
        expect(dragTypes(clipFrame)).toEqual({
            "application/x-ircawp-bin-audio": JSON.stringify(["a1"]),
        });
    });

    it("accepts audio and image files when browsing", () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });

        expect(container.querySelector('input[type="file"]').getAttribute("accept")).toBe(
            "image/*,audio/*",
        );
    });

    it("plays a clip from its tile and stops it on a second press", async () => {
        const instances = [];
        vi.stubGlobal(
            "Audio",
            class {
                constructor(src) {
                    this.src = src;
                    this.paused = true;
                    this.pause = vi.fn(() => {
                        this.paused = true;
                        this.onpause?.();
                    });
                    instances.push(this);
                }
                play() {
                    this.paused = false;
                    this.onplay?.();
                    return Promise.resolve();
                }
            },
        );
        render(MediaBin, { onimportfromhistory: vi.fn() });

        await fireEvent.click(screen.getByRole("button", { name: /play me\.wav/i }));
        expect(instances[0].src).toBe(clip.dataUrl);
        expect(screen.getByRole("button", { name: /stop me\.wav/i })).toBeTruthy();

        await fireEvent.click(screen.getByRole("button", { name: /stop me\.wav/i }));
        expect(screen.getByRole("button", { name: /play me\.wav/i })).toBeTruthy();
        vi.unstubAllGlobals();
    });

    it("stops a playing clip when its tile goes away", async () => {
        const pause = vi.fn();
        vi.stubGlobal(
            "Audio",
            class {
                paused = true;
                pause = pause;
                play() {
                    this.paused = false;
                    this.onplay?.();
                    return Promise.resolve();
                }
            },
        );
        const { unmount } = render(MediaBin, { onimportfromhistory: vi.fn() });
        await fireEvent.click(screen.getByRole("button", { name: /play me\.wav/i }));

        unmount();

        expect(pause).toHaveBeenCalled();
        vi.unstubAllGlobals();
    });

    it("does not start the drag-to-prompt flow when a tile's play button is pressed", async () => {
        const onimportfromhistory = vi.fn();
        vi.stubGlobal(
            "Audio",
            class {
                paused = true;
                pause() {}
                play() {
                    return Promise.resolve();
                }
            },
        );
        render(MediaBin, { onimportfromhistory });

        await fireEvent.click(screen.getByRole("button", { name: /play me\.wav/i }));

        expect(onimportfromhistory).not.toHaveBeenCalled();
        vi.unstubAllGlobals();
    });
});

const video = { id: "v1", mime: "video/mp4", dataUrl: "data:video/mp4;base64,CCCC" };
const filterButton = (name) => screen.getByRole("button", { name: new RegExp(`^${name}$`, "i") });
const shownIds = (container) =>
    [...container.querySelectorAll(".bin-grid .frame")].map(
        (f) => f.querySelector("img")?.getAttribute("src") ?? f.querySelector(".frame-label")?.textContent,
    );

describe("MediaBin · filter", () => {
    beforeEach(() => vi.mocked(clear).mockClear());

    it("offers all, image, video and audio under the title", () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });

        const group = screen.getByRole("group", { name: /filter media/i });
        expect([...group.querySelectorAll("button")].map((b) => b.textContent.trim())).toEqual([
            "all",
            "image",
            "video",
            "audio",
        ]);
        expect(container.querySelector(".media-bin-title h2").textContent).toContain("2");
    });

    it("starts on all, with everything shown", () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });

        expect(filterButton("all").getAttribute("aria-pressed")).toBe("true");
        expect(container.querySelectorAll(".bin-grid .frame")).toHaveLength(2);
    });

    it("shows only the chosen kind and says how many of the total", async () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });

        await fireEvent.click(filterButton("audio"));

        expect(shownIds(container)).toEqual(["me.wav"]);
        expect(filterButton("audio").getAttribute("aria-pressed")).toBe("true");
        expect(filterButton("all").getAttribute("aria-pressed")).toBe("false");
        expect(container.querySelector(".media-bin-title h2").textContent).toContain("1 of 2");

        await fireEvent.click(filterButton("image"));
        expect(shownIds(container)).toEqual([image.dataUrl]);

        await fireEvent.click(filterButton("all"));
        expect(container.querySelectorAll(".bin-grid .frame")).toHaveLength(2);
    });

    it("disables a kind with nothing in the bin instead of showing an empty grid", () => {
        render(MediaBin, { onimportfromhistory: vi.fn() });

        expect(filterButton("video").disabled).toBe(true);
        expect(filterButton("video").getAttribute("title")).toMatch(/no video/i);
        expect(filterButton("image").disabled).toBe(false);
    });

    it("enables video once the bin holds a video entry", async () => {
        bin.entries = [image, clip, video];
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });

        expect(filterButton("video").disabled).toBe(false);
        await fireEvent.click(filterButton("video"));

        expect(container.querySelectorAll(".bin-grid .frame")).toHaveLength(1);
    });

    it("clears only what is shown, keeping the rest and anything in the queue", async () => {
        bin.entries = [image, clip, { ...clip, id: "a2", name: "b.wav" }];
        render(MediaBin, { onimportfromhistory: vi.fn() });

        await fireEvent.click(filterButton("audio"));
        await fireEvent.click(screen.getByRole("button", { name: /^clear audio$/i }));

        // clear() keeps what it is given: the hidden image must be in the set.
        expect(clear).toHaveBeenCalledTimes(1);
        expect([...clear.mock.calls[0][0]]).toEqual(["i1"]);
    });

    it("still clears everything from the all view", async () => {
        render(MediaBin, { onimportfromhistory: vi.fn() });

        await fireEvent.click(screen.getByRole("button", { name: /^clear all$/i }));

        expect([...clear.mock.calls[0][0]]).toEqual([]);
    });

    it("hides the filter on an empty bin", () => {
        bin.entries = [];
        render(MediaBin, { onimportfromhistory: vi.fn() });

        expect(screen.queryByRole("group", { name: /filter media/i })).toBeNull();
    });
});

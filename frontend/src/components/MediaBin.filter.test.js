// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/svelte";
import { IDBFactory } from "fake-indexeddb";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import MediaBin from "./MediaBin.svelte";
import * as bin from "../lib/media-bin.svelte.js";

// The real bin (reactive state, real IndexedDB) behind the real component, for
// the behaviour a plain-function mock cannot show. One module instance only:
// resetting modules would hand the component a second copy of Svelte.
beforeAll(async () => {
    globalThis.indexedDB = new IDBFactory();
    await bin.initMediaBin();
});
beforeEach(async () => {
    await bin.clear();
    bin.addDataUrl("data:image/png;base64,AAAA", "image/png");
    bin.addDataUrl("data:image/png;base64,BBBB", "image/png");
    bin.addDataUrl("data:audio/wav;base64,CCCC", "audio/wav", "me.wav");
});

const button = (name) => screen.getByRole("button", { name: new RegExp(`^${name}$`, "i") });
const frames = (container) => container.querySelectorAll(".bin-grid .frame");

describe("MediaBin · filter with the real bin", () => {
    it("falls back to everything when the filtered kind is emptied", async () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });
        await fireEvent.click(button("audio"));
        expect(frames(container)).toHaveLength(1);

        const [clip] = bin.getEntries().filter(bin.isAudioEntry);
        await bin.remove(clip.id);

        await waitFor(() => expect(frames(container)).toHaveLength(2));
        expect(button("all").getAttribute("aria-pressed")).toBe("true");
        expect(button("audio").disabled).toBe(true);
    });

    it("clearing the audio view leaves the images alone", async () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });
        await fireEvent.click(button("audio"));

        await fireEvent.click(button("clear audio"));

        await waitFor(() => expect(bin.getEntries()).toHaveLength(2));
        expect(bin.getEntries().every((e) => e.mime === "image/png")).toBe(true);
        // Nothing of that kind is left, so the view returns to all.
        await waitFor(() => expect(frames(container)).toHaveLength(2));
    });

    it("clearing the image view leaves the clip alone", async () => {
        render(MediaBin, { onimportfromhistory: vi.fn() });
        await fireEvent.click(button("image"));

        await fireEvent.click(button("clear image"));

        await waitFor(() => expect(bin.getEntries()).toHaveLength(1));
        expect(bin.getEntries()[0].mime).toBe("audio/wav");
    });

    it("updates the shown kind live as media arrives", async () => {
        const { container } = render(MediaBin, { onimportfromhistory: vi.fn() });
        await fireEvent.click(button("audio"));

        bin.addDataUrl("data:audio/wav;base64,DDDD", "audio/wav", "two.wav");

        await waitFor(() => expect(frames(container)).toHaveLength(2));
        expect(container.querySelector(".media-bin-title h2").textContent).toContain("2 of 4");
    });
});

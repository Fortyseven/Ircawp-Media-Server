// @vitest-environment jsdom
import { IDBFactory } from "fake-indexeddb";
import { beforeEach, describe, expect, it, vi } from "vitest";

// jsdom cannot decode images, so the canvas crop is stubbed; the bin's
// behaviour around it (when it is called, fallback on failure) is the
// point of these tests.
const cropDataUrlMock = vi.hoisted(() => vi.fn());
vi.mock("./crop.js", () => ({
    cropDataUrl: (...args) => cropDataUrlMock(...args),
}));

// The bin keeps module-level state and a cached DB connection: every test
// gets a fresh module and a fresh database.
let bin;
beforeEach(async () => {
    globalThis.indexedDB = new IDBFactory();
    vi.resetModules();
    cropDataUrlMock.mockReset();
    bin = await import("./media-bin.svelte.js");
    await bin.initMediaBin();
});

const file = (name, type, body = name) => new File([body], name, { type });

describe("media bin · audio clips", () => {
    it("takes audio files alongside images and skips everything else", async () => {
        const count = await bin.addFiles([
            file("me.wav", "audio/wav"),
            file("cat.png", "image/png"),
            file("notes.txt", "text/plain"),
            file("clip.mp4", "video/mp4"),
        ]);

        expect(count).toBe(2);
        expect(bin.getEntries().map((e) => e.mime).sort()).toEqual([
            "audio/wav",
            "image/png",
        ]);
    });

    it("keeps the file's name on the entry, so a clip can be told apart", async () => {
        await bin.addFiles([file("me.wav", "audio/wav")]);

        const [entry] = bin.getEntries();
        expect(entry.name).toBe("me.wav");
        expect(entry.dataUrl.startsWith("data:audio/wav;base64,")).toBe(true);
    });

    it("tells audio entries from image entries", async () => {
        await bin.addFiles([file("me.wav", "audio/wav"), file("cat.png", "image/png")]);

        const kinds = Object.fromEntries(
            bin.getEntries().map((e) => [e.mime, bin.isAudioEntry(e)]),
        );
        expect(kinds).toEqual({ "audio/wav": true, "image/png": false });
        expect(bin.isAudioEntry(null)).toBe(false);
    });

    it("dedupes the same clip by content, keeping the first name", async () => {
        await bin.addFiles([file("a.wav", "audio/wav", "same bytes")]);
        await bin.addFiles([file("b.wav", "audio/wav", "same bytes")]);

        expect(bin.getEntries()).toHaveLength(1);
        expect(bin.getEntries()[0].name).toBe("a.wav");
    });

    it("leaves unnamed entries without a name field (images pasted from the clipboard)", () => {
        bin.addDataUrl("data:image/png;base64,AAAA");

        expect("name" in bin.getEntries()[0]).toBe(false);
    });

    it("does not offer audio to the describe-from-image path", async () => {
        const urls = await bin.readImageFiles([
            file("me.wav", "audio/wav"),
            file("cat.png", "image/png"),
        ]);

        expect(urls).toHaveLength(1);
        expect(urls[0].startsWith("data:image/png")).toBe(true);
    });

    it("imports a generated clip as a named bin copy", async () => {
        const blob = new Blob(["speech"], { type: "audio/mpeg" });

        const { id, added } = await bin.importHistoryAudio(blob, "pockettts-alba.mp3");

        expect(added).toBe(true);
        const entry = bin.getEntry(id);
        expect(entry).toMatchObject({ mime: "audio/mpeg", name: "pockettts-alba.mp3" });
        expect(bin.isAudioEntry(entry)).toBe(true);
    });

    it("survives a reload with its name and type", async () => {
        await bin.addFiles([file("me.wav", "audio/wav")]);
        await new Promise((r) => setTimeout(r, 20)); // persist is fire-and-forget

        vi.resetModules();
        const reloaded = await import("./media-bin.svelte.js");
        await reloaded.initMediaBin();

        expect(reloaded.getEntries()).toHaveLength(1);
        expect(reloaded.getEntries()[0]).toMatchObject({ name: "me.wav", mime: "audio/wav" });
    });
});

describe("media bin · tray resolution (crops at the API edge)", () => {
    it("resolves tray items to their bin data URLs, in order", async () => {
        bin.addDataUrl("data:image/png;base64,AAAA", "image/png");
        bin.addDataUrl("data:image/png;base64,BBBB", "image/png");
        const [second, first] = bin.getEntries(); // newest first

        const urls = await bin.resolveTrayImages([
            { binId: first.id },
            { binId: second.id },
        ]);

        expect(urls).toEqual([first.dataUrl, second.dataUrl]);
        expect(cropDataUrlMock).not.toHaveBeenCalled();
    });

    it("skips ids whose bin entry is gone", async () => {
        const urls = await bin.resolveTrayImages([
            { binId: "missing" },
            null,
        ]);

        expect(urls).toEqual([]);
    });

    it("applies a stored crop at the API edge for image entries", async () => {
        bin.addDataUrl("data:image/png;base64,AAAA", "image/png");
        const [entry] = bin.getEntries();
        const crop = { x: 0.25, y: 0.25, w: 0.5, h: 0.5 };
        cropDataUrlMock.mockResolvedValue("data:image/png;base64,CROPPED");

        const urls = await bin.resolveTrayImages([{ binId: entry.id, crop }]);

        expect(cropDataUrlMock).toHaveBeenCalledWith(entry.dataUrl, crop);
        expect(urls).toEqual(["data:image/png;base64,CROPPED"]);
    });

    it("ignores a crop on a non-image entry", async () => {
        await bin.addFiles([file("voice.wav", "audio/wav")]);
        const [entry] = bin.getEntries();
        cropDataUrlMock.mockResolvedValue("data:image/png;base64,CROPPED");

        const urls = await bin.resolveTrayImages([
            { binId: entry.id, crop: { x: 0, y: 0, w: 0.5, h: 0.5 } },
        ]);

        expect(cropDataUrlMock).not.toHaveBeenCalled();
        expect(urls).toEqual([entry.dataUrl]);
    });

    it("sends the full image when the crop cannot be rendered", async () => {
        bin.addDataUrl("data:image/png;base64,AAAA", "image/png");
        const [entry] = bin.getEntries();
        cropDataUrlMock.mockRejectedValue(new Error("decode failed"));
        const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

        const urls = await bin.resolveTrayImages([
            { binId: entry.id, crop: { x: 0, y: 0, w: 0.5, h: 0.5 } },
        ]);

        expect(urls).toEqual([entry.dataUrl]);
        expect(warn).toHaveBeenCalled();
        warn.mockRestore();
    });
});

describe("media bin · entryKind", () => {
    it.each([
        ["audio/wav", "audio"],
        ["audio/mpeg", "audio"],
        ["video/mp4", "video"],
        ["image/png", "image"],
        ["image/svg+xml", "image"],
        ["application/octet-stream", "image"],
    ])("groups %s as %s", (mime, kind) => {
        expect(bin.entryKind({ mime })).toBe(kind);
    });

    it("treats a missing entry as an image rather than throwing", () => {
        expect(bin.entryKind(null)).toBe("image");
        expect(bin.entryKind({})).toBe("image");
    });
});

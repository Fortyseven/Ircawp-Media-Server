import { IDBFactory } from "fake-indexeddb";
import { beforeEach, describe, expect, it, vi } from "vitest";

// db.js caches its connection at module level; give every test a fresh
// module and a fresh database.
let db;
beforeEach(async () => {
    globalThis.indexedDB = new IDBFactory();
    vi.resetModules();
    db = await import("./db.js");
});

const imageRecord = (n) => ({
    kind: "image",
    prompt: `image ${n}`,
    images: [{ b64_json: "AAAA" }],
});

const videoRecord = (n) => ({
    kind: "video",
    prompt: `video ${n}`,
    images: [],
    poster: `data:image/jpeg;base64,POSTER${n}`,
    video: { blob: new Blob([`clip-${n}`], { type: "video/mp4" }), fps: 24 },
});

describe("history with videos", () => {
    it("stores a video record with its blob intact", async () => {
        await db.addGeneration(videoRecord(1));

        const [item] = await db.getGenerations();

        expect(item.kind).toBe("video");
        expect(item.video.blob).toBeInstanceOf(Blob);
        expect(item.video.blob.size).toBe("clip-1".length);
        expect(item.video.blob.type).toBe("video/mp4");
        expect(item.poster).toBe("data:image/jpeg;base64,POSTER1");
    });

    it("keeps files for only the newest MAX_VIDEO_BLOBS videos", async () => {
        const total = db.MAX_VIDEO_BLOBS + 2;
        for (let i = 1; i <= total; i++) await db.addGeneration(videoRecord(i));

        const items = await db.getGenerations(); // newest first

        expect(items).toHaveLength(total);
        const withFile = items.filter((item) => item.video.blob);
        expect(withFile).toHaveLength(db.MAX_VIDEO_BLOBS);
        // The two oldest lost their file but are still in the history.
        const [older, oldest] = [items.at(-2), items.at(-1)];
        for (const [item, n] of [
            [older, 2],
            [oldest, 1],
        ]) {
            expect(item.video.blob).toBeNull();
            expect(item.video.expired).toBe(true);
            expect(item.prompt).toBe(`video ${n}`);
            expect(item.poster).toBe(`data:image/jpeg;base64,POSTER${n}`);
        }
        // The newest kept theirs.
        expect(items[0].video.blob).toBeInstanceOf(Blob);
        expect(items[0].video.expired).toBeUndefined();
    });

    it("does not count image records against the video file limit", async () => {
        await db.addGeneration(videoRecord(1));
        for (let i = 0; i < db.MAX_VIDEO_BLOBS + 5; i++) {
            await db.addGeneration(imageRecord(i));
        }

        const items = await db.getGenerations();
        const video = items.find((item) => item.kind === "video");

        expect(video.video.blob).toBeInstanceOf(Blob);
    });

    it("leaves image records untouched when videos are pruned", async () => {
        await db.addGeneration(imageRecord(0));
        for (let i = 1; i <= db.MAX_VIDEO_BLOBS + 1; i++) {
            await db.addGeneration(videoRecord(i));
        }

        const items = await db.getGenerations();
        const image = items.find((item) => item.kind === "image");

        expect(image.images[0].b64_json).toBe("AAAA");
        expect(image.video).toBeUndefined();
    });

    it("still caps the whole history at MAX_HISTORY", async () => {
        for (let i = 0; i < db.MAX_HISTORY + 3; i++) {
            await db.addGeneration(imageRecord(i));
        }

        expect(await db.getGenerations()).toHaveLength(db.MAX_HISTORY);
    });

    it("treats records without a kind as images (existing history)", async () => {
        await db.addGeneration({ prompt: "old", images: [{ b64_json: "AAAA" }] });
        for (let i = 1; i <= db.MAX_VIDEO_BLOBS; i++) {
            await db.addGeneration(videoRecord(i));
        }

        const items = await db.getGenerations();
        const legacy = items.find((item) => item.prompt === "old");

        expect(legacy.images[0].b64_json).toBe("AAAA");
    });
});

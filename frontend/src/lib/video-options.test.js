import { describe, expect, it } from "vitest";
import {
    DEFAULT_VIDEO_SECONDS,
    DEFAULT_VIDEO_SIZE,
    FPS,
    MAX_VIDEO_FRAMES,
    MAX_VIDEO_SECONDS,
    VIDEO_SIZES,
    framesForSeconds,
    lengthSummary,
    snapFrames,
    splitBackends,
} from "./video-options.js";

describe("snapFrames", () => {
    // The server snaps up to the model's 17k+5 grid, minimum 5.
    it.each([
        [1, 5],
        [5, 5],
        [6, 22],
        [22, 22],
        [25, 39],
        [56, 56],
        [120, 124],
        [124, 124],
    ])("%i frames -> %i", (requested, expected) => {
        expect(snapFrames(requested)).toBe(expected);
    });

    it("never exceeds the longest clip the server accepts", () => {
        expect(snapFrames(360)).toBe(MAX_VIDEO_FRAMES);
        expect(snapFrames(10_000)).toBe(MAX_VIDEO_FRAMES);
        expect(MAX_VIDEO_FRAMES).toBe(362);
    });
});

describe("framesForSeconds / lengthSummary", () => {
    it("converts seconds at 24 fps then snaps, like the server", () => {
        expect(FPS).toBe(24);
        expect(framesForSeconds(5)).toBe(124);
        expect(framesForSeconds(1)).toBe(39);
        expect(framesForSeconds(MAX_VIDEO_SECONDS)).toBe(MAX_VIDEO_FRAMES);
    });

    it("describes what will really be rendered", () => {
        expect(lengthSummary(5)).toBe("124 frames · 5.17 s");
        expect(lengthSummary(3)).toBe("73 frames · 3.04 s");
    });

    it("returns an empty summary for unusable input", () => {
        for (const bad of ["", null, undefined, 0, -1, NaN]) {
            expect(lengthSummary(bad)).toBe("");
        }
    });
});

describe("VIDEO_SIZES", () => {
    it("are all multiples of 32 (the model snaps up to 32)", () => {
        for (const { value } of VIDEO_SIZES) {
            const [w, h] = value.split("x").map(Number);
            expect(w % 32, value).toBe(0);
            expect(h % 32, value).toBe(0);
        }
    });

    it("include the default, and it is a sane landscape size", () => {
        expect(VIDEO_SIZES.map((s) => s.value)).toContain(DEFAULT_VIDEO_SIZE);
        expect(DEFAULT_VIDEO_SIZE).toBe("864x480");
    });

    it("has a default length within the supported range", () => {
        expect(DEFAULT_VIDEO_SECONDS).toBeGreaterThan(0);
        expect(DEFAULT_VIDEO_SECONDS).toBeLessThanOrEqual(MAX_VIDEO_SECONDS);
    });
});

describe("splitBackends", () => {
    const capabilities = {
        qwenimage21: { media: "image" },
        flux3klein: {},
        minimaxh3video: { media: "video" },
        pockettts: { media: "audio" },
        kandinskyimagesr: { media: "upscale" },
        unlimitedsvg: { media: "vector" },
    };

    it("sorts audio backends into their own group", () => {
        expect(
            splitBackends(["pockettts", "qwenimage21"], capabilities),
        ).toEqual({
            image: ["qwenimage21"],
            video: [],
            audio: ["pockettts"],
            upscale: [],
            vector: [],
        });
    });

    it("sorts upscalers into their own group", () => {
        expect(
            splitBackends(["kandinskyimagesr", "qwenimage21"], capabilities),
        ).toEqual({
            image: ["qwenimage21"],
            video: [],
            audio: [],
            upscale: ["kandinskyimagesr"],
            vector: [],
        });
    });

    it("sorts vector backends into their own group", () => {
        expect(
            splitBackends(["unlimitedsvg", "qwenimage21"], capabilities),
        ).toEqual({
            image: ["qwenimage21"],
            video: [],
            audio: [],
            upscale: [],
            vector: ["unlimitedsvg"],
        });
    });

    it("separates video backends from image backends, keeping order", () => {
        const out = splitBackends(
            ["minimaxh3video", "qwenimage21", "flux3klein"],
            capabilities,
        );
        expect(out).toEqual({
            image: ["qwenimage21", "flux3klein"],
            video: ["minimaxh3video"],
            audio: [],
            upscale: [],
            vector: [],
        });
    });

    it("treats a backend with unknown capabilities as an image backend", () => {
        expect(splitBackends(["mystery"], {})).toEqual({
            image: ["mystery"],
            video: [],
            audio: [],
            upscale: [],
            vector: [],
        });
    });

    it("does not let an inherited property name hijack a group", () => {
        expect(
            splitBackends(["odd"], { odd: { media: "constructor" } }).image,
        ).toEqual(["odd"]);
    });
});

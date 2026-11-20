// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POSTER_PLACEHOLDER, capturePoster } from "./video.js";

beforeEach(() => {
    URL.createObjectURL = vi.fn(() => "blob:poster-test");
    URL.revokeObjectURL = vi.fn();
    vi.useFakeTimers();
});
afterEach(() => vi.useRealTimers());

describe("capturePoster", () => {
    it("resolves to null when the video never becomes decodable", async () => {
        const poster = capturePoster(new Blob(["not a video"]));

        await vi.advanceTimersByTimeAsync(20_000);

        expect(await poster).toBeNull();
    });

    it("releases its object URL even on failure", async () => {
        const poster = capturePoster(new Blob(["x"]));
        await vi.advanceTimersByTimeAsync(20_000);
        await poster;

        expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:poster-test");
    });

    it("resolves to null when there is no blob", async () => {
        expect(await capturePoster(null)).toBeNull();
    });
});

describe("POSTER_PLACEHOLDER", () => {
    it("is a self-contained SVG data URL", () => {
        expect(POSTER_PLACEHOLDER.startsWith("data:image/svg+xml")).toBe(true);
    });
});

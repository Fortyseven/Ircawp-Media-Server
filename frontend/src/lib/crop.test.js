import { describe, expect, it } from "vitest";
import { sanitizeCrop } from "./crop.js";

describe("sanitizeCrop", () => {
    it("keeps a valid normalized rectangle", () => {
        expect(sanitizeCrop({ x: 0.1, y: 0.2, w: 0.5, h: 0.5 })).toEqual({
            x: 0.1,
            y: 0.2,
            w: 0.5,
            h: 0.5,
        });
    });

    it("keeps the whole-image rectangle", () => {
        expect(sanitizeCrop({ x: 0, y: 0, w: 1, h: 1 })).toEqual({
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        });
    });

    it("ignores extra keys a draft may have picked up", () => {
        expect(
            sanitizeCrop({ x: 0, y: 0, w: 0.5, h: 0.5, binId: "a", foo: 1 }),
        ).toEqual({ x: 0, y: 0, w: 0.5, h: 0.5 });
    });

    it.each([
        ["null", null],
        ["undefined", undefined],
        ["a string", "0,0,0.5,0.5"],
        ["an array", [0, 0, 0.5, 0.5]],
        ["a number", 5],
        ["empty object", {}],
    ])("rejects %s", (_label, value) => {
        expect(sanitizeCrop(value)).toBeNull();
    });

    it.each([
        ["zero width", { x: 0, y: 0, w: 0, h: 0.5 }],
        ["zero height", { x: 0, y: 0, w: 0.5, h: 0 }],
        ["negative width", { x: 0, y: 0, w: -0.5, h: 0.5 }],
        ["negative x", { x: -0.1, y: 0, w: 0.5, h: 0.5 }],
        ["negative y", { x: 0, y: -0.1, w: 0.5, h: 0.5 }],
        ["extends past the right edge", { x: 0.6, y: 0, w: 0.5, h: 0.5 }],
        ["extends past the bottom edge", { x: 0, y: 0.6, w: 0.5, h: 0.5 }],
        ["NaN", { x: NaN, y: 0, w: 0.5, h: 0.5 }],
        ["infinite", { x: 0, y: 0, w: Infinity, h: 0.5 }],
        ["string members", { x: "0", y: 0, w: 0.5, h: 0.5 }],
        ["missing member", { x: 0, y: 0, w: 0.5 }],
    ])("rejects %s", (_label, crop) => {
        expect(sanitizeCrop(crop)).toBeNull();
    });
});

// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { rescaleDrawable } from "./resize.js";

describe("rescaleDrawable", () => {
    let restore;
    let canvases;
    let contexts;

    beforeEach(() => {
        canvases = [];
        contexts = [];
        const proto = HTMLCanvasElement.prototype;
        const original = Object.getOwnPropertyDescriptor(proto, "getContext");
        Object.defineProperty(proto, "getContext", {
            configurable: true,
            value() {
                canvases.push(this);
                const ctx = {
                    drawImage: vi.fn(),
                    imageSmoothingEnabled: false,
                    imageSmoothingQuality: undefined,
                };
                contexts.push(ctx);
                return ctx;
            },
        });
        restore = () =>
            original
                ? Object.defineProperty(proto, "getContext", original)
                : delete proto.getContext;
    });

    afterEach(() => restore());

    const sizes = () => canvases.map((c) => [c.width, c.height]);

    it("halves a 4× downscale through an intermediate size", () => {
        const result = rescaleDrawable({ src: "OUT" }, 4096, 4096, 1024, 1024);

        expect(sizes()).toEqual([
            [2048, 2048],
            [1024, 1024],
        ]);
        expect(result).toBe(canvases[1]);
        expect(contexts).toHaveLength(2);
        for (const ctx of contexts) {
            expect(ctx.imageSmoothingEnabled).toBe(true);
            expect(ctx.imageSmoothingQuality).toBe("high");
            expect(ctx.drawImage).toHaveBeenCalledTimes(1);
        }
        // Second pass draws the intermediate canvas, not the original.
        expect(contexts[1].drawImage.mock.calls[0][0]).toBe(canvases[0]);
        expect(contexts[1].drawImage.mock.calls[0].slice(1)).toEqual([
            0, 0, 1024, 1024,
        ]);
    });

    it("does a single halving pass for a 2× downscale", () => {
        rescaleDrawable({ src: "OUT" }, 1024, 614, 512, 307);

        expect(sizes()).toEqual([[512, 307]]);
    });

    it("lands exactly on an odd target via a clamped final pass", () => {
        rescaleDrawable({ src: "OUT" }, 1025, 613, 512, 307);

        expect(sizes()).toEqual([
            [513, 307],
            [512, 307],
        ]);
    });

    it("draws directly when the target is not smaller than the source", () => {
        const result = rescaleDrawable({ src: "OUT" }, 512, 307, 1024, 614);

        expect(sizes()).toEqual([[1024, 614]]);
        expect(result).toBe(canvases[0]);
    });
});

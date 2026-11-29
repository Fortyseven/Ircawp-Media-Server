import { describe, expect, it } from "vitest";
import {
    creativityHint,
    exceedsLimit,
    factorLabel,
    outputDimensions,
    upscaleSettings,
} from "./upscale-options.js";

describe("upscaleSettings", () => {
    it("reads what the server advertises", () => {
        expect(
            upscaleSettings({
                upscale: {
                    factors: [1, 2, 4],
                    creativity: [0, 8],
                    default_factor: 4,
                    default_creativity: 6,
                    max_output_edge: 4096,
                },
            }),
        ).toEqual({
            factors: [1, 2, 4],
            creativityMin: 0,
            creativityMax: 8,
            defaultFactor: 4,
            defaultCreativity: 6,
            maxOutputEdge: 4096,
        });
    });

    it("falls back safely when the server says nothing", () => {
        for (const caps of [undefined, {}, { upscale: {} }]) {
            expect(upscaleSettings(caps)).toEqual({
                factors: [1, 2, 4],
                creativityMin: 0,
                creativityMax: 8,
                defaultFactor: 2,
                defaultCreativity: 4,
                maxOutputEdge: 8192,
            });
        }
    });

    it("ignores a default factor the backend does not offer", () => {
        const s = upscaleSettings({
            upscale: { factors: [2, 4], default_factor: 1 },
        });
        expect(s.defaultFactor).toBe(2);
    });
});

describe("output size", () => {
    it("scales both edges", () => {
        expect(outputDimensions(512, 307, 4)).toEqual({ width: 2048, height: 1228 });
    });

    it("limits the longest output edge, inclusive, like the server", () => {
        expect(exceedsLimit(2048, 100, 4, 8192)).toBe(false);
        expect(exceedsLimit(2049, 100, 4, 8192)).toBe(true);
        expect(exceedsLimit(100, 2049, 4, 8192)).toBe(true);
    });
});

describe("labels", () => {
    it("names the x1 mode as enhance-only", () => {
        expect(factorLabel(1)).toMatch(/enhance/);
        expect(factorLabel(4)).toBe("×4");
    });

    it("describes creativity from faithful to inventive", () => {
        expect(creativityHint(0)).toBe("most faithful");
        expect(creativityHint(2)).toBe("faithful");
        expect(creativityHint(4)).toBe("balanced");
        expect(creativityHint(6)).toBe("inventive");
        expect(creativityHint(8)).toBe("most inventive");
    });
});

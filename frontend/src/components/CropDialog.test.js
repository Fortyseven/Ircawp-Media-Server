// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { describe, expect, it, vi } from "vitest";

import CropDialog from "./CropDialog.svelte";

const SRC = "data:image/png;base64,AAAA";

// jsdom has no layout, so hand the stage a concrete box before pointing.
function boxStage(width = 200, height = 100) {
    const stage = document.querySelector(".crop-stage");
    stage.getBoundingClientRect = () => ({
        left: 0,
        top: 0,
        width,
        height,
        right: width,
        bottom: height,
        x: 0,
        y: 0,
        toJSON: () => ({}),
    });
    return stage;
}

function drag(stage, [x0, y0], [x1, y1]) {
    fireEvent.pointerDown(stage, {
        clientX: x0,
        clientY: y0,
        button: 0,
        pointerId: 1,
    });
    fireEvent.pointerMove(stage, { clientX: x1, clientY: y1 });
    fireEvent.pointerUp(stage, { pointerId: 1 });
}

describe("CropDialog", () => {
    it("shows the stored crop when the item has one", () => {
        render(CropDialog, {
            src: SRC,
            crop: { x: 0.1, y: 0.2, w: 0.5, h: 0.4 },
            onclose: () => {},
            onapply: () => {},
        });

        const rect = document.querySelector(".crop-rect");
        expect(rect.className).toBe("crop-rect");
        expect(rect.style.left).toBe("10%");
        expect(rect.style.top).toBe("20%");
        expect(rect.style.width).toBe("50%");
        expect(rect.style.height).toBe("40%");
        // A stored crop offers a reset.
        expect(screen.getByRole("button", { name: "reset" })).toBeTruthy();
    });

    it("shows a whole-image frame when the item has no crop", () => {
        render(CropDialog, {
            src: SRC,
            crop: null,
            onclose: () => {},
            onapply: () => {},
        });

        expect(document.querySelector(".crop-rect-full")).not.toBeNull();
        expect(screen.queryByRole("button", { name: "reset" })).toBeNull();
    });

    it("dragging draws a selection that Apply commits in image coordinates", () => {
        const onapply = vi.fn();
        render(CropDialog, {
            src: SRC,
            crop: null,
            onclose: () => {},
            onapply,
        });
        const stage = boxStage(200, 100);

        // Half the width, half the height, from the top-left corner.
        drag(stage, [0, 0], [100, 50]);
        fireEvent.click(screen.getByRole("button", { name: "apply" }));

        expect(onapply).toHaveBeenCalledWith({
            x: 0,
            y: 0,
            w: 0.5,
            h: 0.5,
        });
    });

    it("commits a selection drawn from a corner toward the center", () => {
        const onapply = vi.fn();
        render(CropDialog, {
            src: SRC,
            crop: null,
            onclose: () => {},
            onapply,
        });
        const stage = boxStage(200, 100);

        // Bottom-right quadrant.
        drag(stage, [100, 50], [200, 100]);
        fireEvent.click(screen.getByRole("button", { name: "apply" }));

        expect(onapply).toHaveBeenCalledWith({
            x: 0.5,
            y: 0.5,
            w: 0.5,
            h: 0.5,
        });
    });

    it("a plain click selects the whole image, and applying it clears the crop", () => {
        const onapply = vi.fn();
        render(CropDialog, {
            src: SRC,
            crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 },
            onclose: () => {},
            onapply,
        });
        const stage = boxStage(200, 100);

        // Down and up at the same spot: a click, not a drag.
        drag(stage, [50, 50], [50, 50]);
        fireEvent.click(screen.getByRole("button", { name: "apply" }));

        expect(onapply).toHaveBeenCalledWith(null);
    });

    it("reset applies the whole image immediately", () => {
        const onapply = vi.fn();
        render(CropDialog, {
            src: SRC,
            crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 },
            onclose: () => {},
            onapply,
        });

        fireEvent.click(screen.getByRole("button", { name: "reset" }));

        expect(onapply).toHaveBeenCalledWith(null);
    });

    it("cancel closes without applying", () => {
        const onclose = vi.fn();
        const onapply = vi.fn();
        render(CropDialog, {
            src: SRC,
            crop: null,
            onclose,
            onapply,
        });

        fireEvent.click(screen.getByRole("button", { name: "cancel" }));

        expect(onclose).toHaveBeenCalledTimes(1);
        expect(onapply).not.toHaveBeenCalled();
    });

    it("closes on Escape", () => {
        const onclose = vi.fn();
        render(CropDialog, {
            src: SRC,
            crop: null,
            onclose,
            onapply: () => {},
        });

        fireEvent.keyDown(window, { key: "Escape" });

        expect(onclose).toHaveBeenCalledTimes(1);
    });
});

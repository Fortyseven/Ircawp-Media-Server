// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { describe, expect, it, vi } from "vitest";

const entries = {
    img: { id: "img", mime: "image/png", dataUrl: "data:image/png;base64,IMG" },
    vid: { id: "vid", mime: "video/mp4", dataUrl: "data:video/mp4;base64,VID" },
};

vi.mock("../lib/media-bin.svelte.js", () => ({
    getEntry: (id) => entries[id] ?? null,
    entryKind: (entry) => {
        const type = entry?.mime ?? "";
        if (type.startsWith("audio/")) return "audio";
        if (type.startsWith("video/")) return "video";
        return "image";
    },
}));

import EditingImages from "./EditingImages.svelte";

function mount(props = {}) {
    return render(EditingImages, {
        images: props.images ?? [],
        onbinids: vi.fn(),
        ...props,
    });
}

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

describe("EditingImages · crop", () => {
    it("offers a crop control on image candidates only", () => {
        mount({ images: [{ binId: "img" }, { binId: "vid" }] });

        expect(screen.getByRole("button", { name: "crop image 1" })).toBeTruthy();
        // The video frame has no crop control.
        expect(screen.queryByRole("button", { name: /crop image 2/i })).toBeNull();
    });

    it("opens the crop dialog from the control", () => {
        mount({ images: [{ binId: "img" }] });

        fireEvent.click(screen.getByRole("button", { name: "crop image 1" }));

        expect(screen.getByRole("dialog", { name: "crop image" })).toBeTruthy();
        expect(screen.getByRole("button", { name: "apply" })).toBeTruthy();
        expect(screen.getByRole("button", { name: "cancel" })).toBeTruthy();
    });

    it("shows the cropped region on a candidate that carries a crop", () => {
        mount({
            images: [
                { binId: "img", crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 } },
            ],
        });

        const thumb = document.querySelector(".thumb-img");
        expect(thumb).not.toBeNull();
        expect(thumb.getAttribute("style")).toContain(
            "background-size: 200.000% 200.000%",
        );
        expect(thumb.getAttribute("style")).toContain(
            "background-position: 50% 50%",
        );
        // The control reports an active crop.
        expect(screen.getByRole("button", { name: "re-crop image 1" })).toBeTruthy();
    });

    it("applies a drawn selection to the staged image", () => {
        mount({ images: [{ binId: "img" }] });
        fireEvent.click(screen.getByRole("button", { name: "crop image 1" }));
        const stage = boxStage(200, 100);

        drag(stage, [0, 0], [100, 50]); // top-left quadrant
        fireEvent.click(screen.getByRole("button", { name: "apply" }));

        // The dialog closed and the thumbnail now shows the crop region.
        expect(screen.queryByRole("dialog")).toBeNull();
        const thumb = document.querySelector(".thumb-img");
        expect(thumb).not.toBeNull();
        expect(thumb.getAttribute("style")).toContain(
            "background-size: 200.000% 200.000%",
        );
    });

    it("cancel leaves the stored crop untouched", () => {
        const crop = { x: 0.25, y: 0.25, w: 0.5, h: 0.5 };
        mount({ images: [{ binId: "img", crop }] });
        fireEvent.click(screen.getByRole("button", { name: "re-crop image 1" }));
        const stage = boxStage(200, 100);

        // Draw a different selection, then cancel it.
        drag(stage, [0, 0], [50, 25]);
        fireEvent.click(screen.getByRole("button", { name: "cancel" }));

        const thumb = document.querySelector(".thumb-img");
        expect(thumb.getAttribute("style")).toContain(
            "background-size: 200.000% 200.000%",
        );
    });

    it("reset clears the crop and reverts the thumbnail to the full image", () => {
        mount({
            images: [{ binId: "img", crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 } }],
        });
        fireEvent.click(screen.getByRole("button", { name: "re-crop image 1" }));

        fireEvent.click(screen.getByRole("button", { name: "reset" }));

        expect(screen.queryByRole("dialog")).toBeNull();
        expect(document.querySelector(".thumb-img")).toBeNull();
        expect(document.querySelector(".thumb img")).not.toBeNull();
        // No crop anymore: the control reads "crop", not "re-crop".
        expect(screen.getByRole("button", { name: "crop image 1" })).toBeTruthy();
    });

    it("removing the staged image destroys its crop with it", () => {
        mount({
            images: [
                { binId: "img", crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 } },
                { binId: "vid" },
            ],
        });

        fireEvent.click(screen.getByRole("button", { name: "remove image 1" }));

        // The bin pointer (and its crop) is gone; only the video remains.
        expect(document.querySelector(".thumb-img")).toBeNull();
        expect(document.querySelectorAll(".thumb")).toHaveLength(1);
    });
});

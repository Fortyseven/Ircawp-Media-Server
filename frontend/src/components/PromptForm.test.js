// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { memoryStorage } from "../test-utils/memory-storage.js";

// The media bin talks to IndexedDB; the form only needs its read side.
vi.mock("../lib/media-bin.svelte.js", () => ({
    addDataUrl: () => ({ id: "x" }),
    getEntries: () => [],
    getEntry: (id) => ({ dataUrl: `data:test/${id}` }),
    has: () => true,
    isReady: () => true,
    readImageFiles: async () => [],
    resolve: (ids) => ids.map((id) => `data:test/${id}`),
    setTrayIds: () => {},
}));

import PromptForm from "./PromptForm.svelte";

const capabilities = {
    qwenimage21: {
        media: "image",
        cfg: true,
        cfg_experimental: false,
        seed: true,
        steps: true,
        negative_prompt: true,
        schedulers: ["euler"],
    },
    minimaxh3video: {
        media: "video",
        cfg: false,
        cfg_experimental: false,
        seed: true,
        steps: true,
        negative_prompt: false,
        schedulers: [],
    },
};

function mount(props = {}) {
    const ongenerate = vi.fn();
    const utils = render(PromptForm, {
        backends: ["minimaxh3video", "qwenimage21"],
        defaultBackend: "qwenimage21",
        capabilities,
        generating: false,
        ongenerate,
        onabort: vi.fn(),
        ...props,
    });
    const modelSelect = () => utils.container.querySelector(".model-pick select");
    return { ...utils, ongenerate, modelSelect };
}

const pickModel = (modelSelect, value) =>
    fireEvent.change(modelSelect(), { target: { value } });
const typePrompt = (text) =>
    fireEvent.input(screen.getByPlaceholderText(/prompt here|scene|describe/i), {
        target: { value: text },
    });
const field = (name) => screen.queryByLabelText(new RegExp(`^${name}`, "i"));

beforeEach(() => {
    vi.stubGlobal("localStorage", memoryStorage());
});
afterEach(() => vi.unstubAllGlobals());

describe("PromptForm · model list", () => {
    it("groups image and video models when both exist", () => {
        const { container } = mount();

        const groups = [...container.querySelectorAll(".model-pick optgroup")];
        expect(groups.map((g) => g.label)).toEqual(["image", "video"]);
        expect(
            [...groups[1].querySelectorAll("option")].map((o) => o.value),
        ).toEqual(["minimaxh3video"]);
    });

    it("stays a flat list when there are no video models", () => {
        const { container } = mount({
            backends: ["qwenimage21"],
            capabilities: { qwenimage21: capabilities.qwenimage21 },
        });

        expect(container.querySelector(".model-pick optgroup")).toBeNull();
        expect(container.querySelectorAll(".model-pick option")).toHaveLength(2);
    });
});

describe("PromptForm · image mode (unchanged)", () => {
    it("shows the image controls and none of the video ones", () => {
        mount();

        expect(field("aspect")).not.toBeNull();
        expect(field("output")).not.toBeNull();
        expect(field("images")).not.toBeNull();
        expect(field("seconds")).toBeNull();
        expect(screen.getByRole("button", { name: /^generate$/i })).toBeTruthy();
    });

    it("submits the same parameters as before, with no video kind", async () => {
        const { ongenerate } = mount();

        await typePrompt("a fox");
        await fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));

        const params = ongenerate.mock.calls[0][0];
        expect(params.kind).toBeUndefined();
        expect(params.prompt).toBe("a fox");
        expect(params.outputSize).toBe(1024);
        expect(params.n).toBe(1);
        expect(params.size).toBe("1024x1024");
    });
});

describe("PromptForm · video mode", () => {
    async function videoForm(props) {
        const form = mount(props);
        await pickModel(form.modelSelect, "minimaxh3video");
        return form;
    }

    it("swaps image-only controls for size and length", async () => {
        await videoForm();

        expect(field("aspect")).toBeNull();
        expect(field("output")).toBeNull();
        expect(field("images")).toBeNull();
        expect(field("cfg")).toBeNull();
        expect(field("size")).not.toBeNull();
        expect(field("seconds")).not.toBeNull();
        // Capability-driven controls that still apply.
        expect(field("steps")).not.toBeNull();
        expect(field("seed")).not.toBeNull();
    });

    it("hides prompt rewriting and media resizing, which are image-only", async () => {
        await videoForm();

        expect(screen.queryByText(/rewrite prompt/i)).toBeNull();
        expect(screen.queryByText(/resize media/i)).toBeNull();
    });

    it("offers the video size presets with the default selected", async () => {
        await videoForm();

        const size = field("size");
        expect(size.value).toBe("864x480");
        expect([...size.options].map((o) => o.value)).toContain("640x384");
    });

    it("shows what the chosen length will really render", async () => {
        await videoForm();

        expect(screen.getByText("73 frames · 3.04 s")).toBeTruthy();

        await fireEvent.input(field("seconds"), { target: { value: "5" } });

        expect(screen.getByText("124 frames · 5.17 s")).toBeTruthy();
    });

    it("submits a video request with size, seconds and a seed", async () => {
        const { ongenerate } = await videoForm();

        await typePrompt("a cat surfing");
        await fireEvent.click(
            screen.getByRole("button", { name: /generate video/i }),
        );

        const params = ongenerate.mock.calls[0][0];
        expect(params).toMatchObject({
            kind: "video",
            prompt: "a cat surfing",
            model: "minimaxh3video",
            size: "864x480",
            seconds: 3,
            images: [],
        });
        expect(typeof params.seed).toBe("number");
        expect(params.steps).toBeUndefined();
        // None of the image-only fields leak into a video request.
        for (const key of ["n", "outputSize", "aspectRatio", "rewritePrompt"]) {
            expect(params, key).not.toHaveProperty(key);
        }
    });

    it("sends the size and length the user picked", async () => {
        const { ongenerate } = await videoForm();

        await typePrompt("x");
        await fireEvent.change(field("size"), { target: { value: "640x384" } });
        await fireEvent.input(field("seconds"), { target: { value: "5" } });
        await fireEvent.input(field("steps"), { target: { value: "6" } });
        await fireEvent.click(
            screen.getByRole("button", { name: /generate video/i }),
        );

        expect(ongenerate.mock.calls[0][0]).toMatchObject({
            size: "640x384",
            seconds: 5,
            steps: 6,
        });
    });

    it("refuses an out-of-range length", async () => {
        await videoForm();
        await typePrompt("x");
        const button = () =>
            screen.getByRole("button", { name: /generate video/i });

        for (const bad of ["0", "16", "-2"]) {
            await fireEvent.input(field("seconds"), { target: { value: bad } });
            expect(button().disabled, `seconds=${bad}`).toBe(true);
        }
        await fireEvent.input(field("seconds"), { target: { value: "15" } });
        expect(button().disabled).toBe(false);
    });

    it("sends at most the first two queued images as keyframes", async () => {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "a cat",
                images: [{ binId: "a" }, { binId: "b" }, { binId: "c" }],
                settings: { model: "minimaxh3video" },
            }),
        );
        const { ongenerate } = mount();

        expect(screen.getByText(/only the first two/i)).toBeTruthy();
        await fireEvent.click(screen.getByRole("button", { name: /animate/i }));

        expect(ongenerate.mock.calls[0][0].images).toEqual([
            "data:test/a",
            "data:test/b",
        ]);
    });

    it("labels the keyframe tray as first and last frame", async () => {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "a cat",
                images: [{ binId: "a" }, { binId: "b" }],
                settings: { model: "minimaxh3video" },
            }),
        );
        mount();

        expect(screen.getByText("first frame")).toBeTruthy();
        expect(screen.getByText("last frame")).toBeTruthy();
    });

    it("remembers the video choices in the draft", async () => {
        await videoForm();
        await fireEvent.change(field("size"), { target: { value: "480x864" } });
        await fireEvent.input(field("seconds"), { target: { value: "4" } });

        const draft = JSON.parse(localStorage.getItem("ircawp-media-draft"));
        expect(draft.settings).toMatchObject({
            model: "minimaxh3video",
            videoSize: "480x864",
            videoSeconds: 4,
        });
    });
});

describe("PromptForm · video match source", () => {
    const withDraft = (images, settings = {}) =>
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "a cat",
                images: images.map((binId) => ({ binId })),
                settings: { model: "minimaxh3video", ...settings },
            }),
        );
    const sizeValues = () => [...field("size").options].map((o) => o.value);
    const generate = () =>
        fireEvent.click(screen.getByRole("button", { name: /animate|generate video/i }));

    it("offers match source only while a keyframe is queued", () => {
        withDraft([]);
        const plain = mount();
        expect(sizeValues()).not.toContain("match-source");
        expect(field("output")).toBeNull();
        plain.unmount();

        withDraft(["a"], { videoSize: "match-source" });
        mount();
        expect(sizeValues()[0]).toBe("match-source");
    });

    it("switches to match source when the first keyframe is added", async () => {
        withDraft([]);
        const { component } = mount();
        expect(field("size").value).toBe("864x480");

        component.addBinIds(["a"]);

        await waitFor(() => expect(field("size").value).toBe("match-source"));
        expect(field("output").value).toBe("640");
    });

    it("falls back to the default preset when no keyframe is left", () => {
        withDraft([], { videoSize: "match-source" });
        mount();

        expect(field("size").value).toBe("864x480");
        expect(field("output")).toBeNull();
    });

    it("sends the output edge, and no size, for a match-source request", async () => {
        withDraft(["a"], { videoSize: "match-source", videoOutputSize: 512 });
        const { ongenerate } = mount();

        await generate();

        const params = ongenerate.mock.calls[0][0];
        expect(params).toMatchObject({
            kind: "video",
            outputSize: 512,
            images: ["data:test/a"],
        });
        expect(params.size).toBeUndefined();
    });

    it("defaults the match-source edge to 640, below the image default", async () => {
        withDraft(["a"], { videoSize: "match-source" });
        const { ongenerate } = mount();

        await generate();

        expect(ongenerate.mock.calls[0][0].outputSize).toBe(640);
    });

    it("sends a chosen preset and no edge even with keyframes queued", async () => {
        withDraft(["a"], { videoSize: "640x384" });
        const { ongenerate } = mount();

        expect(field("output")).toBeNull();
        await generate();

        const params = ongenerate.mock.calls[0][0];
        expect(params.size).toBe("640x384");
        expect(params.outputSize).toBeUndefined();
    });

    it("refuses an out-of-range output edge", async () => {
        withDraft(["a"], { videoSize: "match-source" });
        mount();
        const button = () =>
            screen.getByRole("button", { name: /animate|generate video/i });

        for (const bad of ["100", "5000", ""]) {
            await fireEvent.input(field("output"), { target: { value: bad } });
            expect(button().disabled, `output=${bad}`).toBe(true);
        }
        await fireEvent.input(field("output"), { target: { value: "768" } });
        expect(button().disabled).toBe(false);
    });

    it("remembers the output edge in the draft", async () => {
        withDraft(["a"], { videoSize: "match-source" });
        mount();

        await fireEvent.input(field("output"), { target: { value: "576" } });

        const draft = JSON.parse(localStorage.getItem("ircawp-media-draft"));
        expect(draft.settings).toMatchObject({
            videoSize: "match-source",
            videoOutputSize: 576,
        });
    });
});

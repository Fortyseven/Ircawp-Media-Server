// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { memoryStorage } from "../test-utils/memory-storage.js";

const bin = vi.hoisted(() => ({ entries: [] }));

vi.mock("../lib/api.js", () => ({
    getVoices: vi.fn(),
    promptFromImages: vi.fn(),
    unloadBackends: vi.fn(),
}));

// The media bin talks to IndexedDB; the form only needs its read side.
vi.mock("../lib/media-bin.svelte.js", () => ({
    addDataUrl: () => ({ id: "x" }),
    getEntries: () => bin.entries,
    isAudioEntry: (entry) => entry?.mime?.startsWith("audio/"),
    entryKind: (entry) => {
        const type = entry?.mime ?? "";
        if (type.startsWith("audio/")) return "audio";
        if (type.startsWith("video/")) return "video";
        return "image";
    },
    getEntry: (id) => ({ dataUrl: `data:test/${id}` }),
    has: () => true,
    isReady: () => true,
    readImageFiles: async () => [],
    resolve: (ids) => ids.map((id) => `data:test/${id}`),
    resolveTrayImages: async (items) =>
        (items ?? []).map(
            (i) => `data:test/${i.binId}${i.crop ? "#cropped" : ""}`,
        ),
    setTrayIds: () => {},
}));

import PromptForm from "./PromptForm.svelte";
import { getVoices } from "../lib/api.js";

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
    kandinskyimagesr: {
        media: "upscale",
        cfg: false,
        cfg_experimental: false,
        seed: false,
        steps: false,
        negative_prompt: false,
        schedulers: [],
        upscale: {
            factors: [1, 2, 4],
            creativity: [0, 8],
            default_factor: 2,
            default_creativity: 4,
            max_output_edge: 8192,
        },
    },
    unlimitedsvg: {
        media: "vector",
        cfg: false,
        cfg_experimental: false,
        seed: false,
        steps: false,
        negative_prompt: false,
        schedulers: [],
        vector: {
            temperature: [0, 1],
            default_temperature: 0,
            max_new_tokens: 30000,
            max_seconds: 600,
        },
    },
    pockettts: {
        media: "audio",
        cfg: false,
        cfg_experimental: false,
        seed: true,
        steps: false,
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
    bin.entries = [];
    getVoices.mockResolvedValue({
        default: "alba",
        data: [
            { id: "alba", object: "voice" },
            { id: "marius", object: "voice" },
            { id: "voice_old", object: "voice", name: "stale", custom: true },
        ],
    });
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

    it("adds a speech group when there are speech models", () => {
        const { container } = mount({
            backends: ["minimaxh3video", "pockettts", "qwenimage21"],
        });

        const groups = [...container.querySelectorAll(".model-pick optgroup")];
        expect(groups.map((g) => g.label)).toEqual(["image", "video", "speech"]);
        expect(
            [...groups[2].querySelectorAll("option")].map((o) => o.value),
        ).toEqual(["pockettts"]);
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

    it("sends the cropped region for a queued image that carries a crop", async () => {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "a fox",
                images: [
                    { binId: "a", crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 } },
                ],
                settings: {},
            }),
        );
        const { ongenerate } = mount();

        await fireEvent.click(screen.getByRole("button", { name: /^edit$/i }));

        expect(ongenerate.mock.calls[0][0].images).toEqual([
            "data:test/a#cropped",
        ]);
    });

    it("drops a stored crop the sanitizer rejects, but keeps the image", async () => {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "a fox",
                images: [{ binId: "a", crop: { x: 9, y: 0, w: 0.5, h: 0.5 } }],
                settings: {},
            }),
        );
        const { ongenerate } = mount();

        await fireEvent.click(screen.getByRole("button", { name: /^edit$/i }));

        // The image survives at full size.
        expect(ongenerate.mock.calls[0][0].images).toEqual(["data:test/a"]);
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


describe("PromptForm · speech mode", () => {
    const clip = (id, name, mime = "audio/wav") => ({
        id,
        name,
        mime,
        dataUrl: `data:${mime};base64,${id}`,
    });

    async function speechForm(props) {
        const form = mount({
            backends: ["minimaxh3video", "pockettts", "qwenimage21"],
            ...props,
        });
        await pickModel(form.modelSelect, "pockettts");
        await waitFor(() => expect(getVoices).toHaveBeenCalled());
        return form;
    }
    const textBox = () => screen.getByPlaceholderText(/text to speak/i);
    const voiceSelect = () => screen.getByRole("combobox", { name: /^voice$/i });
    const speak = () => screen.getByRole("button", { name: /^speak$/i });

    it("replaces templates, images and sizing with text, voice, speed and format", async () => {
        await speechForm();

        expect(field("template")).toBeNull();
        expect(screen.queryByText("manage")).toBeNull();
        expect(screen.queryByLabelText(/editing images/i)).toBeNull();
        expect(screen.queryByText(/rewrite prompt/i)).toBeNull();
        expect(field("aspect")).toBeNull();
        expect(field("output")).toBeNull();
        expect(field("images")).toBeNull();
        expect(field("steps")).toBeNull();
        expect(field("cfg")).toBeNull();
        expect(field("speed")).not.toBeNull();
        expect(field("format")).not.toBeNull();
        expect(field("seed")).not.toBeNull();
        expect(screen.getByText("text")).toBeTruthy();
        expect(speak()).toBeTruthy();
    });

    it("lists the server's built-in voices but never its stale cloned ones", async () => {
        await speechForm();

        await waitFor(() =>
            expect(
                [...voiceSelect().querySelectorAll("option")].map((o) => o.value),
            ).toEqual(["", "alba", "marius"]),
        );
        expect(getVoices).toHaveBeenCalledWith("pockettts");
        expect(voiceSelect().querySelector("option").textContent).toContain("alba");
    });

    it("offers media-bin audio clips as voices to clone, and no images", async () => {
        bin.entries = [
            { id: "img", mime: "image/png", dataUrl: "data:image/png;base64,x" },
            clip("c1", "me.wav"),
            clip("c2", "friend.mp3", "audio/mpeg"),
        ];
        await speechForm();

        const group = voiceSelect().querySelector('optgroup[label="clone from media bin"]');
        expect([...group.querySelectorAll("option")].map((o) => o.textContent.trim())).toEqual([
            "me.wav",
            "friend.mp3",
        ]);
    });

    it("submits a built-in voice by name, with the text as the prompt", async () => {
        const { ongenerate } = await speechForm();
        await waitFor(() => expect(voiceSelect().querySelectorAll("option")).toHaveLength(3));

        await fireEvent.input(textBox(), { target: { value: "  Hello there.  " } });
        await fireEvent.change(voiceSelect(), { target: { value: "marius" } });
        await fireEvent.click(speak());

        const params = ongenerate.mock.calls[0][0];
        expect(params).toMatchObject({
            kind: "audio",
            prompt: "Hello there.",
            model: "pockettts",
            voice: "marius",
            voiceName: "marius",
            speed: 1,
            format: "mp3",
        });
        expect(params.voiceSample).toBeUndefined();
        expect(typeof params.seed).toBe("number");
        expect(params.images).toBeUndefined();
    });

    it("sends the sample itself, not a voice name, when a bin clip is chosen", async () => {
        bin.entries = [clip("c1", "me.wav")];
        const { ongenerate } = await speechForm();

        await fireEvent.input(textBox(), { target: { value: "Clone me." } });
        await fireEvent.change(voiceSelect(), { target: { value: "bin:c1" } });
        await fireEvent.click(speak());

        const params = ongenerate.mock.calls[0][0];
        expect(params.voice).toBeUndefined();
        expect(params.voiceSample).toBe("data:audio/wav;base64,c1");
        expect(params.voiceName).toBe("me.wav");
    });

    it("takes a clip dropped from the media bin as the voice", async () => {
        bin.entries = [clip("c1", "me.wav")];
        const { ongenerate } = await speechForm();
        const target = screen.getByRole("group", { name: /^voice$/i });

        await fireEvent.drop(target, {
            dataTransfer: {
                types: ["application/x-ircawp-bin-audio"],
                getData: () => JSON.stringify(["c1"]),
            },
        });
        await fireEvent.input(textBox(), { target: { value: "Hi." } });
        await fireEvent.click(speak());

        expect(ongenerate.mock.calls[0][0].voiceSample).toBe("data:audio/wav;base64,c1");
    });

    it("ignores an image dragged from the bin onto the voice field", async () => {
        const { ongenerate } = await speechForm();
        const target = screen.getByRole("group", { name: /^voice$/i });

        await fireEvent.drop(target, {
            dataTransfer: {
                types: ["application/x-ircawp-bin"],
                getData: () => JSON.stringify(["img"]),
            },
        });
        await fireEvent.input(textBox(), { target: { value: "Hi." } });
        await fireEvent.click(speak());

        expect(ongenerate.mock.calls[0][0].voiceSample).toBeUndefined();
    });

    it("falls back to the default voice when the chosen clip was deleted since", async () => {
        bin.entries = [clip("c1", "me.wav")];
        const first = await speechForm();
        await fireEvent.change(voiceSelect(), { target: { value: "bin:c1" } });
        first.unmount();

        // The choice survives in the saved draft; the clip no longer does.
        bin.entries = [];
        const { ongenerate } = await speechForm();
        expect(voiceSelect().value).toBe("");
        await fireEvent.input(textBox(), { target: { value: "Hi." } });
        await fireEvent.click(speak());

        const params = ongenerate.mock.calls[0][0];
        expect(params.voiceSample).toBeUndefined();
        expect(params.voice).toBeUndefined();
    });

    it("sends the chosen speed and format", async () => {
        const { ongenerate } = await speechForm();

        await fireEvent.input(textBox(), { target: { value: "Fast." } });
        await fireEvent.input(field("speed"), { target: { value: "1.5" } });
        await fireEvent.change(field("format"), { target: { value: "wav" } });
        await fireEvent.click(speak());

        expect(ongenerate.mock.calls[0][0]).toMatchObject({ speed: 1.5, format: "wav" });
    });

    it("keeps the chosen seed", async () => {
        const { ongenerate } = await speechForm();

        await fireEvent.input(textBox(), { target: { value: "Again." } });
        await fireEvent.input(field("seed"), { target: { value: "42" } });
        await fireEvent.click(speak());

        expect(ongenerate.mock.calls[0][0].seed).toBe(42);
    });

    it("refuses an empty text, text over the server's limit, and a speed out of range", async () => {
        await speechForm();
        expect(speak().disabled).toBe(true);

        await fireEvent.input(textBox(), { target: { value: "a".repeat(4097) } });
        expect(speak().disabled).toBe(true);
        expect(screen.getByText(/4097 \/ 4096/)).toBeTruthy();

        await fireEvent.input(textBox(), { target: { value: "a".repeat(4096) } });
        expect(speak().disabled).toBe(false);

        await fireEvent.input(field("speed"), { target: { value: "5" } });
        expect(speak().disabled).toBe(true);
        await fireEvent.input(field("speed"), { target: { value: "0.2" } });
        expect(speak().disabled).toBe(true);
        await fireEvent.input(field("speed"), { target: { value: "0.25" } });
        expect(speak().disabled).toBe(false);
    });

    it("never applies a template to the text, even one chosen earlier", async () => {
        localStorage.setItem(
            "ircawp-media-templates",
            JSON.stringify({
                templates: [{ name: "pixar", body: "pixar style, {prompt}" }],
            }),
        );
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({ settings: { templateName: "pixar" } }),
        );
        const { ongenerate, modelSelect } = await speechForm();

        await fireEvent.input(textBox(), { target: { value: "Plain words." } });
        await fireEvent.click(speak());
        expect(ongenerate.mock.calls[0][0].prompt).toBe("Plain words.");

        // The same template is live in image mode, so the check above is real.
        await pickModel(modelSelect, "qwenimage21");
        await fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));
        expect(ongenerate.mock.calls[1][0].prompt).toBe("pixar style, Plain words.");
    });

    it("does not describe an image dropped on the text box", async () => {
        await speechForm();

        await fireEvent.drop(textBox(), {
            dataTransfer: {
                types: ["Files"],
                getData: () => "",
                files: [new File(["x"], "a.png", { type: "image/png" })],
            },
        });

        expect(textBox().value).toBe("");
    });

    it("reports a voice list failure without blocking speech", async () => {
        getVoices.mockRejectedValue(new Error("HTTP 500"));
        const { ongenerate } = await speechForm();

        await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("HTTP 500"));
        await fireEvent.input(textBox(), { target: { value: "Still works." } });
        await fireEvent.click(speak());

        expect(ongenerate).toHaveBeenCalled();
    });

    it("leaves image mode untouched after switching back", async () => {
        const form = await speechForm();

        await pickModel(form.modelSelect, "qwenimage21");

        expect(field("aspect")).not.toBeNull();
        expect(field("template")).not.toBeNull();
        expect(field("speed")).toBeNull();
    });
});


describe("PromptForm · upscale mode", () => {
    // jsdom never decodes images, so stand in for the browser's probe.
    function stubImageSize(width, height) {
        vi.stubGlobal(
            "Image",
            class {
                set src(value) {
                    this._src = value;
                    queueMicrotask(() => {
                        this.naturalWidth = width;
                        this.naturalHeight = height;
                        this.onload?.();
                    });
                }
                get src() {
                    return this._src;
                }
            },
        );
    }

    const withUpscaler = (props) =>
        mount({
            backends: ["kandinskyimagesr", "minimaxh3video", "qwenimage21"],
            ...props,
        });

    function queueSource(binIds = ["src1"], settings = {}) {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "",
                images: binIds.map((binId) => ({ binId })),
                settings: { model: "kandinskyimagesr", ...settings },
            }),
        );
    }

    async function upscaleForm(props) {
        const form = withUpscaler(props);
        await pickModel(form.modelSelect, "kandinskyimagesr");
        return form;
    }

    it("lists upscalers in their own group", () => {
        const { modelSelect } = withUpscaler();
        const group = modelSelect().querySelector('optgroup[label="upscale"]');
        expect([...group.querySelectorAll("option")].map((o) => o.value)).toEqual([
            "kandinskyimagesr",
        ]);
    });

    it("replaces prompt, templates and sampling controls with scale and creativity", async () => {
        await upscaleForm();

        expect(screen.queryByPlaceholderText(/prompt here/i)).toBeNull();
        expect(field("template")).toBeNull();
        expect(field("aspect")).toBeNull();
        expect(field("output")).toBeNull();
        expect(field("images")).toBeNull();
        expect(field("seed")).toBeNull();
        expect(field("steps")).toBeNull();
        expect(field("cfg")).toBeNull();
        expect(screen.queryByText("rewrite prompt")).toBeNull();
        expect(field("scale")).not.toBeNull();
        expect(field("creativity")).not.toBeNull();
    });

    it("offers the advertised factors and starts on the server's defaults", async () => {
        await upscaleForm();

        const scale = field("scale");
        expect([...scale.querySelectorAll("option")].map((o) => o.value)).toEqual([
            "1",
            "2",
            "4",
        ]);
        expect(scale.value).toBe("2");
        expect(field("creativity").value).toBe("4");
    });

    it("cannot submit without a source image", async () => {
        await upscaleForm();

        expect(screen.getByRole("button", { name: /^upscale$/i }).disabled).toBe(true);
    });

    it("submits the queued image with the chosen scale and creativity, and no prompt", async () => {
        queueSource(["src1"]);
        const { ongenerate } = await upscaleForm();

        await fireEvent.change(field("scale"), { target: { value: "4" } });
        await fireEvent.input(field("creativity"), { target: { value: "7" } });
        await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));

        expect(ongenerate).toHaveBeenCalledTimes(1);
        expect(ongenerate.mock.calls[0][0]).toEqual({
            kind: "upscale",
            model: "kandinskyimagesr",
            image: "data:test/src1",
            upscaleFactor: 4,
            creativity: 7,
        });
    });

    it("sends the cropped source when the queued source carries a crop", async () => {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "",
                images: [
                    { binId: "src1", crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 } },
                ],
                settings: { model: "kandinskyimagesr" },
            }),
        );
        const { ongenerate } = await upscaleForm();

        await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));

        expect(ongenerate.mock.calls[0][0].image).toBe("data:test/src1#cropped");
    });

    it("sends the defaults explicitly when nothing was touched, including creativity 0", async () => {
        queueSource(["src1"]);
        const { ongenerate } = await upscaleForm();

        await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));
        expect(ongenerate.mock.calls[0][0]).toMatchObject({
            upscaleFactor: 2,
            creativity: 4,
        });

        await fireEvent.input(field("creativity"), { target: { value: "0" } });
        await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));
        expect(ongenerate.mock.calls[1][0].creativity).toBe(0);
    });

    it("only upscales the first of several queued images, and says so", async () => {
        queueSource(["a", "b"]);
        const { ongenerate } = await upscaleForm();

        expect(screen.getByText(/only the first image is upscaled/i)).toBeTruthy();
        await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));
        expect(ongenerate.mock.calls[0][0].image).toBe("data:test/a");
    });

    it("shows what the output will be", async () => {
        stubImageSize(512, 307);
        queueSource(["src1"]);
        await upscaleForm();

        expect(await screen.findByText(/512×307 → 1024×614/)).toBeTruthy();
        await fireEvent.change(field("scale"), { target: { value: "4" } });
        expect(await screen.findByText(/512×307 → 2048×1228/)).toBeTruthy();
    });

    it("refuses an output over the server's limit before sending anything", async () => {
        stubImageSize(3000, 100);
        queueSource(["src1"]);
        const { ongenerate } = await upscaleForm();

        await fireEvent.change(field("scale"), { target: { value: "4" } });

        const warning = await screen.findByRole("alert");
        expect(warning.textContent).toMatch(/12000×400 is over the\s+8192px limit/);
        const button = screen.getByRole("button", { name: /^upscale$/i });
        expect(button.disabled).toBe(true);
        await fireEvent.click(button);
        expect(ongenerate).not.toHaveBeenCalled();

        await fireEvent.change(field("scale"), { target: { value: "2" } });
        await waitFor(() => expect(button.disabled).toBe(false));
    });

    it("uses the server's own cap, not a hardcoded one", async () => {
        stubImageSize(1000, 100);
        queueSource(["src1"]);
        const tight = structuredClone(capabilities);
        tight.kandinskyimagesr.upscale.max_output_edge = 1500;
        await upscaleForm({ capabilities: tight });

        expect(await screen.findByRole("alert")).toBeTruthy();
    });

    it("a new drop from the media bin replaces the source", async () => {
        queueSource(["old"]);
        const form = withUpscaler();
        await pickModel(form.modelSelect, "kandinskyimagesr");

        form.component.addBinIds(["new"]);
        await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));

        expect(form.ongenerate.mock.calls[0][0].image).toBe("data:test/new");
    });

    it("remembers the choices in the draft", async () => {
        queueSource(["src1"]);
        await upscaleForm();

        await fireEvent.change(field("scale"), { target: { value: "1" } });
        await fireEvent.input(field("creativity"), { target: { value: "2" } });

        await waitFor(() => {
            const draft = JSON.parse(localStorage.getItem("ircawp-media-draft"));
            expect(draft.settings).toMatchObject({
                model: "kandinskyimagesr",
                upscaleFactor: 1,
                upscaleCreativity: 2,
            });
        });
    });

    it("ignores a remembered scale the backend no longer offers", async () => {
        queueSource(["src1"], { upscaleFactor: 3, upscaleCreativity: 99 });
        const { ongenerate } = withUpscaler();

        await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));

        expect(ongenerate.mock.calls[0][0]).toMatchObject({
            upscaleFactor: 2,
            creativity: 4,
        });
    });

    it("leaves image mode untouched after switching back", async () => {
        const form = await upscaleForm();
        await pickModel(form.modelSelect, "qwenimage21");

        expect(field("aspect")).not.toBeNull();
        expect(field("scale")).toBeNull();
        expect(screen.getByPlaceholderText(/prompt here/i)).toBeTruthy();
    });
});

describe("PromptForm · vectorize mode", () => {
    const withVectorizer = (props) =>
        mount({
            backends: ["unlimitedsvg", "kandinskyimagesr", "minimaxh3video", "qwenimage21"],
            ...props,
        });

    function queueSource(binIds = ["src1"], settings = {}) {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "",
                images: binIds.map((binId) => ({ binId })),
                settings: { model: "unlimitedsvg", ...settings },
            }),
        );
    }

    async function vectorForm(props) {
        const form = withVectorizer(props);
        await pickModel(form.modelSelect, "unlimitedsvg");
        return form;
    }

    const vectorizeButton = () =>
        screen.getByRole("button", { name: /^vectorize$/i });

    it("lists vectorizers in their own group, apart from upscalers", () => {
        const { modelSelect } = withVectorizer();

        const group = modelSelect().querySelector('optgroup[label="vectorize"]');
        expect(group).not.toBeNull();
        expect([...group.querySelectorAll("option")].map((o) => o.value)).toEqual([
            "unlimitedsvg",
        ]);
        const upscale = modelSelect().querySelector('optgroup[label="upscale"]');
        expect(
            [...upscale.querySelectorAll("option")].map((o) => o.value),
        ).toEqual(["kandinskyimagesr"]);
    });

    it("hides the prompt, rewrite and every sampling, size and count control", async () => {
        await vectorForm();

        expect(screen.queryByPlaceholderText(/prompt here|scene|describe/i)).toBeNull();
        expect(screen.queryByRole("textbox")).toBeNull();
        expect(screen.queryByText("rewrite prompt")).toBeNull();
        expect(field("template")).toBeNull();
        expect(field("aspect")).toBeNull();
        expect(field("output")).toBeNull();
        expect(field("size")).toBeNull();
        expect(field("images")).toBeNull();
        expect(field("seed")).toBeNull();
        expect(field("steps")).toBeNull();
        expect(field("scheduler")).toBeNull();
        expect(field("cfg")).toBeNull();
        expect(field("negative")).toBeNull();
        expect(field("scale")).toBeNull();
        expect(field("creativity")).toBeNull();
        expect(field("seconds")).toBeNull();
        expect(field("temperature")).not.toBeNull();
    });

    it("tells the user to drop the image to vectorize", async () => {
        await vectorForm();

        expect(screen.getByText(/drop the image to vectorize here from the media bin/i)).toBeTruthy();
    });

    it("cannot submit without a source image", async () => {
        await vectorForm();
        expect(vectorizeButton().disabled).toBe(true);
    });

    it("enables the button once an image is queued, without any prompt", async () => {
        queueSource(["src1"]);
        await vectorForm();

        expect(vectorizeButton().disabled).toBe(false);
    });

    it("shows a busy, disabled button while generating", async () => {
        queueSource(["src1"]);
        const form = withVectorizer();
        await pickModel(form.modelSelect, "unlimitedsvg");
        await form.rerender({ generating: true });

        expect(screen.queryByRole("button", { name: /^vectorize$/i })).toBeNull();
        const busy = screen.getByRole("button", { name: /^vectorizing…$/i });
        expect(busy.disabled).toBe(true);
    });

    it("offers a temperature slider on the advertised range, starting at the server default", async () => {
        await vectorForm();

        const temperature = field("temperature");
        expect(temperature.type).toBe("range");
        expect(temperature.min).toBe("0");
        expect(temperature.max).toBe("1");
        expect(temperature.step).toBe("0.05");
        expect(Number(temperature.value)).toBe(0);
        expect(screen.getByText(/deterministic/i)).toBeTruthy();
    });

    it("takes the temperature range and default from the capabilities", async () => {
        const custom = structuredClone(capabilities);
        custom.unlimitedsvg.vector.temperature = [0, 0.8];
        custom.unlimitedsvg.vector.default_temperature = 0.4;
        await vectorForm({ capabilities: custom });

        const temperature = field("temperature");
        expect(temperature.min).toBe("0");
        expect(temperature.max).toBe("0.8");
        expect(Number(temperature.value)).toBe(0.4);
    });

    it("falls back to 0 within [0, 1] when the capability lacks the fields", async () => {
        const bare = structuredClone(capabilities);
        bare.unlimitedsvg.vector = {};
        await vectorForm({ capabilities: bare });

        const temperature = field("temperature");
        expect(temperature.min).toBe("0");
        expect(temperature.max).toBe("1");
        expect(Number(temperature.value)).toBe(0);
    });

    it("falls back the same way when there is no vector capability at all", async () => {
        const bare = structuredClone(capabilities);
        delete bare.unlimitedsvg.vector;
        await vectorForm({ capabilities: bare });

        const temperature = field("temperature");
        expect(temperature.min).toBe("0");
        expect(temperature.max).toBe("1");
        expect(Number(temperature.value)).toBe(0);
    });

    it("submits only the vector kind, model and image when the slider was not touched", async () => {
        queueSource(["src1"]);
        const { ongenerate } = await vectorForm();

        await fireEvent.click(vectorizeButton());

        expect(ongenerate).toHaveBeenCalledTimes(1);
        const params = ongenerate.mock.calls[0][0];
        expect(params.kind).toBe("vector");
        expect(params.model).toBe("unlimitedsvg");
        expect(params.image).toBe("data:test/src1");
        expect(params.temperature).toBeUndefined();
        for (const key of Object.keys(params)) {
            expect(["kind", "model", "image", "temperature"]).toContain(key);
        }
    });

    it("sends the temperature the user chose", async () => {
        queueSource(["src1"]);
        const { ongenerate } = await vectorForm();

        await fireEvent.input(field("temperature"), { target: { value: "0.35" } });
        await fireEvent.click(vectorizeButton());

        expect(ongenerate.mock.calls[0][0]).toEqual({
            kind: "vector",
            model: "unlimitedsvg",
            image: "data:test/src1",
            temperature: 0.35,
        });
    });

    it("sends a user-chosen temperature of 0 as 0, not as unset", async () => {
        queueSource(["src1"]);
        const custom = structuredClone(capabilities);
        custom.unlimitedsvg.vector.default_temperature = 0.5;
        const { ongenerate } = await vectorForm({ capabilities: custom });

        await fireEvent.input(field("temperature"), { target: { value: "0" } });
        await fireEvent.click(vectorizeButton());

        expect(ongenerate.mock.calls[0][0].temperature).toBe(0);
    });

    it("sends the cropped source when the queued source carries a crop", async () => {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "",
                images: [
                    { binId: "src1", crop: { x: 0.25, y: 0.25, w: 0.5, h: 0.5 } },
                ],
                settings: { model: "unlimitedsvg" },
            }),
        );
        const { ongenerate } = await vectorForm();

        await fireEvent.click(vectorizeButton());

        expect(ongenerate.mock.calls[0][0].image).toBe("data:test/src1#cropped");
    });

    it("only vectorizes the first of several queued images, and says so", async () => {
        queueSource(["a", "b"]);
        const { ongenerate } = await vectorForm();

        expect(screen.getByText(/only the first image is vectorized/i)).toBeTruthy();
        await fireEvent.click(vectorizeButton());
        expect(ongenerate.mock.calls[0][0].image).toBe("data:test/a");
    });

    it("a new drop from the media bin replaces the source", async () => {
        queueSource(["old"]);
        const form = await vectorForm();

        form.component.addBinIds(["new"]);
        await fireEvent.click(vectorizeButton());

        expect(form.ongenerate.mock.calls[0][0].image).toBe("data:test/new");
    });

    it("leaves image mode untouched after switching back", async () => {
        const form = await vectorForm();
        await pickModel(form.modelSelect, "qwenimage21");

        expect(field("aspect")).not.toBeNull();
        expect(field("temperature")).toBeNull();
        expect(screen.getByPlaceholderText(/prompt here/i)).toBeTruthy();
        expect(screen.getByRole("button", { name: /^generate$/i })).toBeTruthy();
    });
});

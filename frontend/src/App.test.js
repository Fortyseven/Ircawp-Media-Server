// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { memoryStorage } from "./test-utils/memory-storage.js";

vi.mock("./lib/api.js", () => ({
    getBackends: vi.fn(),
    createImage: vi.fn(),
    createVideo: vi.fn(),
    createUpscale: vi.fn(),
    createVectorization: vi.fn(),
    createSpeech: vi.fn(),
    createVoice: vi.fn(),
    getVoices: vi.fn(),
    cancelImage: vi.fn(),
    cancelVideo: vi.fn(),
    cancelAudio: vi.fn(),
    getImageProgress: vi.fn(),
    getVideoProgress: vi.fn(),
    getAudioProgress: vi.fn(),
    fetchVideoBlob: vi.fn(),
    rewritePrompt: vi.fn(),
    promptFromImages: vi.fn(),
    unloadBackends: vi.fn(),
}));
vi.mock("./lib/db.js", () => ({
    getGenerations: vi.fn(async () => []),
    addGeneration: vi.fn(async () => 1),
    deleteGeneration: vi.fn(async () => {}),
    clearHistory: vi.fn(async () => {}),
}));
const bin = vi.hoisted(() => ({ entries: [] }));

vi.mock("./lib/media-bin.svelte.js", () => ({
    addDataUrl: () => ({ id: "x" }),
    getEntries: () => bin.entries,
    getEntry: () => null,
    has: () => true,
    importHistoryImage: vi.fn(),
    importHistoryAudio: vi.fn(),
    isAudioEntry: (entry) => entry?.mime?.startsWith("audio/"),
    entryKind: (entry) => {
        const type = entry?.mime ?? "";
        if (type.startsWith("audio/")) return "audio";
        if (type.startsWith("video/")) return "video";
        return "image";
    },
    initMediaBin: async () => {},
    isReady: () => true,
    readImageFiles: async () => [],
    resolve: (ids) => ids.map((id) => `data:test/${id}`),
    resolveTrayImages: async (items) =>
        (items ?? []).map((i) => `data:test/${i.binId}`),
    setTrayIds: () => {},
}));
vi.mock("./lib/sounds.js", () => ({ playCue: vi.fn() }));
vi.mock("./lib/video.js", () => ({
    POSTER_PLACEHOLDER: "data:placeholder",
    capturePoster: vi.fn(async () => "data:image/jpeg;base64,POSTER"),
}));
// The bin has its own storage; it is irrelevant to generation flow.
vi.mock("./components/MediaBin.svelte", async () => ({
    default: (await import("./test-utils/Empty.svelte")).default,
}));

import App from "./App.svelte";
import * as api from "./lib/api.js";
import * as db from "./lib/db.js";
import { playCue } from "./lib/sounds.js";

const capabilities = {
    qwenimage21: {
        media: "image",
        cfg: false,
        seed: true,
        steps: true,
        negative_prompt: false,
        schedulers: [],
    },
    minimaxh3video: {
        media: "video",
        cfg: false,
        seed: true,
        steps: true,
        negative_prompt: false,
        schedulers: [],
    },
    pockettts: {
        media: "audio",
        cfg: false,
        seed: true,
        steps: false,
        negative_prompt: false,
        schedulers: [],
    },
    kandinskyimagesr: {
        media: "upscale",
        cfg: false,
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
        seed: false,
        steps: false,
        negative_prompt: false,
        schedulers: [],
        vector: {
            temperature: [0, 1],
            default_temperature: 0,
        },
    },
};

const clip = new Blob(["clip"], { type: "video/mp4" });
const speech = new Blob(["speech"], { type: "audio/mpeg" });

// A promise the test settles by hand, to hold a generation "in flight".
function deferred() {
    let resolve, reject;
    const promise = new Promise((res, rej) => ((resolve = res), (reject = rej)));
    return { promise, resolve, reject };
}

// End an in-flight generation the way a user abort does, so its progress
// timer stops instead of polling into the next test.
async function finish(inFlight) {
    inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
    await waitFor(() =>
        expect(screen.getByRole("button", { name: /generate video/i })).toBeTruthy(),
    );
}

beforeEach(() => {
    vi.stubGlobal("localStorage", memoryStorage());
    URL.createObjectURL = vi.fn(() => "blob:app-test");
    URL.revokeObjectURL = vi.fn();
    HTMLMediaElement.prototype.play = vi.fn(() => Promise.resolve());
    api.getBackends.mockResolvedValue({
        default: "qwenimage21",
        backends: ["minimaxh3video", "qwenimage21"],
        capabilities,
    });
    bin.entries = [];
    api.getVoices.mockResolvedValue({
        default: "alba",
        data: [
            { id: "alba", object: "voice" },
            { id: "marius", object: "voice" },
        ],
    });
    api.createVoice.mockResolvedValue({ id: "voice_clone1", name: "me.wav" });
    api.createSpeech.mockResolvedValue({ blob: speech, mime: "audio/mpeg" });
    api.cancelAudio.mockResolvedValue({});
    api.getAudioProgress.mockResolvedValue({
        n: 1,
        image_index: 0,
        step: 0,
        total_steps: 0,
    });
    api.createUpscale.mockResolvedValue({
        created: 1700000001,
        data: [{ b64_json: "UPSCALED" }],
    });
    api.createVectorization.mockResolvedValue({
        created: 1700000002,
        data: [
            {
                svg: "<svg xmlns='http://www.w3.org/2000/svg'/>",
                b64_json: "PREVIEW",
                width: 64,
                height: 48,
            },
        ],
    });
    api.createVideo.mockResolvedValue({
        created: 1700000000,
        data: [{ url: "/videos/files/vid_1.mp4", mime_type: "video/mp4", fps: 24 }],
    });
    api.fetchVideoBlob.mockResolvedValue(clip);
    api.cancelVideo.mockResolvedValue({});
    api.cancelImage.mockResolvedValue({});
    api.getVideoProgress.mockResolvedValue({
        n: 1,
        image_index: 0,
        step: 0,
        total_steps: 0,
    });
    api.getImageProgress.mockResolvedValue({
        n: 1,
        image_index: 0,
        step: 0,
        total_steps: 0,
    });
});
afterEach(() => {
    vi.unstubAllGlobals();
    vi.clearAllMocks();
});

async function openApp() {
    const utils = render(App);
    await waitFor(() =>
        expect(utils.container.querySelector(".model-pick select")).not.toBeNull(),
    );
    const select = utils.container.querySelector(".model-pick select");
    return { ...utils, select };
}

async function submitVideo(utils, prompt = "a cat surfing") {
    await fireEvent.change(utils.select, { target: { value: "minimaxh3video" } });
    await fireEvent.input(screen.getByPlaceholderText(/describe the scene/i), {
        target: { value: prompt },
    });
    await fireEvent.click(screen.getByRole("button", { name: /generate video/i }));
}

describe("App · loading", () => {
    it("asks for image and video backends and offers both", async () => {
        const { container } = await openApp();

        expect(api.getBackends).toHaveBeenCalledTimes(1);
        const groups = [...container.querySelectorAll(".model-pick optgroup")];
        expect(groups.map((g) => g.label)).toEqual(["image", "video"]);
    });
});

describe("App · video generation", () => {
    it("submits through the video API, then stores the clip and its poster", async () => {
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
        expect(api.createImage).not.toHaveBeenCalled();
        const [body] = api.createVideo.mock.calls[0];
        expect(body).toMatchObject({
            prompt: "a cat surfing",
            model: "minimaxh3video",
            size: "864x480",
            seconds: 3,
            images: [],
        });
        expect(typeof body.request_id).toBe("string");
        expect(typeof body.seed).toBe("number");
        expect(api.fetchVideoBlob).toHaveBeenCalledWith(
            "/videos/files/vid_1.mp4",
            expect.anything(),
        );

        const [record] = db.addGeneration.mock.calls[0];
        expect(record).toMatchObject({
            kind: "video",
            prompt: "a cat surfing",
            model: "minimaxh3video",
            size: "864x480",
            seconds: 3,
            seed: body.seed,
            keyframeCount: 0,
            created: 1700000000,
            images: [],
            poster: "data:image/jpeg;base64,POSTER",
        });
        expect(record.video.blob).toBe(clip);
        expect(record.video.fps).toBe(24);
    });

    it("shows the finished clip in a player and plays the success cue", async () => {
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() =>
            expect(utils.container.querySelector(".result-panel video")).not.toBeNull(),
        );
        expect(playCue).toHaveBeenCalledWith("success");
    });

    it("counts keyframes in the stored record", async () => {
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "x",
                images: [{ binId: "a" }, { binId: "b" }],
                settings: { model: "minimaxh3video" },
            }),
        );
        await openApp();

        await fireEvent.click(screen.getByRole("button", { name: /animate/i }));

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalled());
        expect(api.createVideo.mock.calls[0][0].images).toEqual([
            "data:test/a",
            "data:test/b",
        ]);
        expect(db.addGeneration.mock.calls[0][0].keyframeCount).toBe(2);
    });

    it("polls the video progress route while it runs, never the image one", async () => {
        const inFlight = deferred();
        api.createVideo.mockReturnValue(inFlight.promise);
        api.getVideoProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 2,
            total_steps: 8,
            phase: "denoising",
        });
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() => expect(api.getVideoProgress).toHaveBeenCalled(), {
            timeout: 3000,
        });
        const id = api.createVideo.mock.calls[0][0].request_id;
        expect(api.getVideoProgress).toHaveBeenCalledWith(id);
        expect(api.getImageProgress).not.toHaveBeenCalled();
        await finish(inFlight);
    });

    it("shows a determinate bar while denoising", async () => {
        const inFlight = deferred();
        api.createVideo.mockReturnValue(inFlight.promise);
        api.getVideoProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 2,
            total_steps: 8,
            phase: "denoising",
        });
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() => expect(screen.getByText(/25%/)).toBeTruthy(), {
            timeout: 3000,
        });
        const bar = utils.container.querySelector('[role="progressbar"]');
        expect(bar.getAttribute("aria-valuenow")).toBe("25");
        expect(screen.getByText(/denoising/)).toBeTruthy();
        await finish(inFlight);
    });

    it("shows an indeterminate bar with the phase and elapsed time otherwise", async () => {
        const inFlight = deferred();
        api.createVideo.mockReturnValue(inFlight.promise);
        api.getVideoProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 4,
            total_steps: 4,
            phase: "decoding",
        });
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() => expect(screen.getByText(/decoding/)).toBeTruthy(), {
            timeout: 3000,
        });
        const bar = utils.container.querySelector('[role="progressbar"]');
        expect(bar.hasAttribute("aria-valuenow")).toBe(false);
        expect(bar.classList.contains("indeterminate")).toBe(true);
        // Not a misleading "99%": the label carries phase and elapsed m:ss.
        const label = utils.container.querySelector(".progress-label").textContent;
        expect(label).not.toContain("%");
        expect(label).toMatch(/decoding · \d+:\d{2}/);
        await finish(inFlight);
    });

    it("cancels through the video route on escape and aborts the request", async () => {
        const inFlight = deferred();
        api.createVideo.mockImplementation((_params, signal) => {
            signal.addEventListener("abort", () =>
                inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
            );
            return inFlight.promise;
        });
        const utils = await openApp();
        await submitVideo(utils);
        await waitFor(() => expect(api.createVideo).toHaveBeenCalled());

        await fireEvent.keyDown(window, { key: "Escape" });

        await waitFor(() => expect(api.cancelVideo).toHaveBeenCalled());
        expect(api.cancelVideo).toHaveBeenCalledWith(
            api.createVideo.mock.calls[0][0].request_id,
        );
        expect(api.cancelImage).not.toHaveBeenCalled();
        // An abort is not an error: no message, no error cue, nothing stored.
        await waitFor(() =>
            expect(screen.getByRole("button", { name: /generate video/i })).toBeTruthy(),
        );
        expect(playCue).not.toHaveBeenCalledWith("error");
        expect(db.addGeneration).not.toHaveBeenCalled();
    });

    it("reports a generation error and stores nothing", async () => {
        api.createVideo.mockRejectedValue(new Error("boom: out of memory"));
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() =>
            expect(screen.getByRole("alert").textContent).toContain("boom: out of memory"),
        );
        expect(playCue).toHaveBeenCalledWith("error");
        expect(db.addGeneration).not.toHaveBeenCalled();
    });

    it("reports a failure to fetch the finished file and stores nothing", async () => {
        api.fetchVideoBlob.mockRejectedValue(new Error("Video not found"));
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() =>
            expect(screen.getByRole("alert").textContent).toContain("Video not found"),
        );
        expect(db.addGeneration).not.toHaveBeenCalled();
    });

    it("still saves the clip when a poster cannot be captured", async () => {
        const { capturePoster } = await import("./lib/video.js");
        capturePoster.mockResolvedValueOnce(null);
        const utils = await openApp();

        await submitVideo(utils);

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalled());
        expect(db.addGeneration.mock.calls[0][0].poster).toBeNull();
    });
});

describe("App · image generation (unchanged)", () => {
    it("still uses the image API and image progress route", async () => {
        const inFlight = deferred();
        api.createImage.mockReturnValue(inFlight.promise);
        const utils = await openApp();

        await fireEvent.input(screen.getByPlaceholderText(/prompt here/i), {
            target: { value: "a fox" },
        });
        await fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));

        await waitFor(() => expect(api.getImageProgress).toHaveBeenCalled(), {
            timeout: 3000,
        });
        expect(api.getVideoProgress).not.toHaveBeenCalled();
        expect(api.createVideo).not.toHaveBeenCalled();
        inFlight.resolve({ created: 1, data: [{ b64_json: "AAAA" }] });
        await waitFor(() => expect(db.addGeneration).toHaveBeenCalled());
        expect(db.addGeneration.mock.calls[0][0].kind).toBeUndefined();
        expect(db.addGeneration.mock.calls[0][0].images).toEqual([{ b64_json: "AAAA" }]);
        expect(utils.container.querySelector("video")).toBeNull();
    });

    it("cancels an image generation through the image route", async () => {
        api.createImage.mockImplementation(
            (_params, signal) =>
                new Promise((_, reject) =>
                    signal.addEventListener("abort", () =>
                        reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
                    ),
                ),
        );
        await openApp();
        await fireEvent.input(screen.getByPlaceholderText(/prompt here/i), {
            target: { value: "a fox" },
        });
        await fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));
        await waitFor(() => expect(api.createImage).toHaveBeenCalled());

        await fireEvent.keyDown(window, { key: "Escape" });

        await waitFor(() => expect(api.cancelImage).toHaveBeenCalled());
        expect(api.cancelVideo).not.toHaveBeenCalled();
    });
});

describe("App · speech generation", () => {
    beforeEach(() => {
        api.getBackends.mockResolvedValue({
            default: "qwenimage21",
            backends: ["minimaxh3video", "pockettts", "qwenimage21"],
            capabilities,
        });
    });

    const speakButton = () => screen.getByRole("button", { name: /^speak$/i });

    async function submitSpeech(utils, text = "Hello there.", voice) {
        await fireEvent.change(utils.select, { target: { value: "pockettts" } });
        await waitFor(() => expect(api.getVoices).toHaveBeenCalled());
        await fireEvent.input(screen.getByPlaceholderText(/text to speak/i), {
            target: { value: text },
        });
        if (voice) {
            await waitFor(() =>
                expect(
                    screen.getByRole("combobox", { name: /^voice$/i }).querySelector(
                        `option[value="${voice}"]`,
                    ),
                ).not.toBeNull(),
            );
            await fireEvent.change(screen.getByRole("combobox", { name: /^voice$/i }), {
                target: { value: voice },
            });
        }
        await fireEvent.click(speakButton());
    }

    async function endSpeech(inFlight) {
        inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
        await waitFor(() => expect(speakButton()).toBeTruthy());
    }

    it("speaks through the speech API and stores the clip in history", async () => {
        const utils = await openApp();

        await submitSpeech(utils, "Hello there.", "marius");

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
        expect(api.createImage).not.toHaveBeenCalled();
        expect(api.createVideo).not.toHaveBeenCalled();
        expect(api.createVoice).not.toHaveBeenCalled();
        const [params] = api.createSpeech.mock.calls[0];
        expect(params).toMatchObject({
            prompt: "Hello there.",
            model: "pockettts",
            voice: "marius",
            speed: 1,
            format: "mp3",
        });
        expect(typeof params.request_id).toBe("string");
        expect(typeof params.seed).toBe("number");

        const [record] = db.addGeneration.mock.calls[0];
        expect(record).toMatchObject({
            kind: "audio",
            prompt: "Hello there.",
            model: "pockettts",
            voice: "marius",
            cloned: false,
            speed: 1,
            format: "mp3",
            seed: params.seed,
            images: [],
        });
        expect(typeof record.created).toBe("number");
        expect(record.audio).toEqual({ blob: speech, mime: "audio/mpeg" });
        expect(playCue).toHaveBeenCalledWith("success");
    });

    it("shows the finished clip in a player", async () => {
        const utils = await openApp();

        await submitSpeech(utils);

        await waitFor(() => expect(utils.container.querySelector("audio")).not.toBeNull());
        expect(utils.container.querySelector("audio").getAttribute("src")).toBe(
            "blob:app-test",
        );
    });

    it("registers a bin clip as a voice first, then speaks with the id it got back", async () => {
        bin.entries = [
            {
                id: "c1",
                name: "me.wav",
                mime: "audio/wav",
                dataUrl: "data:audio/wav;base64,SAMPLE",
            },
        ];
        const order = [];
        api.createVoice.mockImplementation(async () => {
            order.push("voice");
            return { id: "voice_clone1", name: "me.wav" };
        });
        api.createSpeech.mockImplementation(async () => {
            order.push("speech");
            return { blob: speech, mime: "audio/mpeg" };
        });
        const utils = await openApp();

        await submitSpeech(utils, "Clone me.", "bin:c1");

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalled());
        expect(order).toEqual(["voice", "speech"]);
        expect(api.createVoice.mock.calls[0][0]).toEqual({
            audio: "data:audio/wav;base64,SAMPLE",
            name: "me.wav",
            model: "pockettts",
        });
        expect(api.createSpeech.mock.calls[0][0].voice).toBe("voice_clone1");
        const [record] = db.addGeneration.mock.calls[0];
        // The history keeps the clip's name, not the server's throwaway id.
        expect(record).toMatchObject({ voice: "me.wav", cloned: true });
    });

    it("registers the sample again on every generation", async () => {
        bin.entries = [
            { id: "c1", name: "me.wav", mime: "audio/wav", dataUrl: "data:audio/wav;base64,S" },
        ];
        const utils = await openApp();

        await submitSpeech(utils, "One.", "bin:c1");
        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
        await waitFor(() => expect(speakButton().disabled).toBe(false));
        await fireEvent.click(speakButton());
        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(2));

        // The server forgets voices on unload or restart, so nothing is cached here.
        expect(api.createVoice).toHaveBeenCalledTimes(2);
    });

    it("stops before speaking when the voice cannot be registered", async () => {
        bin.entries = [
            { id: "c1", name: "me.wav", mime: "audio/wav", dataUrl: "data:audio/wav;base64,S" },
        ];
        api.createVoice.mockRejectedValue(
            new Error("could not read the audio sample (unsupported or corrupt audio)"),
        );
        const utils = await openApp();

        await submitSpeech(utils, "Clone me.", "bin:c1");

        await waitFor(() =>
            expect(screen.getByRole("alert").textContent).toContain("could not read"),
        );
        expect(api.createSpeech).not.toHaveBeenCalled();
        expect(db.addGeneration).not.toHaveBeenCalled();
        expect(playCue).toHaveBeenCalledWith("error");
    });

    it("polls the audio progress route, never the image or video one", async () => {
        const inFlight = deferred();
        api.createSpeech.mockReturnValue(inFlight.promise);
        api.getAudioProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 3,
            total_steps: 0,
        });
        const utils = await openApp();

        await submitSpeech(utils);

        await waitFor(() => expect(api.getAudioProgress).toHaveBeenCalled(), {
            timeout: 3000,
        });
        expect(api.getAudioProgress).toHaveBeenCalledWith(
            api.createSpeech.mock.calls[0][0].request_id,
        );
        expect(api.getImageProgress).not.toHaveBeenCalled();
        expect(api.getVideoProgress).not.toHaveBeenCalled();
        await endSpeech(inFlight);
    });

    it("shows an indeterminate bar counting chunks, since the length is unknown", async () => {
        const inFlight = deferred();
        api.createSpeech.mockReturnValue(inFlight.promise);
        api.getAudioProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 3,
            total_steps: 0,
        });
        const utils = await openApp();

        await submitSpeech(utils);

        await waitFor(() =>
            expect(utils.container.querySelector(".progress-label").textContent).toMatch(
                /speaking · 3 chunks · 0:0\d/,
            ),
        );
        const bar = screen.getByRole("progressbar", { name: /speech generation progress/i });
        expect(bar.classList.contains("indeterminate")).toBe(true);
        expect(bar.hasAttribute("aria-valuenow")).toBe(false);
        expect(screen.getByText("speaking…")).toBeTruthy();
        await endSpeech(inFlight);
    });

    it("cancels through the audio route on escape and aborts the request", async () => {
        const inFlight = deferred();
        api.createSpeech.mockImplementation((_params, signal) => {
            signal.addEventListener("abort", () =>
                inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
            );
            return inFlight.promise;
        });
        const utils = await openApp();
        await submitSpeech(utils);
        await waitFor(() => expect(api.createSpeech).toHaveBeenCalled());

        await fireEvent.keyDown(window, { key: "Escape" });

        await waitFor(() => expect(api.cancelAudio).toHaveBeenCalledWith(
            api.createSpeech.mock.calls[0][0].request_id,
        ));
        expect(api.cancelImage).not.toHaveBeenCalled();
        expect(api.cancelVideo).not.toHaveBeenCalled();
        await waitFor(() => expect(speakButton()).toBeTruthy());
        expect(playCue).not.toHaveBeenCalledWith("error");
        expect(db.addGeneration).not.toHaveBeenCalled();
    });

    it("still aborts when the server does not know the request yet (voice encoding)", async () => {
        bin.entries = [
            { id: "c1", name: "me.wav", mime: "audio/wav", dataUrl: "data:audio/wav;base64,S" },
        ];
        // Registration has no request_id server-side, so cancelling it 404s.
        api.cancelAudio.mockRejectedValue(new Error("Request not found"));
        const inFlight = deferred();
        api.createVoice.mockImplementation((_params, signal) => {
            signal.addEventListener("abort", () =>
                inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
            );
            return inFlight.promise;
        });
        const utils = await openApp();
        await submitSpeech(utils, "Clone me.", "bin:c1");
        await waitFor(() => expect(api.createVoice).toHaveBeenCalled());

        await fireEvent.keyDown(window, { key: "Escape" });

        await waitFor(() => expect(speakButton()).toBeTruthy());
        expect(api.createSpeech).not.toHaveBeenCalled();
        expect(screen.queryByRole("alert")).toBeNull();
    });

    it("reports a generation error and stores nothing", async () => {
        api.createSpeech.mockRejectedValue(new Error("Unknown voice 'zzz'"));
        const utils = await openApp();

        await submitSpeech(utils);

        await waitFor(() =>
            expect(screen.getByRole("alert").textContent).toContain("Unknown voice 'zzz'"),
        );
        expect(playCue).toHaveBeenCalledWith("error");
        expect(db.addGeneration).not.toHaveBeenCalled();
    });
});


describe("App · upscaling", () => {
    beforeEach(() => {
        api.getBackends.mockResolvedValue({
            default: "qwenimage21",
            backends: ["kandinskyimagesr", "qwenimage21"],
            capabilities,
        });
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "",
                images: [{ binId: "src1" }],
                settings: {
                    model: "kandinskyimagesr",
                    upscaleFactor: 4,
                    upscaleCreativity: 6,
                },
            }),
        );
    });

    const upscaleButton = () => screen.getByRole("button", { name: /^upscale$/i });

    it("submits through the upscale API and stores the result with its source", async () => {
        await openApp();

        await fireEvent.click(upscaleButton());

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
        expect(api.createImage).not.toHaveBeenCalled();
        const [body] = api.createUpscale.mock.calls[0];
        expect(body).toMatchObject({
            model: "kandinskyimagesr",
            image: "data:test/src1",
            upscaleFactor: 4,
            creativity: 6,
        });
        expect(typeof body.request_id).toBe("string");

        const [record] = db.addGeneration.mock.calls[0];
        expect(record).toEqual({
            kind: "upscale",
            prompt: "",
            model: "kandinskyimagesr",
            upscaleFactor: 4,
            creativity: 6,
            sourceImage: "data:test/src1",
            created: 1700000001,
            images: [{ b64_json: "UPSCALED" }],
        });
        expect(playCue).toHaveBeenCalledWith("success");
    });

    it("shows the upscaled image, with the hold-to-compare hint", async () => {
        const utils = await openApp();

        await fireEvent.click(upscaleButton());

        await waitFor(() =>
            expect(
                utils.container.querySelector(".result-panel .shot img")?.getAttribute("src"),
            ).toBe("data:image/png;base64,UPSCALED"),
        );
        expect(screen.getByText(/hold z to compare original/i)).toBeTruthy();
        expect(screen.getByText(/×4 · creativity 6/)).toBeTruthy();
    });

    it("polls the shared image progress route and reports tiles", async () => {
        const inFlight = deferred();
        api.createUpscale.mockReturnValue(inFlight.promise);
        api.getImageProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 3,
            total_steps: 6,
        });
        const utils = await openApp();

        await fireEvent.click(upscaleButton());

        await waitFor(() => expect(api.getImageProgress).toHaveBeenCalled(), {
            timeout: 3000,
        });
        expect(api.getImageProgress.mock.calls[0][0]).toBe(
            api.createUpscale.mock.calls[0][0].request_id,
        );
        expect(api.getVideoProgress).not.toHaveBeenCalled();
        await waitFor(() => expect(screen.getByText(/3\/6 tiles/)).toBeTruthy(), {
            timeout: 3000,
        });
        expect(
            utils.container.querySelector(".result-panel .generating").textContent,
        ).toMatch(/upscaling…/);
        expect(screen.getByRole("progressbar").getAttribute("aria-label")).toBe(
            "upscale progress",
        );
        inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
        await waitFor(() => expect(upscaleButton()).toBeTruthy());
    });

    it("cancels through the image cancel route", async () => {
        api.createUpscale.mockImplementation(
            (_params, signal) =>
                new Promise((_, reject) =>
                    signal.addEventListener("abort", () =>
                        reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
                    ),
                ),
        );
        await openApp();
        await fireEvent.click(upscaleButton());
        await waitFor(() => expect(api.createUpscale).toHaveBeenCalled());

        await fireEvent.keyDown(window, { key: "Escape" });

        await waitFor(() => expect(api.cancelImage).toHaveBeenCalled());
        expect(api.cancelVideo).not.toHaveBeenCalled();
        await waitFor(() => expect(upscaleButton()).toBeTruthy());
        expect(db.addGeneration).not.toHaveBeenCalled();
    });

    it("shows the server's reason when it refuses", async () => {
        api.createUpscale.mockRejectedValue(
            new Error("x4 of a 3000x100 image is 12000px on its longest edge"),
        );
        await openApp();

        await fireEvent.click(upscaleButton());

        expect((await screen.findByRole("alert")).textContent).toMatch(/12000px/);
        expect(playCue).toHaveBeenCalledWith("error");
        expect(db.addGeneration).not.toHaveBeenCalled();
    });
});

describe("App · vectorizing", () => {
    beforeEach(() => {
        api.getBackends.mockResolvedValue({
            default: "qwenimage21",
            backends: ["unlimitedsvg", "qwenimage21"],
            capabilities,
        });
        localStorage.setItem(
            "ircawp-media-draft",
            JSON.stringify({
                prompt: "",
                images: [{ binId: "src1" }],
                settings: { model: "unlimitedsvg" },
            }),
        );
    });

    const vectorizeButton = () =>
        screen.getByRole("button", { name: /^vectorize$/i });

    it("submits through the vectorization API and stores the SVG with its source", async () => {
        await openApp();

        await fireEvent.click(vectorizeButton());

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
        expect(api.createVectorization).toHaveBeenCalledTimes(1);
        expect(api.createImage).not.toHaveBeenCalled();
        expect(api.createUpscale).not.toHaveBeenCalled();
        expect(api.createVideo).not.toHaveBeenCalled();
        expect(api.createSpeech).not.toHaveBeenCalled();
        const [body, signal] = api.createVectorization.mock.calls[0];
        expect(body).toMatchObject({
            kind: "vector",
            model: "unlimitedsvg",
            image: "data:test/src1",
        });
        expect(typeof body.request_id).toBe("string");
        expect(body.request_id).not.toBe("");
        expect(signal).toBeInstanceOf(AbortSignal);

        const [record] = db.addGeneration.mock.calls[0];
        expect(record).toEqual({
            kind: "vector",
            prompt: "",
            model: "unlimitedsvg",
            temperature: undefined,
            sourceImage: "data:test/src1",
            created: 1700000002,
            images: [
                {
                    svg: "<svg xmlns='http://www.w3.org/2000/svg'/>",
                    b64_json: "PREVIEW",
                    width: 64,
                    height: 48,
                },
            ],
        });
        expect(playCue).toHaveBeenCalledWith("success");
        // History is refreshed after the record is stored.
        expect(db.getGenerations.mock.calls.length).toBeGreaterThanOrEqual(2);
    });

    it("forwards a temperature the user picked and records it", async () => {
        await openApp();
        await fireEvent.input(screen.getByLabelText("Temperature"), {
            target: { value: "0.3" },
        });

        await fireEvent.click(vectorizeButton());

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
        expect(api.createVectorization.mock.calls[0][0].temperature).toBe(0.3);
        expect(db.addGeneration.mock.calls[0][0].temperature).toBe(0.3);
    });

    it("clears the empty-tray placeholder once the result is in", async () => {
        await openApp();
        expect(screen.getByText(/nothing on the tray yet/i)).toBeTruthy();

        await fireEvent.click(vectorizeButton());

        await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
        await waitFor(() =>
            expect(screen.queryByText(/nothing on the tray yet/i)).toBeNull(),
        );
    });

    it("polls the shared image progress route and reports tokens on an indeterminate bar", async () => {
        const inFlight = deferred();
        api.createVectorization.mockReturnValue(inFlight.promise);
        // total_steps is only an upper bound for decoding, so 42/4096 must
        // never turn into a percentage.
        api.getImageProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 42,
            total_steps: 4096,
        });
        const utils = await openApp();

        await fireEvent.click(vectorizeButton());

        await waitFor(() => expect(api.getImageProgress).toHaveBeenCalled(), {
            timeout: 3000,
        });
        expect(api.getImageProgress.mock.calls[0][0]).toBe(
            api.createVectorization.mock.calls[0][0].request_id,
        );
        expect(api.getVideoProgress).not.toHaveBeenCalled();
        expect(api.getAudioProgress).not.toHaveBeenCalled();
        await waitFor(() => expect(screen.getByText(/42 tokens/)).toBeTruthy(), {
            timeout: 3000,
        });
        const panel = utils.container.querySelector(".result-panel .generating");
        expect(panel.textContent).toMatch(/vectorizing…/);
        expect(panel.textContent).not.toMatch(/%/);
        expect(panel.textContent).not.toMatch(/\/4096/);

        const bar = screen.getByRole("progressbar");
        expect(bar.getAttribute("aria-label")).toBe("vectorize progress");
        expect(bar.classList.contains("indeterminate")).toBe(true);
        expect(bar.hasAttribute("aria-valuenow")).toBe(false);
        expect(bar.querySelector(".progress-fill").getAttribute("style") ?? "").not.toMatch(
            /width/,
        );

        inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
        await waitFor(() => expect(vectorizeButton()).toBeTruthy());
    });

    it("shows no token count until the server reports one", async () => {
        const inFlight = deferred();
        api.createVectorization.mockReturnValue(inFlight.promise);
        api.getImageProgress.mockResolvedValue({
            n: 1,
            image_index: 0,
            step: 0,
            total_steps: 4096,
        });
        await openApp();

        await fireEvent.click(vectorizeButton());

        await waitFor(() => expect(api.getImageProgress).toHaveBeenCalled(), {
            timeout: 3000,
        });
        const label = screen
            .getByRole("progressbar")
            .parentElement.querySelector(".progress-label");
        expect(label.textContent).not.toMatch(/tokens/);
        expect(label.textContent).not.toMatch(/%/);
        expect(screen.getByRole("progressbar").getAttribute("aria-label")).toBe(
            "vectorize progress",
        );

        inFlight.reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
        await waitFor(() => expect(vectorizeButton()).toBeTruthy());
    });

    it("cancels through the image cancel route", async () => {
        api.createVectorization.mockImplementation(
            (_params, signal) =>
                new Promise((_, reject) =>
                    signal.addEventListener("abort", () =>
                        reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
                    ),
                ),
        );
        await openApp();
        await fireEvent.click(vectorizeButton());
        await waitFor(() => expect(api.createVectorization).toHaveBeenCalled());

        await fireEvent.keyDown(window, { key: "Escape" });

        await waitFor(() => expect(api.cancelImage).toHaveBeenCalled());
        expect(api.cancelImage.mock.calls[0][0]).toBe(
            api.createVectorization.mock.calls[0][0].request_id,
        );
        expect(api.cancelVideo).not.toHaveBeenCalled();
        expect(api.cancelAudio).not.toHaveBeenCalled();
        await waitFor(() => expect(vectorizeButton()).toBeTruthy());
        expect(db.addGeneration).not.toHaveBeenCalled();
        expect(screen.queryByRole("alert")).toBeNull();
    });

    it("shows the server's reason when it refuses", async () => {
        api.createVectorization.mockRejectedValue(
            new Error("image is 9000x9000, larger than the 4096px limit"),
        );
        await openApp();

        await fireEvent.click(vectorizeButton());

        expect((await screen.findByRole("alert")).textContent).toMatch(/9000x9000/);
        expect(playCue).toHaveBeenCalledWith("error");
        expect(db.addGeneration).not.toHaveBeenCalled();
        await waitFor(() => expect(vectorizeButton()).toBeTruthy());
    });
});

describe("App · live SVG preview", () => {
    const NS = 'xmlns="http://www.w3.org/2000/svg"';
    const drawing = (key) =>
        `<svg width="1000" height="600" viewBox="0 205 1024 614.5" ${NS}>` +
        `<rect data-k="${key}" x="0" y="205" width="10" height="10"/></svg>`;
    const svgA = drawing("a");
    const svgB = drawing("b");

    const progress = (extra = {}) => ({
        n: 1,
        image_index: 0,
        step: 42,
        total_steps: 30000,
        ...extra,
    });
    const livePreview = () => screen.queryByRole("img", { name: "Live preview" });
    const drawn = (container) =>
        [
            ...container.querySelectorAll(
                '.result-panel .generating [aria-label="Live preview"] [data-k]',
            ),
        ].map((el) => el.getAttribute("data-k"));
    const abort = () => Object.assign(new Error("aborted"), { name: "AbortError" });

    describe("vector job", () => {
        beforeEach(() => {
            api.getBackends.mockResolvedValue({
                default: "qwenimage21",
                backends: ["unlimitedsvg", "qwenimage21"],
                capabilities,
            });
            localStorage.setItem(
                "ircawp-media-draft",
                JSON.stringify({
                    prompt: "",
                    images: [{ binId: "src1" }],
                    settings: { model: "unlimitedsvg" },
                }),
            );
        });

        const vectorizeButton = () =>
            screen.getByRole("button", { name: /^vectorize$/i });

        it("shows the partial drawing inline in the generating panel next to the token count and indeterminate bar", async () => {
            const inFlight = deferred();
            api.createVectorization.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue(progress({ partial_svg: svgA }));
            const utils = await openApp();

            await fireEvent.click(vectorizeButton());

            await waitFor(() => expect(livePreview()).not.toBeNull(), { timeout: 3000 });
            const panel = utils.container.querySelector(".result-panel .generating");
            expect(panel.contains(livePreview())).toBe(true);
            expect(livePreview().querySelector("svg")).not.toBeNull();
            expect(drawn(utils.container)).toEqual(["a"]);
            // The rest of the panel is unchanged.
            expect(screen.getByText(/42 tokens/)).toBeTruthy();
            expect(panel.textContent).toMatch(/vectorizing…/);
            const bar = screen.getByRole("progressbar");
            expect(bar.classList.contains("indeterminate")).toBe(true);
            expect(bar.hasAttribute("aria-valuenow")).toBe(false);

            inFlight.reject(abort());
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());
        });

        it("replaces the drawing when a later poll carries a different partial_svg", async () => {
            const inFlight = deferred();
            api.createVectorization.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue(progress({ partial_svg: svgA }));
            const utils = await openApp();
            await fireEvent.click(vectorizeButton());
            await waitFor(() => expect(drawn(utils.container)).toEqual(["a"]), {
                timeout: 3000,
            });

            api.getImageProgress.mockResolvedValue(
                progress({ step: 77, partial_svg: svgB }),
            );

            await waitFor(() => expect(drawn(utils.container)).toEqual(["b"]), {
                timeout: 3000,
            });
            expect(screen.getByText(/77 tokens/)).toBeTruthy();
            expect(screen.getAllByRole("img", { name: "Live preview" })).toHaveLength(1);

            inFlight.reject(abort());
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());
        });

        it("shows no preview until the server sends a partial_svg", async () => {
            const inFlight = deferred();
            api.createVectorization.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue(progress());
            const utils = await openApp();

            await fireEvent.click(vectorizeButton());

            await waitFor(() => expect(screen.getByText(/42 tokens/)).toBeTruthy(), {
                timeout: 3000,
            });
            expect(livePreview()).toBeNull();
            expect(
                utils.container.querySelector(".result-panel .generating svg"),
            ).toBeNull();

            inFlight.reject(abort());
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());
        });

        it("keeps the last drawing when a poll omits partial_svg", async () => {
            const inFlight = deferred();
            api.createVectorization.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue(progress({ partial_svg: svgA }));
            const utils = await openApp();
            await fireEvent.click(vectorizeButton());
            await waitFor(() => expect(drawn(utils.container)).toEqual(["a"]), {
                timeout: 3000,
            });

            // No partial_svg at all: the field is simply absent.
            api.getImageProgress.mockResolvedValue(progress({ step: 99 }));
            await waitFor(() => expect(screen.getByText(/99 tokens/)).toBeTruthy(), {
                timeout: 3000,
            });
            expect(drawn(utils.container)).toEqual(["a"]);

            // Still there after another poll has gone by.
            const calls = api.getImageProgress.mock.calls.length;
            await waitFor(
                () =>
                    expect(api.getImageProgress.mock.calls.length).toBeGreaterThan(calls),
                { timeout: 3000 },
            );
            expect(drawn(utils.container)).toEqual(["a"]);

            // Only a new string replaces it.
            api.getImageProgress.mockResolvedValue(
                progress({ step: 120, partial_svg: svgB }),
            );
            await waitFor(() => expect(drawn(utils.container)).toEqual(["b"]), {
                timeout: 3000,
            });

            inFlight.reject(abort());
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());
        });

        it("drops the preview and shows the result once the job finishes", async () => {
            const inFlight = deferred();
            api.createVectorization.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue(progress({ partial_svg: svgA }));
            const utils = await openApp();
            await fireEvent.click(vectorizeButton());
            await waitFor(() => expect(livePreview()).not.toBeNull(), { timeout: 3000 });

            inFlight.resolve({
                created: 1700000002,
                data: [
                    {
                        svg: "<svg xmlns='http://www.w3.org/2000/svg'/>",
                        b64_json: "PREVIEW",
                        width: 64,
                        height: 48,
                    },
                ],
            });

            await waitFor(() => expect(db.addGeneration).toHaveBeenCalledTimes(1));
            await waitFor(() =>
                expect(utils.container.querySelector(".result-panel .generating")).toBeNull(),
            );
            expect(livePreview()).toBeNull();
            expect(utils.container.querySelector("[data-k]")).toBeNull();
            // The normal result view took its place.
            expect(utils.container.querySelector(".result-panel .shot")).not.toBeNull();
            expect(screen.queryByText(/nothing on the tray yet/i)).toBeNull();
        });

        it("leaves no preview behind when the job fails", async () => {
            const inFlight = deferred();
            api.createVectorization.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue(progress({ partial_svg: svgA }));
            const utils = await openApp();
            await fireEvent.click(vectorizeButton());
            await waitFor(() => expect(livePreview()).not.toBeNull(), { timeout: 3000 });

            inFlight.reject(new Error("model ran out of memory"));

            expect((await screen.findByRole("alert")).textContent).toMatch(/out of memory/);
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());
            expect(livePreview()).toBeNull();
            expect(utils.container.querySelector("[data-k]")).toBeNull();
            expect(db.addGeneration).not.toHaveBeenCalled();
        });

        it("leaves no preview behind when the job is cancelled", async () => {
            api.createVectorization.mockImplementation(
                (_params, signal) =>
                    new Promise((_, reject) =>
                        signal.addEventListener("abort", () => reject(abort())),
                    ),
            );
            api.getImageProgress.mockResolvedValue(progress({ partial_svg: svgA }));
            const utils = await openApp();
            await fireEvent.click(vectorizeButton());
            await waitFor(() => expect(livePreview()).not.toBeNull(), { timeout: 3000 });

            await fireEvent.keyDown(window, { key: "Escape" });

            await waitFor(() => expect(api.cancelImage).toHaveBeenCalled());
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());
            expect(livePreview()).toBeNull();
            expect(utils.container.querySelector("[data-k]")).toBeNull();
            expect(db.addGeneration).not.toHaveBeenCalled();
            expect(screen.queryByRole("alert")).toBeNull();
        });

        it("starts a new vector job without the previous job's drawing", async () => {
            const first = deferred();
            api.createVectorization.mockReturnValueOnce(first.promise);
            api.getImageProgress.mockResolvedValue(progress({ partial_svg: svgA }));
            const utils = await openApp();
            await fireEvent.click(vectorizeButton());
            await waitFor(() => expect(drawn(utils.container)).toEqual(["a"]), {
                timeout: 3000,
            });
            first.reject(new Error("first job failed"));
            await screen.findByRole("alert");
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());

            // Second job: the server has not drawn anything yet.
            const second = deferred();
            api.createVectorization.mockReturnValueOnce(second.promise);
            api.getImageProgress.mockResolvedValue(progress({ step: 5 }));
            await fireEvent.click(vectorizeButton());

            // Not even for a moment, before the first poll of the new job.
            expect(utils.container.querySelector(".result-panel .generating")).not.toBeNull();
            expect(livePreview()).toBeNull();
            await waitFor(() => expect(screen.getByText(/5 tokens/)).toBeTruthy(), {
                timeout: 3000,
            });
            expect(livePreview()).toBeNull();
            expect(utils.container.querySelector("[data-k]")).toBeNull();

            second.reject(abort());
            await waitFor(() => expect(vectorizeButton()).toBeTruthy());
        });
    });

    describe("other kinds", () => {
        it("ignores partial_svg while upscaling", async () => {
            api.getBackends.mockResolvedValue({
                default: "qwenimage21",
                backends: ["kandinskyimagesr", "qwenimage21"],
                capabilities,
            });
            localStorage.setItem(
                "ircawp-media-draft",
                JSON.stringify({
                    prompt: "",
                    images: [{ binId: "src1" }],
                    settings: { model: "kandinskyimagesr", upscaleFactor: 2 },
                }),
            );
            const inFlight = deferred();
            api.createUpscale.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue({
                n: 1,
                image_index: 0,
                step: 3,
                total_steps: 6,
                partial_svg: svgA,
            });
            const utils = await openApp();

            await fireEvent.click(screen.getByRole("button", { name: /^upscale$/i }));

            await waitFor(() => expect(screen.getByText(/3\/6 tiles/)).toBeTruthy(), {
                timeout: 3000,
            });
            expect(livePreview()).toBeNull();
            expect(
                utils.container.querySelector(".result-panel .generating svg"),
            ).toBeNull();
            expect(utils.container.querySelector("[data-k]")).toBeNull();

            inFlight.reject(abort());
            await waitFor(() =>
                expect(screen.getByRole("button", { name: /^upscale$/i })).toBeTruthy(),
            );
        });

        it("ignores partial_svg while generating an image", async () => {
            const inFlight = deferred();
            api.createImage.mockReturnValue(inFlight.promise);
            api.getImageProgress.mockResolvedValue({
                n: 1,
                image_index: 0,
                step: 10,
                total_steps: 20,
                partial_svg: svgA,
            });
            const utils = await openApp();
            await fireEvent.input(screen.getByPlaceholderText(/prompt here/i), {
                target: { value: "a fox" },
            });

            await fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));

            // 10/20 steps -> 50%: the poll has landed once the bar says so.
            await waitFor(
                () =>
                    expect(screen.getByRole("progressbar").getAttribute("aria-valuenow")).toBe(
                        "50",
                    ),
                { timeout: 3000 },
            );
            expect(livePreview()).toBeNull();
            expect(
                utils.container.querySelector(".result-panel .generating svg"),
            ).toBeNull();
            expect(utils.container.querySelector("[data-k]")).toBeNull();

            inFlight.reject(abort());
            await waitFor(() =>
                expect(screen.getByRole("button", { name: /^generate$/i })).toBeTruthy(),
            );
        });
    });
});

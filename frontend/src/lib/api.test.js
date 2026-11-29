import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
    cancelAudio,
    cancelVideo,
    createSpeech,
    createUpscale,
    createVideo,
    createVoice,
    getAudioProgress,
    getVoices,
    fetchVideoBlob,
    getBackends,
    getVideoProgress,
} from "./api.js";

function jsonResponse(body, status = 200) {
    return new Response(JSON.stringify(body), {
        status,
        headers: { "Content-Type": "application/json" },
    });
}

let fetchMock;
beforeEach(() => {
    fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => vi.unstubAllGlobals());

const lastCall = () => {
    const [url, options] = fetchMock.mock.calls.at(-1);
    return { url, options, body: options?.body && JSON.parse(options.body) };
};

describe("createUpscale", () => {
    it("posts to /images/upscales with the API's field names", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ created: 1, data: [{ b64_json: "AAAA" }] }),
        );

        const res = await createUpscale({
            request_id: "r1",
            model: "kandinskyimagesr",
            image: "data:image/png;base64,AAA",
            upscaleFactor: 4,
            creativity: 6,
        });

        const { url, options, body } = lastCall();
        expect(url).toBe("/images/upscales");
        expect(options.method).toBe("POST");
        expect(body).toEqual({
            request_id: "r1",
            model: "kandinskyimagesr",
            image: { image_url: "data:image/png;base64,AAA" },
            upscale_factor: 4,
            creativity: 6,
        });
        expect(res.data[0].b64_json).toBe("AAAA");
    });

    it("sends creativity 0 (falsy but meaningful) and omits unset fields", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ created: 1, data: [] }));

        await createUpscale({ image: "data:x", creativity: 0 });

        expect(lastCall().body).toEqual({
            image: { image_url: "data:x" },
            creativity: 0,
        });
    });

    it("surfaces the server's reason for a rejected request", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ detail: "x4 of a 3000x100 image is 12000px" }, 400),
        );

        await expect(createUpscale({ image: "data:x" })).rejects.toThrow(
            "x4 of a 3000x100 image is 12000px",
        );
    });
});

describe("createVideo", () => {
    it("posts to /videos/generations with the API's field names", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ created: 1, data: [{ url: "/videos/files/vid_1.mp4" }] }),
        );

        const res = await createVideo({
            request_id: "r1",
            prompt: "a cat",
            model: "minimaxh3video",
            size: "864x480",
            seconds: 3,
            steps: 6,
            seed: 11,
            images: ["data:image/png;base64,AAA", "data:image/png;base64,BBB"],
        });

        const { url, options, body } = lastCall();
        expect(url).toBe("/videos/generations");
        expect(options.method).toBe("POST");
        expect(body).toEqual({
            request_id: "r1",
            prompt: "a cat",
            model: "minimaxh3video",
            size: "864x480",
            seconds: 3,
            steps: 6,
            seed: 11,
            images: [
                { image_url: "data:image/png;base64,AAA" },
                { image_url: "data:image/png;base64,BBB" },
            ],
        });
        expect(res.data[0].url).toBe("/videos/files/vid_1.mp4");
    });

    it("sends output_size for a match-source request, and omits it otherwise", async () => {
        // A Response body can be read once, so build a fresh one per call.
        fetchMock.mockImplementation(async () =>
            jsonResponse({ created: 1, data: [] }),
        );

        await createVideo({
            prompt: "a cat",
            outputSize: 512,
            images: ["data:image/png;base64,AAA"],
        });
        expect(lastCall().body).toMatchObject({ output_size: 512 });
        expect(lastCall().body).not.toHaveProperty("size");

        await createVideo({ prompt: "a cat", size: "864x480", images: [] });
        expect(lastCall().body).not.toHaveProperty("output_size");
    });

    it("omits unset fields and sends no images key without keyframes", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ created: 1, data: [] }));

        await createVideo({
            prompt: "a cat",
            model: undefined,
            steps: undefined,
            seed: undefined,
            images: [],
        });

        expect(lastCall().body).toEqual({ prompt: "a cat" });
    });

    it("passes the abort signal through", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ created: 1, data: [] }));
        const controller = new AbortController();

        await createVideo({ prompt: "a cat" }, controller.signal);

        expect(lastCall().options.signal).toBe(controller.signal);
    });

    it("surfaces the server's error detail", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ detail: "boom: out of memory" }, 500),
        );

        await expect(createVideo({ prompt: "x" })).rejects.toThrow(
            "boom: out of memory",
        );
    });
});

describe("video progress and cancellation", () => {
    it("cancels through the video route, encoding the id", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ status: "cancelling" }, 202));

        await cancelVideo("a b/c");

        const { url, options } = lastCall();
        expect(url).toBe("/videos/cancellations/a%20b%2Fc");
        expect(options.method).toBe("POST");
    });

    it("reads progress from the video route", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ phase: "denoising", step: 2, total_steps: 8 }),
        );

        const progress = await getVideoProgress("r1");

        expect(lastCall().url).toBe("/videos/progress/r1");
        expect(progress.phase).toBe("denoising");
    });
});

describe("fetchVideoBlob", () => {
    it("returns the file as a Blob", async () => {
        fetchMock.mockResolvedValue(
            new Response(new Uint8Array([1, 2, 3]), {
                headers: { "Content-Type": "video/mp4" },
            }),
        );

        const blob = await fetchVideoBlob("/videos/files/vid_1.mp4");

        expect(lastCall().url).toBe("/videos/files/vid_1.mp4");
        expect(blob).toBeInstanceOf(Blob);
        expect(blob.size).toBe(3);
        expect(blob.type).toBe("video/mp4");
    });

    it("throws a readable error when the file is gone", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ detail: "Video not found" }, 404),
        );

        await expect(fetchVideoBlob("/videos/files/vid_1.mp4")).rejects.toThrow(
            "Video not found",
        );
    });

    it("falls back to the status code for a non-JSON error body", async () => {
        fetchMock.mockResolvedValue(new Response("nope", { status: 502 }));

        await expect(fetchVideoBlob("/videos/files/x.mp4")).rejects.toThrow(
            "HTTP 502",
        );
    });
});

describe("getBackends", () => {
    it("asks for image and video backends together by default", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ default: "a", backends: [], capabilities: {} }),
        );

        await getBackends();

        expect(lastCall().url).toBe("/backends?media=all");
    });
});

describe("createSpeech", () => {
    const audioResponse = (status = 200, type = "audio/mpeg") =>
        new Response(new Blob(["mp3-bytes"], { type }), {
            status,
            headers: { "Content-Type": type },
        });

    it("posts OpenAI's createSpeech fields and returns the audio as a blob", async () => {
        fetchMock.mockResolvedValue(audioResponse());

        const res = await createSpeech({
            request_id: "r1",
            prompt: "Hello there.",
            model: "pockettts",
            voice: "voice_abc",
            speed: 1.25,
            format: "wav",
            seed: 4,
        });

        const { url, body } = lastCall();
        expect(url).toBe("/audio/speech");
        expect(body).toEqual({
            request_id: "r1",
            input: "Hello there.",
            model: "pockettts",
            voice: { id: "voice_abc" },
            speed: 1.25,
            response_format: "wav",
            seed: 4,
        });
        expect(res.mime).toBe("audio/mpeg");
        expect(await res.blob.text()).toBe("mp3-bytes");
    });

    it("omits what was not given, so the server's defaults apply", async () => {
        fetchMock.mockResolvedValue(audioResponse());

        await createSpeech({ prompt: "hi" });

        expect(lastCall().body).toEqual({ input: "hi" });
    });

    it("surfaces the server's error detail", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ detail: "Unknown voice 'x'" }, 400));

        await expect(createSpeech({ prompt: "hi" })).rejects.toThrow("Unknown voice 'x'");
    });

    it("joins validation errors into one message", async () => {
        fetchMock.mockResolvedValue(
            jsonResponse({ detail: [{ msg: "too long" }, { msg: "bad speed" }] }, 422),
        );

        await expect(createSpeech({ prompt: "hi" })).rejects.toThrow("too long; bad speed");
    });

    it("falls back to the status for a non-JSON failure", async () => {
        fetchMock.mockResolvedValue(new Response("boom", { status: 500 }));

        await expect(createSpeech({ prompt: "hi" })).rejects.toThrow("HTTP 500");
    });

    it("passes the abort signal through", async () => {
        fetchMock.mockResolvedValue(audioResponse());
        const controller = new AbortController();

        await createSpeech({ prompt: "hi" }, controller.signal);

        expect(lastCall().options.signal).toBe(controller.signal);
    });
});

describe("voices and audio request control", () => {
    it("registers a voice sample as a data URL", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ id: "voice_1", name: "me" }));

        const res = await createVoice({
            audio: "data:audio/wav;base64,AAAA",
            name: "me",
            model: "pockettts",
        });

        const { url, body } = lastCall();
        expect(url).toBe("/audio/voices");
        expect(body).toEqual({
            audio: "data:audio/wav;base64,AAAA",
            name: "me",
            model: "pockettts",
        });
        expect(res.id).toBe("voice_1");
    });

    it("lists voices for a model", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ data: [], default: "alba" }));

        await getVoices("pockettts");

        expect(lastCall().url).toBe("/audio/voices?model=pockettts");
    });

    it("lists voices without a model query when none is given", async () => {
        fetchMock.mockResolvedValue(jsonResponse({ data: [] }));

        await getVoices();

        expect(lastCall().url).toBe("/audio/voices");
    });

    it("cancels and polls through the audio routes", async () => {
        fetchMock.mockImplementation(async () => jsonResponse({}));

        await cancelAudio("a b");
        expect(lastCall().url).toBe("/audio/cancellations/a%20b");
        expect(lastCall().options.method).toBe("POST");

        await getAudioProgress("r1");
        expect(lastCall().url).toBe("/audio/progress/r1");
    });
});

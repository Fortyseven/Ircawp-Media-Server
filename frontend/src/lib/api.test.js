import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
    cancelVideo,
    createVideo,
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

// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { describe, expect, it, vi } from "vitest";
import History from "./History.svelte";
import { POSTER_PLACEHOLDER } from "../lib/video.js";
import { AUDIO_PLACEHOLDER } from "../lib/audio-options.js";

const imageItem = {
    id: 1,
    prompt: "a fox",
    model: "qwenimage21",
    seed: 3,
    images: [{ b64_json: "AAAA" }],
};
const videoItem = (overrides = {}) => ({
    id: 2,
    kind: "video",
    prompt: "a cat surfing",
    model: "minimaxh3video",
    seed: 11,
    seconds: 3,
    size: "864x480",
    images: [],
    poster: "data:image/jpeg;base64,POSTER",
    video: { blob: new Blob(["clip"]), fps: 24 },
    ...overrides,
});

function mount(items, props = {}) {
    return render(History, {
        items,
        activeId: null,
        onview: vi.fn(),
        ondelete: vi.fn(),
        onclear: vi.fn(),
        onuseprompt: vi.fn(),
        onusenegative: vi.fn(),
        onuseseed: vi.fn(),
        oncopytobin: vi.fn(),
        ...props,
    });
}

const frames = (container) => [...container.querySelectorAll(".frame")];

describe("History · images (unchanged)", () => {
    it("renders an image entry from its base64 data", () => {
        const { container } = mount([imageItem]);

        const [frame] = frames(container);
        expect(frame.querySelector("img").getAttribute("src")).toBe(
            "data:image/png;base64,AAAA",
        );
        expect(frame.classList.contains("video")).toBe(false);
    });
});

describe("History · video entries", () => {
    it("shows the poster, marks the frame as video and labels the length", () => {
        const { container } = mount([videoItem()]);

        const [frame] = frames(container);
        expect(frame.classList.contains("video")).toBe(true);
        expect(frame.querySelector("img").getAttribute("src")).toBe(
            "data:image/jpeg;base64,POSTER",
        );
        expect(frame.querySelector(".frame-label").textContent).toBe(
            "minimaxh3video · 3 s",
        );
    });

    it("falls back to a placeholder when no poster could be captured", () => {
        const { container } = mount([videoItem({ poster: null })]);

        expect(frames(container)[0].querySelector("img").getAttribute("src")).toBe(
            POSTER_PLACEHOLDER,
        );
    });

    it("badges a video whose file has been dropped from storage", () => {
        const { container } = mount([
            videoItem({ video: { blob: null, expired: true, fps: 24 } }),
        ]);

        expect(frames(container)[0].querySelector(".frame-badge").textContent).toBe(
            "expired",
        );
    });

    it("does not badge a stored video", () => {
        const { container } = mount([videoItem()]);

        expect(frames(container)[0].querySelector(".frame-badge")).toBeNull();
    });

    it("opens the entry when its frame is clicked", async () => {
        const onview = vi.fn();
        const item = videoItem();
        const { container } = mount([item], { onview });

        await fireEvent.click(container.querySelector(".frame-view"));

        expect(onview).toHaveBeenCalledWith(item);
    });

    it("includes the length and size in the tooltip", () => {
        const { container } = mount([videoItem()]);

        const title = container.querySelector(".frame-view").getAttribute("title");
        expect(title).toContain("a cat surfing");
        expect(title).toContain("Length: 3 s");
        expect(title).toContain("Size: 864x480");
    });
});

describe("History · prompt options menu", () => {
    async function openMenu(container) {
        await fireEvent.click(
            container.querySelector('button[aria-label="prompt options"]'),
        );
    }

    it("offers copy-to-media-bin for images", async () => {
        const { container } = mount([imageItem]);
        await openMenu(container);

        expect(screen.getByRole("menuitem", { name: /copy to media bin/i })).toBeTruthy();
    });

    it("omits copy-to-media-bin for videos but keeps prompt and seed", async () => {
        const { container } = mount([videoItem()]);
        await openMenu(container);

        expect(screen.queryByRole("menuitem", { name: /copy to media bin/i })).toBeNull();
        expect(screen.getByRole("menuitem", { name: /use prompt/i })).toBeTruthy();
        expect(screen.getByRole("menuitem", { name: /use seed/i })).toBeTruthy();
    });
});

const audioItem = (overrides = {}) => ({
    id: 3,
    kind: "audio",
    prompt: "Hello there.",
    model: "pockettts",
    voice: "alba",
    speed: 1.5,
    format: "mp3",
    seed: 4,
    created: 1700000000,
    images: [],
    audio: { blob: new Blob(["mp3"]), mime: "audio/mpeg" },
    ...overrides,
});

const openMenu = async (container) => {
    await fireEvent.click(container.querySelector(".frame-useprompt"));
};

describe("History · audio entries", () => {
    it("shows the waveform tile, marks the frame as audio and labels the voice", () => {
        const { container } = mount([audioItem()]);

        const [frame] = frames(container);
        expect(frame.classList.contains("audio")).toBe(true);
        expect(frame.classList.contains("video")).toBe(false);
        expect(frame.querySelector("img").getAttribute("src")).toBe(AUDIO_PLACEHOLDER);
        expect(frame.querySelector(".frame-label").textContent).toBe("pockettts · alba");
    });

    it("describes the voice and speed in the tooltip", () => {
        const { container } = mount([audioItem()]);

        const title = frames(container)[0].querySelector(".frame-view").getAttribute("title");
        expect(title).toContain("Hello there.");
        expect(title).toContain("Voice: alba");
        expect(title).toContain("Speed: 1.5×");
    });

    it("hands the text back as a prompt and the seed back", async () => {
        const onuseprompt = vi.fn();
        const onuseseed = vi.fn();
        const { container } = mount([audioItem()], { onuseprompt, onuseseed });

        await openMenu(container);
        await fireEvent.click(screen.getByRole("menuitem", { name: /use prompt/i }));
        await openMenu(container);
        await fireEvent.click(screen.getByRole("menuitem", { name: /use seed/i }));

        expect(onuseprompt).toHaveBeenCalledWith("Hello there.");
        expect(onuseseed).toHaveBeenCalledWith(4);
    });

    it("can copy a stored clip into the media bin", async () => {
        const oncopytobin = vi.fn();
        const item = audioItem();
        const { container } = mount([item], { oncopytobin });

        await openMenu(container);
        await fireEvent.click(screen.getByRole("menuitem", { name: /copy to media bin/i }));

        expect(oncopytobin).toHaveBeenCalledWith(item);
    });

    it("offers no bin copy when the clip's file is gone", async () => {
        const { container } = mount([audioItem({ audio: { blob: null } })]);

        await openMenu(container);

        expect(screen.queryByRole("menuitem", { name: /copy to media bin/i })).toBeNull();
    });
});


describe("History · upscale entries", () => {
    const upscaleItem = {
        id: 3,
        kind: "upscale",
        prompt: "",
        model: "kandinskyimagesr",
        upscaleFactor: 4,
        creativity: 6,
        sourceImage: "data:image/png;base64,SRC",
        images: [{ b64_json: "OUT" }],
    };

    it("labels the frame with the model and scale and shows the upscaled image", () => {
        const { container } = mount([upscaleItem]);

        expect(screen.getByText("kandinskyimagesr · ×4")).toBeTruthy();
        expect(container.querySelector("img").getAttribute("src")).toBe(
            "data:image/png;base64,OUT",
        );
    });

    it("describes the settings in the tooltip instead of an empty prompt", () => {
        const { container } = mount([upscaleItem]);

        const titled = [...container.querySelectorAll("[title]")].map((e) =>
            e.getAttribute("title"),
        );
        expect(titled).toContain("Upscale ×4, creativity 6");
    });

    it("offers no use-prompt or use-seed, but still copies to the media bin", async () => {
        const oncopytobin = vi.fn();
        mount([upscaleItem], { oncopytobin });

        await fireEvent.click(screen.getByRole("button", { name: /prompt options/i }));

        expect(screen.queryByRole("menuitem", { name: /use prompt/i })).toBeNull();
        expect(screen.queryByRole("menuitem", { name: /use seed/i })).toBeNull();
        await fireEvent.click(screen.getByRole("menuitem", { name: /copy to media bin/i }));
        expect(oncopytobin).toHaveBeenCalledWith(upscaleItem);
    });
});

describe("History · vector entries", () => {
    const vectorItem = (overrides = {}) => ({
        id: 4,
        kind: "vector",
        prompt: "",
        model: "unlimitedsvg",
        temperature: 0.3,
        sourceImage: "data:image/png;base64,SRC",
        created: 1700000000,
        images: [{ svg: "<svg></svg>", b64_json: "PREVIEW", width: 1000, height: 600 }],
        ...overrides,
    });
    const frameTitle = (container) =>
        container.querySelector(".frame-view").getAttribute("title");

    it("labels the frame with the model and SVG and shows the PNG preview", () => {
        const { container } = mount([vectorItem()]);

        expect(screen.getByText("unlimitedsvg · SVG")).toBeTruthy();
        expect(container.querySelector("img").getAttribute("src")).toBe(
            "data:image/png;base64,PREVIEW",
        );
    });

    it("describes the settings in the tooltip instead of an empty prompt", () => {
        const { container } = mount([vectorItem()]);

        const title = frameTitle(container);
        expect(title).toContain("Vectorize");
        expect(title).toContain("temperature 0.3");
        expect(title.startsWith("\n")).toBe(false);
    });

    it("leaves the temperature out of the tooltip when none was set", () => {
        const { container } = mount([vectorItem({ temperature: undefined })]);

        const title = frameTitle(container);
        expect(title).toContain("Vectorize");
        expect(title).not.toContain("temperature");
        expect(title.startsWith("\n")).toBe(false);
    });

    it("offers no use-prompt or use-seed, but still copies to the media bin", async () => {
        const oncopytobin = vi.fn();
        const item = vectorItem();
        mount([item], { oncopytobin });

        await fireEvent.click(screen.getByRole("button", { name: /prompt options/i }));

        expect(screen.queryByRole("menuitem", { name: /use prompt/i })).toBeNull();
        expect(screen.queryByRole("menuitem", { name: /use seed/i })).toBeNull();
        await fireEvent.click(screen.getByRole("menuitem", { name: /copy to media bin/i }));
        expect(oncopytobin).toHaveBeenCalledWith(item);
    });

    it("counts a vector entry as an image, like an upscale", async () => {
        const { container } = mount([vectorItem(), videoItem()]);

        const imageFilter = screen.getByRole("button", { name: /^image$/i });
        expect(imageFilter.getAttribute("title")).toBe("1 image");
        await fireEvent.click(imageFilter);

        const labels = frames(container).map(
            (f) => f.querySelector(".frame-label").textContent,
        );
        expect(labels).toEqual(["unlimitedsvg · SVG"]);
    });
});

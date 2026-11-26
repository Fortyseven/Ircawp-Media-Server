async function request(url, options) {
    const res = await fetch(url, options);
    let body;
    try {
        body = await res.json();
    } catch {
        // Non-JSON error body (e.g. uvicorn's plain-text 500 page).
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        throw new Error("invalid JSON response");
    }
    if (!res.ok) {
        throw new Error(body?.detail ?? `HTTP ${res.status}`);
    }
    return body;
}

function clean(obj) {
    const out = {};
    for (const [key, value] of Object.entries(obj)) {
        if (value !== undefined) out[key] = value;
    }
    return out;
}

function imageRequestBody(params) {
    const {
        images,
        inputFidelity,
        outputSize,
        aspectRatio,
        trueCfgScale,
        negativePrompt,
        resizeInputImages,
        ...rest
    } = params;
    const body = clean(rest);
    if (outputSize !== undefined) body.output_size = outputSize;
    if (trueCfgScale !== undefined) body.true_cfg_scale = trueCfgScale;
    if (negativePrompt !== undefined) body.negative_prompt = negativePrompt;
    if (resizeInputImages !== undefined) {
        body.resize_input_images = resizeInputImages;
    }
    if (images !== undefined) {
        body.images = images.map((url) => ({ image_url: url }));
    }
    if (inputFidelity !== undefined) body.input_fidelity = inputFidelity;
    return body;
}

function postJSON(url, body, signal) {
    return request(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
    });
}

export async function generateImage(params, signal) {
    const { images, ...generationParams } = params;
    return postJSON(
        "/images/generations",
        imageRequestBody(generationParams),
        signal,
    );
}

export async function editImage(params, signal) {
    return postJSON("/images/edits", imageRequestBody(params), signal);
}

export async function createImage(params, signal) {
    if (params.images?.length) {
        return editImage(params, signal);
    }

    const { images, ...generationParams } = params;
    return generateImage(generationParams, signal);
}

export async function cancelImage(requestId) {
    return postJSON(`/images/cancellations/${encodeURIComponent(requestId)}`);
}

export async function getImageProgress(requestId) {
    return request(`/images/progress/${encodeURIComponent(requestId)}`);
}

// ── Video ───────────────────────────────────────────────────────
// Same shape as the image routes: one request held open for the whole
// generation, progress/cancel keyed by `request_id`. The response carries a
// URL; the MP4 is fetched separately (fetchVideoBlob).

export async function createVideo(params, signal) {
    const {
        request_id,
        prompt,
        model,
        size,
        outputSize,
        seconds,
        steps,
        seed,
        images,
    } = params;
    const body = clean({
        request_id,
        prompt,
        model,
        size,
        output_size: outputSize,
        seconds,
        steps,
        seed,
    });
    if (images?.length) {
        body.images = images.map((url) => ({ image_url: url }));
    }
    return postJSON("/videos/generations", body, signal);
}

export async function cancelVideo(requestId) {
    return postJSON(`/videos/cancellations/${encodeURIComponent(requestId)}`);
}

export async function getVideoProgress(requestId) {
    return request(`/videos/progress/${encodeURIComponent(requestId)}`);
}

export async function fetchVideoBlob(url, signal) {
    const res = await fetch(url, { signal });
    if (!res.ok) {
        let detail;
        try {
            detail = (await res.json())?.detail;
        } catch {
            // non-JSON error body
        }
        throw new Error(detail ?? `HTTP ${res.status}`);
    }
    return res.blob();
}

// ── LLM proxy (prompt rewriting / describe-images) ─────────────
// All LLM inference runs server-side (config.yml `llm` section); the
// browser only sends the raw materials and receives the text back.

async function rewritePromptViaBackend(
    { prompt = "", images = [], mode = "generate" },
    signal,
) {
    const body = { mode };
    if (String(prompt ?? "").trim()) body.prompt = String(prompt).trim();
    if (images?.length) {
        body.images = images.map((url) => ({ image_url: url }));
    }
    const res = await postJSON("/prompt/rewrite", body, signal);
    return res.prompt;
}

export async function rewritePrompt({
    prompt,
    hasImages,
    images = [],
    signal,
}) {
    return rewritePromptViaBackend(
        { prompt, images, mode: hasImages ? "edit" : "generate" },
        signal,
    );
}

export async function promptFromImages({ images, signal }) {
    return rewritePromptViaBackend({ images, mode: "describe" }, signal);
}

// The server lists image backends only by default; this UI drives both kinds.
export async function getBackends(media = "all") {
    return request(`/backends?media=${encodeURIComponent(media)}`);
}

export async function unloadBackends() {
    return postJSON("/backends/unload", {});
}

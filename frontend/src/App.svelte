<script>
    import { onMount } from "svelte";
    import PromptForm from "./components/PromptForm.svelte";
    import ResultGrid from "./components/ResultGrid.svelte";
    import LiveSvg from "./components/LiveSvg.svelte";
    import History from "./components/History.svelte";
    import MediaBin from "./components/MediaBin.svelte";
    import {
        cancelAudio,
        cancelImage,
        cancelVideo,
        createImage,
        createSpeech,
        createUpscale,
        createVectorization,
        createVideo,
        createVoice,
        fetchVideoBlob,
        getAudioProgress,
        getBackends,
        getImageProgress,
        getVideoProgress,
        rewritePrompt,
    } from "./lib/api.js";
    import { capturePoster } from "./lib/video.js";
    import {
        getGenerations,
        addGeneration,
        deleteGeneration,
        deleteGenerations,
        clearHistory,
    } from "./lib/db.js";
    import { hasLegacyImages, migrateDraft } from "./lib/draft.js";
    import {
        initMediaBin,
        importHistoryAudio,
        importHistoryImage,
        isReady,
    } from "./lib/media-bin.svelte.js";
    import { playCue } from "./lib/sounds.js";
    let backends = $state([]);
    let defaultBackend = $state("");
    let capabilities = $state({});
    let generating = $state(false);
    let isRevising = $state(false);
    let error = $state("");
    let results = $state(null);
    let history = $state([]);
    let progressPercent = $state(0);
    // What the backend is doing right now (e.g. "encoding prompt"); empty if it doesn't say.
    let progressPhase = $state("");
    let progressTimer = null;
    // The vectorizer's partial drawing (an svg string) while a vector job
    // runs; null before the first one and whenever no vector job is running.
    let livePartial = $state(null);
    let requestController = null;
    let activeRequestId = null;
    // Which kind of generation is running ("image", "video", "audio",
    // "upscale" or "vector"): picks
    // the progress/cancel routes and how progress is drawn.
    let activeKind = $state("image");
    let generationStartedAt = 0;
    let elapsedSeconds = $state(0);
    // A video's step bar only means something while denoising; every other
    // phase (prompt encoding, VAE decode, MP4 encode) is shown as
    // indeterminate rather than parked at a misleading percentage. Speech has
    // no known length up front, so it is always indeterminate; so is a
    // vectorization, which streams an unknown number of tokens.
    const progressIndeterminate = $derived(
        activeKind === "audio" ||
            activeKind === "vector" ||
            (activeKind === "video" && progressPhase !== "denoising"),
    );

    // Request kinds other than a plain image generation.
    const SINGLE_PURPOSE_KINDS = new Set(["video", "audio", "upscale", "vector"]);

    // Wording for the "generating" panel, per kind ("image" is the fallback).
    const GENERATING_LABELS = {
        audio: "speaking…",
        upscale: "upscaling…",
        vector: "vectorizing…",
    };
    const PROGRESS_ARIA_LABELS = {
        video: "video generation progress",
        audio: "speech generation progress",
        upscale: "upscale progress",
        vector: "vectorize progress",
    };

    const PROGRESS_ROUTES = {
        image: { get: getImageProgress, cancel: cancelImage },
        // An upscale is an image-route job: same progress/cancel endpoints.
        upscale: { get: getImageProgress, cancel: cancelImage },
        // A vectorization is an image-route job too.
        vector: { get: getImageProgress, cancel: cancelImage },
        video: { get: getVideoProgress, cancel: cancelVideo },
        audio: { get: getAudioProgress, cancel: cancelAudio },
    };
    let promptFormRef = $state(null);
    // Gate the form on media-bin boot only when a legacy draft (raw data
    // URLs) needs migrating first — normal loads render immediately.
    let booted = $state(!hasLegacyImages());

    function formatElapsed(seconds) {
        const s = Math.max(0, Math.floor(seconds));
        return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    }

    async function pollProgress(requestId, kind) {
        elapsedSeconds = (Date.now() - generationStartedAt) / 1000;
        try {
            const p = await PROGRESS_ROUTES[kind].get(requestId);
            if (kind === "audio") {
                // The server counts finished chunks (sentences) but not the total.
                progressPhase = p.step > 0 ? `speaking · ${p.step} chunks` : "speaking";
                return;
            }
            if (kind === "vector") {
                // The VLM streams tokens; the total is unknown.
                progressPhase = p.step > 0 ? `${p.step} tokens` : "";
                // An absent field keeps the previous drawing. A poll that
                // lands after the job ended must not bring one back.
                if (typeof p.partial_svg === "string" && progressTimer !== null) {
                    livePartial = p.partial_svg;
                }
                return;
            }
            progressPhase = typeof p.phase === "string" ? p.phase : "";
            if (kind === "video") {
                progressPercent =
                    p.phase === "denoising" && p.total_steps > 0
                        ? Math.min(99, Math.round((p.step / p.total_steps) * 100))
                        : 0;
                return;
            }
            if (kind === "upscale") {
                // Steps are tiles; most sources are a single tile.
                progressPhase =
                    p.total_steps > 0 ? `${p.step}/${p.total_steps} tiles` : "";
            }
            const perImage = p.total_steps > 0 ? p.step / p.total_steps : 0;
            const percent = ((p.image_index + perImage) / p.n) * 100;
            progressPercent = Math.min(99, Math.round(percent));
        } catch {
            // not yet registered server-side, or already finished — ignore
        }
    }

    async function refreshHistory() {
        history = await getGenerations();
    }

    onMount(async () => {
        try {
            const b = await getBackends();
            backends = b.backends;
            defaultBackend = b.default;
            capabilities = b.capabilities ?? {};
        } catch (e) {
            error = `backend list: ${e.message}`;
        }
        try {
            await initMediaBin();
            // Import legacy draft images into the bin and rewrite the draft
            // before the form mounts — the form's save effect would
            // otherwise overwrite the draft without them.
            if (hasLegacyImages()) migrateDraft();
        } catch (e) {
            console.error("media bin init failed", e);
            error = e.message;
        }
        booted = true;
        refreshHistory();
    });

    function startProgressPolling(requestId, kind = "image") {
        progressPercent = 0;
        progressPhase = "";
        elapsedSeconds = 0;
        livePartial = null;
        generationStartedAt = Date.now();
        progressTimer = setInterval(() => pollProgress(requestId, kind), 400);
    }

    function stopProgressPolling() {
        clearInterval(progressTimer);
        progressTimer = null;
        livePartial = null;
    }

    async function handleGenerate(params) {
        if (generating) return;
        error = "";
        generating = true;
        const isVideo = params.kind === "video";
        const isAudio = params.kind === "audio";
        const isUpscale = params.kind === "upscale";
        const isVector = params.kind === "vector";
        activeKind = SINGLE_PURPOSE_KINDS.has(params.kind) ? params.kind : "image";
        isRevising = activeKind === "image" && params.rewritePrompt;
        const requestId = crypto.randomUUID();
        activeRequestId = requestId;
        requestController = new AbortController();
        try {
            if (isAudio) {
                // A cloned voice is registered first (the server dedupes by
                // content, so a known clip costs nothing). It forgets voices on
                // unload/restart, hence registering each time instead of caching.
                let voice = params.voice;
                if (params.voiceSample) {
                    progressPhase = "encoding voice";
                    elapsedSeconds = 0;
                    generationStartedAt = Date.now();
                    const timer = setInterval(() => {
                        elapsedSeconds =
                            (Date.now() - generationStartedAt) / 1000;
                    }, 400);
                    try {
                        voice = (
                            await createVoice(
                                {
                                    audio: params.voiceSample,
                                    name: params.voiceName,
                                    model: params.model,
                                },
                                requestController.signal,
                            )
                        ).id;
                    } finally {
                        clearInterval(timer);
                    }
                }
                startProgressPolling(requestId, "audio");
                const speech = await createSpeech(
                    { ...params, voice, request_id: requestId },
                    requestController.signal,
                );
                stopProgressPolling();
                const record = {
                    kind: "audio",
                    prompt: params.prompt,
                    model: params.model || defaultBackend,
                    voice: params.voiceName,
                    cloned: !!params.voiceSample,
                    speed: params.speed,
                    format: params.format,
                    seed: params.seed,
                    // The response is the audio itself, with no server timestamp.
                    created: Math.floor(Date.now() / 1000),
                    images: [],
                    audio: { blob: speech.blob, mime: speech.mime },
                };
                await addGeneration(record);
                results = record;
                playCue("success");
                await refreshHistory();
                return;
            }

            if (isUpscale) {
                startProgressPolling(requestId, "upscale");
                const res = await createUpscale(
                    { ...params, request_id: requestId },
                    requestController.signal,
                );
                stopProgressPolling();
                const record = {
                    kind: "upscale",
                    // No prompt; empty keeps history/search code uniform.
                    prompt: "",
                    model: params.model || defaultBackend,
                    upscaleFactor: params.upscaleFactor,
                    creativity: params.creativity,
                    sourceImage: params.image,
                    created: res.created,
                    images: res.data,
                };
                await addGeneration(record);
                results = record;
                playCue("success");
                await refreshHistory();
                return;
            }

            if (isVector) {
                startProgressPolling(requestId, "vector");
                const res = await createVectorization(
                    { ...params, request_id: requestId },
                    requestController.signal,
                );
                stopProgressPolling();
                const record = {
                    kind: "vector",
                    // No prompt; empty keeps history/search code uniform.
                    prompt: "",
                    model: params.model || defaultBackend,
                    temperature: params.temperature,
                    sourceImage: params.image,
                    created: res.created,
                    images: res.data,
                };
                await addGeneration(record);
                results = record;
                playCue("success");
                await refreshHistory();
                return;
            }

            if (isVideo) {
                startProgressPolling(requestId, "video");
                const res = await createVideo(
                    { ...params, request_id: requestId },
                    requestController.signal,
                );
                stopProgressPolling();
                const video = res.data[0];
                // The server keeps only the newest few files and loses them
                // on restart, so the clip is copied into history now.
                const blob = await fetchVideoBlob(
                    video.url,
                    requestController.signal,
                );
                const record = {
                    kind: "video",
                    prompt: params.prompt,
                    model: params.model || defaultBackend,
                    size: params.size,
                    seconds: params.seconds,
                    seed: params.seed,
                    steps: params.steps,
                    keyframeCount: params.images.length,
                    created: res.created,
                    images: [],
                    poster: await capturePoster(blob),
                    video: { blob, fps: video.fps ?? 24 },
                };
                await addGeneration(record);
                results = record;
                playCue("success");
                await refreshHistory();
                return;
            }

            let rewrittenPrompt = params.prompt;
            if (params.rewritePrompt) {
                try {
                    rewrittenPrompt = await rewritePrompt({
                        prompt: params.prompt,
                        hasImages: params.images.length > 0,
                        images: params.images,
                        signal: requestController.signal,
                    });
                    console.info("prompt rewrite", "NEW: " + rewrittenPrompt);
                } catch (e) {
                    if (e.name === "AbortError") throw e;
                    console.info(
                        "prompt rewrite failed; generating original prompt",
                        e,
                    );
                }
            }
            isRevising = false;
            // Only poll once the request is actually registered server-side.
            startProgressPolling(requestId);
            const generationParams = { ...params, prompt: rewrittenPrompt };
            const res = await createImage(
                { ...generationParams, request_id: requestId },
                requestController.signal,
            );
            stopProgressPolling();
            const record = {
                prompt: params.prompt,
                model: params.model || defaultBackend,
                mode: params.images.length ? "edit" : "generate",
                size: params.size,
                outputSize: params.outputSize,
                aspectRatio: params.aspectRatio,
                trueCfgScale: params.trueCfgScale,
                seed: params.seed,
                scheduler: params.scheduler,
                negativePrompt: params.negativePrompt,
                n: params.n,
                steps: params.steps,
                sourceImage: params.images[0] ?? null,
                created: res.created,
                images: res.data,
            };
            await addGeneration(record);
            results = record;
            playCue("success");
            await refreshHistory();
        } catch (e) {
            if (e.name !== "AbortError") {
                error = e.message;
                playCue("error");
            }
        } finally {
            generating = false;
            isRevising = false;
            requestController = null;
            activeRequestId = null;
            stopProgressPolling();
        }
    }

    async function handleAbort() {
        const requestId = activeRequestId;
        try {
            await PROGRESS_ROUTES[activeKind].cancel(requestId);
        } catch {
            // Not registered server-side yet (or already finished): aborting
            // the request below is the cancellation.
        }
        requestController?.abort();
    }

    function viewHistoryItem(item) {
        results = item;
    }

    // A media bin picture opens in the same viewer as a history entry, so it
    // gets the zoom and pan tools. It is shaped like a result but is not one:
    // no id (nothing in history lights up), no prompt, no seed.
    function viewBinEntry(entry) {
        results = {
            kind: "image",
            model: "media bin",
            prompt: "",
            created: entry.addedAt,
            images: [
                {
                    b64_json: entry.dataUrl.slice(entry.dataUrl.indexOf(",") + 1),
                    mime: entry.mime,
                },
            ],
        };
    }

    function handleUsePrompt(prompt) {
        promptFormRef?.setPrompt(prompt);
    }

    function handleUseNegativePrompt(text) {
        promptFormRef?.setNegativePrompt(text);
    }

    function handleUseSeed(seed) {
        promptFormRef?.setSeed(seed);
    }

    // Clear the init-timeout note once the bin recovers (e.g. after the
    // user closes the blocking tab and hits retry in the bin panel).
    $effect(() => {
        if (isReady() && error.startsWith("storage open timed out")) {
            error = "";
        }
    });

    // Copy a history item's images into the media bin (deliberate copies:
    // clearing history must not lose bin entries). The user then drags bin
    // frames into the editing section.
    function handleCopyToBin(item) {
        if (item.kind === "audio") {
            if (item.audio?.blob) {
                const ext = item.format ?? "audio";
                importHistoryAudio(
                    item.audio.blob,
                    `${item.model}-${item.voice ?? "voice"}-${item.created}.${ext}`,
                );
            }
            return;
        }
        for (const image of item.images ?? []) {
            if (image.b64_json) importHistoryImage(image.b64_json);
        }
    }

    function handleImportFromHistory(id) {
        // DnD payloads are strings; history ids are numeric (autoincrement).
        const item = history.find((h) => String(h.id) === id);
        if (item) handleCopyToBin(item);
    }

    async function handleDelete(id) {
        await deleteGeneration(id);
        refreshHistory();
    }

    async function handleDeleteMany(ids) {
        await deleteGenerations(ids);
        refreshHistory();
    }

    async function handleClear() {
        await clearHistory();
        refreshHistory();
    }
</script>

<div class="app">
    <header class="header">
        <div class="brand">
            <span
                class="brand-mark"
                aria-hidden="true">◉</span
            >
            <h1>ircawp<span>media</span></h1>
        </div>
        <div
            class="status mono"
            class:offline={backends.length === 0}
        >
            <span
                class="status-dot"
                aria-hidden="true"
            ></span>
            {backends.length
                ? `${backends.length} backends · default ${defaultBackend}`
                : "connecting…"}
        </div>
    </header>

    <main
        class="content-shell"
        class:has-history={history.length > 0}
    >
        <section class="workspace">
            <div class="panel form-panel">
                {#if booted}
                    <PromptForm
                        bind:this={promptFormRef}
                        {backends}
                        {defaultBackend}
                        {capabilities}
                        {generating}
                        ongenerate={handleGenerate}
                        onabort={handleAbort}
                    />
                {/if}
            </div>

            <div class="panel result-panel">
                {#if generating}
                    <div class="generating">
                        <div
                            class="safelight"
                            aria-hidden="true"
                        ></div>
                        {#if activeKind === "vector" && !isRevising}
                            <LiveSvg svg={livePartial} />
                        {/if}
                        <p class="mono">
                            {isRevising
                                ? "revising…"
                                : (GENERATING_LABELS[activeKind] ?? "developing…")}
                        </p>
                        {#if !isRevising}
                            <div
                                class="progress-track"
                                class:indeterminate={progressIndeterminate}
                                role="progressbar"
                                aria-label={PROGRESS_ARIA_LABELS[activeKind] ??
                                    "generation progress"}
                                aria-valuenow={progressIndeterminate
                                    ? undefined
                                    : progressPercent}
                                aria-valuemin="0"
                                aria-valuemax="100"
                            >
                                <div
                                    class="progress-fill"
                                    style={progressIndeterminate
                                        ? undefined
                                        : `width: ${progressPercent}%`}
                                ></div>
                            </div>
                            <p class="mono dim progress-label">
                                {#if progressIndeterminate}
                                    {progressPhase || "starting"} · {formatElapsed(
                                        elapsedSeconds,
                                    )}
                                {:else}
                                    {progressPercent}%{progressPhase
                                        ? ` · ${progressPhase}`
                                        : ""}{activeKind === "video" ||
                                    activeKind === "upscale"
                                        ? ` · ${formatElapsed(elapsedSeconds)}`
                                        : ""}
                                {/if}
                            </p>
                        {/if}
                    </div>
                {:else if results}
                    <ResultGrid result={results} />
                {:else}
                    <div class="empty">
                        <p>nothing on the tray yet</p>
                        <p class="mono dim">prompt → generate</p>
                    </div>
                {/if}
                {#if error}
                    <p
                        class="error mono"
                        role="alert"
                    >
                        {error}
                    </p>
                {/if}
            </div>
        </section>

        <MediaBin
            onimportfromhistory={handleImportFromHistory}
            onview={viewBinEntry}
        />

        <History
            items={history}
            activeId={results?.id ?? null}
            onview={viewHistoryItem}
            ondelete={handleDelete}
            ondeletemany={handleDeleteMany}
            onclear={handleClear}
            onuseprompt={handleUsePrompt}
            onusenegative={handleUseNegativePrompt}
            onuseseed={handleUseSeed}
            oncopytobin={handleCopyToBin}
        />
    </main>
</div>

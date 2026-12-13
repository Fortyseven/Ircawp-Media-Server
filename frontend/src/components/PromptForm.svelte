<script>
    import { untrack } from "svelte";
    import EditingImages from "./EditingImages.svelte";
    import {
        getEntries,
        getEntry,
        has,
        isAudioEntry,
        isReady,
        readImageFiles,
        resolve,
        resolveTrayImages,
        setTrayIds,
    } from "../lib/media-bin.svelte.js";
    import { sanitizeCrop } from "../lib/crop.js";
    import TemplateCombobox from "./TemplateCombobox.svelte";
    import PromptTemplates from "./PromptTemplates.svelte";
    import {
        applyTemplate,
        loadTemplates,
        sortedTemplates,
    } from "../lib/prompt-templates.js";
    import {
        DEFAULT_ASPECT_RATIO,
        DEFAULT_OUTPUT_SIZE,
        MATCH_SOURCE,
        dimensionsForAspect,
        getAspectRatioGroups,
    } from "../lib/size-options.js";
    import {
        DEFAULT_VIDEO_OUTPUT_SIZE,
        DEFAULT_VIDEO_SECONDS,
        DEFAULT_VIDEO_SIZE,
        MAX_VIDEO_OUTPUT_SIZE,
        MAX_VIDEO_SECONDS,
        MIN_VIDEO_OUTPUT_SIZE,
        MIN_VIDEO_SECONDS,
        VIDEO_SIZES,
        lengthSummary,
        splitBackends,
    } from "../lib/video-options.js";
    import {
        creativityHint,
        exceedsLimit,
        factorLabel,
        outputDimensions,
        upscaleSettings,
    } from "../lib/upscale-options.js";
    import {
        DEFAULT_SPEECH_FORMAT,
        DEFAULT_SPEED,
        MAX_SPEECH_CHARS,
        MAX_SPEED,
        MIN_SPEED,
        SPEECH_FORMATS,
        binVoice,
        isValidSpeed,
        parseVoiceChoice,
    } from "../lib/audio-options.js";
    import { getVoices, promptFromImages, unloadBackends } from "../lib/api.js";
    import { loadDraft, saveDraft } from "../lib/draft.js";

    let {
        backends = [],
        defaultBackend = "",
        capabilities = {},
        generating = false,
        ongenerate,
        onabort,
    } = $props();

    const initialDraft = untrack(() => loadDraft());
    const initialDraftSettings =
        initialDraft.settings && typeof initialDraft.settings === "object"
            ? initialDraft.settings
            : {};
    // Tray entries are pointers into the media bin ({ binId }), never
    // copies. Legacy drafts stored raw data URLs; those are dropped here —
    // App migrates them into the bin and rewrites the draft before this
    // form mounts when such a draft is present.
    // A crop rides on the tray item (staging state); it round-trips through
    // the draft store, so validate it once on load — a corrupt one is simply
    // dropped and the image stays usable at full size.
    const initialImages = (Array.isArray(initialDraft.images)
        ? initialDraft.images
        : []
    )
        .filter((i) => i && typeof i === "object" && typeof i.binId === "string")
        .map((i) => {
            const crop = sanitizeCrop(i.crop);
            return crop ? { binId: i.binId, crop } : { binId: i.binId };
        });

    let prompt = $state(initialDraft.prompt ?? "");
    // The toggle only controls whether the box is shown (and sent); the text
    // is kept while hidden so re-enabling restores it.
    let negativePrompt = $state(initialDraftSettings.negativePrompt ?? "");
    let showNegativePrompt = $state(
        initialDraftSettings.showNegativePrompt ?? false,
    );
    let templates = $state(loadTemplates());
    let templateName = $state(initialDraftSettings.templateName ?? "");
    let showTemplatesDialog = $state(false);
    let editTemplateName = $state("");
    // Drop a stale selection (template deleted since the last draft save).
    if (templateName && !templates.some((t) => t.name === templateName)) {
        templateName = "";
    }
    let model = $state(initialDraftSettings.model ?? "");
    // Speech-mode settings (an audio model is selected). The voice is a built-in
    // name or "bin:<id>" for a media-bin clip that gets cloned; see audio-options.
    let voiceChoice = $state(initialDraftSettings.voiceChoice ?? "");
    let speechSpeed = $state(initialDraftSettings.speechSpeed ?? DEFAULT_SPEED);
    let speechFormat = $state(
        initialDraftSettings.speechFormat ?? DEFAULT_SPEECH_FORMAT,
    );
    let voiceList = $state([]); // built-in voice names the server offers
    let serverDefaultVoice = $state("");
    let voiceNote = $state("");
    let voiceDragging = $state(false);
    // Video-mode settings (a video model is selected): preset canvas size (or
    // match source, with its own longest edge) and clip length; image mode
    // keeps using aspect + output edge.
    let videoSize = $state(
        initialDraftSettings.videoSize ?? DEFAULT_VIDEO_SIZE,
    );
    let videoOutputSize = $state(
        initialDraftSettings.videoOutputSize ?? DEFAULT_VIDEO_OUTPUT_SIZE,
    );
    let videoSeconds = $state(
        initialDraftSettings.videoSeconds ?? DEFAULT_VIDEO_SECONDS,
    );
    // Upscale-mode settings (an upscaler is selected). Empty means "the
    // server's configured default"; see `effectiveFactor` / `effectiveLevel`.
    let upscaleFactor = $state(initialDraftSettings.upscaleFactor ?? "");
    let upscaleCreativity = $state(initialDraftSettings.upscaleCreativity ?? "");
    // Vectorize-mode temperature; null means "the server default".
    let temperaturePicked = $state(null);
    // Pixel size of the queued source, probed from its data URL.
    let sourceSize = $state(null);
    let aspectRatio = $state(
        initialDraftSettings.aspectRatio ?? DEFAULT_ASPECT_RATIO,
    );
    let outputSize = $state(
        initialDraftSettings.outputSize ?? DEFAULT_OUTPUT_SIZE,
    );
    // Empty field ("default" placeholder) means the model's own tuned default.
    let trueCfgScale = $state(initialDraftSettings.trueCfgScale ?? undefined);
    let seed = $state(initialDraftSettings.seed ?? undefined);
    let scheduler = $state(initialDraftSettings.scheduler ?? "");
    let hadImages = initialImages.length > 0;
    let unloading = $state(false);
    let unloadNote = $state("");
    let n = $state(initialDraftSettings.n ?? 1);
    let steps = $state(initialDraftSettings.steps ?? undefined);
    let images = $state(initialImages);
    let rewritePrompt = $state(initialDraftSettings.rewritePrompt ?? false);
    let resizeInputImages = $state(
        initialDraftSettings.resizeInputImages ?? true,
    );
    // Prompt-from-images (image dropped on the prompt box): in-flight state
    // and its error note.
    let prompting = $state(false);
    let promptNote = $state("");
    let promptDragging = $state(false);

    const BIN_TYPE = "application/x-ircawp-bin";
    const BIN_AUDIO_TYPE = "application/x-ircawp-bin-audio";

    const aspectRatioGroups = $derived(getAspectRatioGroups(images.length > 0));
    // Per-model knobs, advertised by the server via /backends. Unknown
    // backends expose nothing (safe default: controls hidden, model defaults).
    const activeCaps = $derived(capabilities[model || defaultBackend] ?? {});
    // A video model reshapes the form: size/length instead of aspect/output
    // edge, first/last-frame keyframes instead of editing images.
    const isVideo = $derived(activeCaps.media === "video");
    // Speech has no images, size or templates: the prompt is the text to speak.
    const isAudio = $derived(activeCaps.media === "audio");
    // An upscaler takes exactly one image and no prompt, size or sampling knobs.
    const isUpscale = $derived(activeCaps.media === "upscale");
    // A vectorizer is the same shape of tool: one image in, no prompt.
    const isVector = $derived(activeCaps.media === "vector");
    const singleImageTool = $derived(isUpscale || isVector);
    const vectorTemperature = $derived({
        min: activeCaps.vector?.temperature?.[0] ?? 0,
        max: activeCaps.vector?.temperature?.[1] ?? 1,
        fallback: activeCaps.vector?.default_temperature ?? 0,
    });
    const effectiveTemperature = $derived(
        temperaturePicked === null
            ? vectorTemperature.fallback
            : temperaturePicked,
    );
    const backendGroups = $derived(splitBackends(backends, capabilities));
    const upscale = $derived(upscaleSettings(activeCaps));
    const effectiveFactor = $derived(
        upscale.factors.includes(Number(upscaleFactor))
            ? Number(upscaleFactor)
            : upscale.defaultFactor,
    );
    const creativityPicked = $derived(
        upscaleCreativity !== "" &&
            Number.isInteger(Number(upscaleCreativity)) &&
            Number(upscaleCreativity) >= upscale.creativityMin &&
            Number(upscaleCreativity) <= upscale.creativityMax,
    );
    const effectiveLevel = $derived(
        creativityPicked ? Number(upscaleCreativity) : upscale.defaultCreativity,
    );
    // The single queued source image (single-image tools: upscale, vectorize).
    const toolSource = $derived(images[0] ?? null);
    // A crop shrinks the source before it reaches the server, so the
    // output-size preview and limit warning use the cropped size.
    const toolSourceCrop = $derived(toolSource?.crop ?? null);
    const effectiveSourceSize = $derived(
        sourceSize
            ? {
                  width: Math.max(
                      1,
                      Math.round(sourceSize.width * (toolSourceCrop?.w ?? 1)),
                  ),
                  height: Math.max(
                      1,
                      Math.round(sourceSize.height * (toolSourceCrop?.h ?? 1)),
                  ),
              }
            : null,
    );
    const upscaleTooLarge = $derived(
        !!effectiveSourceSize &&
            exceedsLimit(
                effectiveSourceSize.width,
                effectiveSourceSize.height,
                effectiveFactor,
                upscale.maxOutputEdge,
            ),
    );
    const upscaleOutput = $derived(
        effectiveSourceSize
            ? outputDimensions(
                  effectiveSourceSize.width,
                  effectiveSourceSize.height,
                  effectiveFactor,
              )
            : null,
    );
    const MAX_KEYFRAMES = 2;
    const keyframes = $derived(images.slice(0, MAX_KEYFRAMES));
    const secondsValid = $derived(
        Number(videoSeconds) >= MIN_VIDEO_SECONDS &&
            Number(videoSeconds) <= MAX_VIDEO_SECONDS,
    );
    // Match source needs a keyframe to take its shape from.
    const videoMatchSource = $derived(
        isVideo && videoSize === MATCH_SOURCE && keyframes.length > 0,
    );
    const outputValid = $derived(
        !videoMatchSource ||
            (Number.isInteger(Number(videoOutputSize)) &&
                videoOutputSize !== "" &&
                videoOutputSize !== null &&
                Number(videoOutputSize) >= MIN_VIDEO_OUTPUT_SIZE &&
                Number(videoOutputSize) <= MAX_VIDEO_OUTPUT_SIZE),
    );
    const audioEntries = $derived(getEntries().filter(isAudioEntry));
    // What the voice field resolves to. A clip deleted from the bin, or a
    // built-in the server no longer offers, falls back to the default voice.
    const voiceTarget = $derived.by(() => {
        const parsed = parseVoiceChoice(voiceChoice);
        if (parsed.binId) {
            const entry = audioEntries.find((e) => e.id === parsed.binId);
            if (entry) return { kind: "bin", entry };
        }
        const known =
            parsed.name &&
            (voiceList.length === 0 || voiceList.includes(parsed.name));
        return { kind: "builtin", name: known ? parsed.name : "" };
    });
    const voiceSelectValue = $derived(
        voiceTarget.kind === "bin"
            ? binVoice(voiceTarget.entry.id)
            : voiceTarget.name,
    );
    const textLength = $derived(prompt.trim().length);
    const textValid = $derived(textLength <= MAX_SPEECH_CHARS);
    const speedValid = $derived(isValidSpeed(speechSpeed));
    const supportsCfg = $derived(activeCaps.cfg === true);
    const cfgExperimental = $derived(activeCaps.cfg_experimental === true);
    const supportsSeed = $derived(activeCaps.seed === true);
    // Shown unless the backend fixes its step count.
    const supportsSteps = $derived(activeCaps.steps !== false);
    const supportsNegativePrompt = $derived(
        activeCaps.negative_prompt === true,
    );
    const negativeActive = $derived(
        supportsNegativePrompt && showNegativePrompt,
    );
    const schedulerOptions = $derived(activeCaps.schedulers ?? []);
    // A stale pick (model switched, or option removed) falls back to default.
    const activeScheduler = $derived(
        schedulerOptions.includes(scheduler) ? scheduler : "",
    );

    // Dropdown display order: name-sorted, independent of storage order.
    const sorted = $derived(sortedTemplates(templates));
    const activeTemplate = $derived(
        templates.find((t) => t.name === templateName) ?? null,
    );
    // The prompt actually sent: template body with the box text spliced into
    // {prompt} when present, the body alone otherwise, raw box text for none.
    const finalPrompt = $derived(
        activeTemplate && !isAudio
            ? applyTemplate(activeTemplate, prompt)
            : prompt.trim(),
    );
    const canSubmit = $derived(
        !generating &&
            !prompting &&
            (isVector
                ? toolSource !== null
                : isUpscale
                  ? toolSource !== null && !upscaleTooLarge
                  : finalPrompt.trim() !== "" &&
                    (!isVideo || (secondsValid && outputValid)) &&
                    (!isAudio || (textValid && speedValid))),
    );

    // Read the queued source's pixel size so the form can show the output size
    // and warn about the server's cap before a request is sent.
    $effect(() => {
        const entry = isUpscale && toolSource ? getEntry(toolSource.binId) : null;
        sourceSize = null;
        if (!entry?.dataUrl) return;
        let stale = false;
        const probe = new Image();
        probe.onload = () => {
            if (!stale) {
                sourceSize = {
                    width: probe.naturalWidth,
                    height: probe.naturalHeight,
                };
            }
        };
        probe.src = entry.dataUrl;
        return () => {
            stale = true;
        };
    });

    $effect(() => {
        const hasImages = images.length > 0;

        if (hasImages && !hadImages) {
            aspectRatio = MATCH_SOURCE;
            videoSize = MATCH_SOURCE;
        } else if (!hasImages) {
            if (aspectRatio === MATCH_SOURCE) aspectRatio = DEFAULT_ASPECT_RATIO;
            if (videoSize === MATCH_SOURCE) videoSize = DEFAULT_VIDEO_SIZE;
        }

        hadImages = hasImages;
    });

    $effect(() => {
        saveDraft({
            prompt,
            images,
            settings: {
                model,
                voiceChoice,
                speechSpeed,
                speechFormat,
                videoSize,
                videoOutputSize,
                videoSeconds,
                upscaleFactor,
                upscaleCreativity,
                aspectRatio,
                outputSize,
                trueCfgScale,
                seed,
                scheduler,
                n,
                steps,
                rewritePrompt,
                resizeInputImages,
                templateName,
                negativePrompt,
                showNegativePrompt,
            },
        });
    });

    // Publish the tray's bin ids so the media bin can badge "in queue".
    $effect(() => {
        setTrayIds(images.map((i) => i.binId));
    });

    // Cascade: drop tray pointers whose bin entry was deleted (or was
    // already gone before the bin finished loading).
    $effect(() => {
        if (!isReady()) return;
        getEntries(); // track bin mutations
        if (images.some((i) => !has(i.binId))) {
            images = images.filter((i) => has(i.binId));
        }
    });

    // Which voices the selected speech model offers (loads the model, which is
    // quick: it runs on the CPU).
    $effect(() => {
        if (!isAudio) return;
        const target = model || defaultBackend;
        let stale = false;
        voiceNote = "";
        getVoices(target)
            .then((res) => {
                if (stale) return;
                voiceList = (res.data ?? [])
                    .filter((v) => !v.custom)
                    .map((v) => v.id);
                serverDefaultVoice = res.default ?? "";
            })
            .catch((e) => {
                if (!stale) voiceNote = `voice list: ${e.message}`;
            });
        return () => {
            stale = true;
        };
    });

    function isAudioDrag(event) {
        return !!event.dataTransfer?.types?.includes(BIN_AUDIO_TYPE);
    }

    // A media-bin clip dropped on the voice field becomes the voice to clone.
    function handleVoiceDrop(event) {
        if (!isAudioDrag(event)) return;
        event.preventDefault();
        voiceDragging = false;
        try {
            const ids = JSON.parse(event.dataTransfer.getData(BIN_AUDIO_TYPE));
            if (Array.isArray(ids) && typeof ids[0] === "string") {
                voiceChoice = binVoice(ids[0]);
            }
        } catch {
            // malformed payload: keep the current voice
        }
    }

    function handleTemplatesChange(list) {
        templates = list;
        if (templateName && !list.some((t) => t.name === templateName)) {
            templateName = "";
        }
    }

    async function handleUnload() {
        if (unloading) return;
        unloading = true;
        unloadNote = "unloading…";
        try {
            const res = await unloadBackends();
            unloadNote =
                res.unloaded?.length > 0
                    ? `unloaded ${res.unloaded.join(", ")}`
                    : "nothing loaded";
        } catch (e) {
            unloadNote = `unload failed: ${e.message}`;
        } finally {
            unloading = false;
        }
    }

    // Transient feedback: clear the note a few seconds after it appears.
    $effect(() => {
        if (!unloadNote) return;
        const t = setTimeout(() => (unloadNote = ""), 5000);
        return () => clearTimeout(t);
    });

    // dragover can't read payloads, only their types.
    function isImageDrag(event) {
        if (isAudio) return false;
        const types = event.dataTransfer?.types;
        return !!types && (types.includes(BIN_TYPE) || types.includes("Files"));
    }

    // Images dropped on the prompt box (from the media bin or the OS) are
    // described by the LLM and the result replaces the prompt. They are not
    // added to the editing queue.
    function handlePromptDrop(event) {
        if (!isImageDrag(event)) return;
        event.preventDefault();
        promptDragging = false;
        if (prompting || generating) return;

        // DataTransfer is only readable synchronously during the event.
        const raw = event.dataTransfer.getData(BIN_TYPE);
        const files = [...(event.dataTransfer.files ?? [])];
        if (raw) {
            let ids = [];
            try {
                const parsed = JSON.parse(raw);
                if (Array.isArray(parsed)) ids = parsed;
            } catch {
                // malformed payload: nothing to resolve
            }
            runPromptFromImages(async () => resolve(ids));
        } else if (files.length) {
            runPromptFromImages(() => readImageFiles(files));
        }
    }

    async function runPromptFromImages(loadImages) {
        promptNote = "";
        prompting = true;
        try {
            const dataUrls = await loadImages();
            if (!dataUrls.length) {
                promptNote = "prompt from images failed: no usable images";
                return;
            }
            const generated = await promptFromImages({ images: dataUrls });
            prompt = generated;
        } catch (e) {
            if (e.name !== "AbortError") {
                promptNote = `prompt from images failed: ${e.message}`;
            }
        } finally {
            prompting = false;
        }
    }

    // Matches the seed input's max so any generated seed can be re-entered.
    function randomSeed() {
        return crypto.getRandomValues(new Uint32Array(1))[0];
    }

    // Async because a cropped source is re-encoded through a canvas before
    // it is sent; `submitting` keeps a slow encode from double-firing.
    let submitting = $state(false);

    async function submit() {
        if (submitting || !canSubmit) return;
        submitting = true;
        try {
            await doSubmit();
        } finally {
            submitting = false;
        }
    }

    async function doSubmit() {
        const hasSeed = seed != null && seed !== "";
        if (isAudio) {
            const target = voiceTarget;
            const cloned = target.kind === "bin";
            ongenerate({
                kind: "audio",
                prompt: finalPrompt,
                model: model || undefined,
                // Built-in voices go by name; a clone sends its sample, which
                // the app registers with the server just before speaking.
                voice: !cloned && target.name ? target.name : undefined,
                voiceSample: cloned ? target.entry.dataUrl : undefined,
                voiceName: cloned
                    ? (target.entry.name ?? "voice clip")
                    : target.name || serverDefaultVoice || undefined,
                speed: Number(speechSpeed),
                format: speechFormat,
                seed: supportsSeed
                    ? hasSeed
                        ? seed
                        : randomSeed()
                    : undefined,
            });
            return;
        }
        if (singleImageTool) {
            if (!toolSource) return;
            // Resolve the tray item to a data URL, applying its crop if any.
            const [imageUrl] = await resolveTrayImages([toolSource]);
            if (!imageUrl) return;
            ongenerate(
                isVector
                    ? {
                          kind: "vector",
                          model: model || undefined,
                          image: imageUrl,
                          temperature: temperaturePicked ?? undefined,
                      }
                    : {
                          kind: "upscale",
                          model: model || undefined,
                          image: imageUrl,
                          upscaleFactor: effectiveFactor,
                          creativity: effectiveLevel,
                      },
            );
            return;
        }
        if (isVideo) {
            // Only what the video API takes: no n, aspect, rewrite or resize
            // options. Match source sends the longest edge instead of a size.
            ongenerate({
                kind: "video",
                prompt: finalPrompt,
                model: model || undefined,
                size: videoMatchSource ? undefined : videoSize,
                ...(videoMatchSource
                    ? { outputSize: Number(videoOutputSize) }
                    : {}),
                seconds: Number(videoSeconds),
                seed: supportsSeed
                    ? hasSeed
                        ? seed
                        : randomSeed()
                    : undefined,
                steps: supportsSteps ? steps : undefined,
                images: await resolveTrayImages(keyframes),
            });
            return;
        }
        ongenerate({
            prompt: finalPrompt,
            model: model || undefined,
            // Match source: size stays undefined; output_size tells the
            // backend to scale the source's longest side, keeping its shape.
            size: dimensionsForAspect(aspectRatio, outputSize),
            outputSize,
            aspectRatio,
            // Empty input (field cleared) means "model default".
            trueCfgScale:
                supportsCfg && trueCfgScale !== "" ? trueCfgScale : undefined,
            seed: supportsSeed ? (hasSeed ? seed : randomSeed()) : undefined,
            scheduler: activeScheduler || undefined,
            negativePrompt:
                negativeActive && negativePrompt.trim()
                    ? negativePrompt.trim()
                    : undefined,
            n,
            steps: supportsSteps ? steps : undefined,
            // Resolve tray items to data URLs at the API edge, applying any
            // stored crop — the cropped region is what goes to inference.
            images: await resolveTrayImages(images),
            rewritePrompt,
            resizeInputImages,
        });
    }

    export function setPrompt(text) {
        prompt = text;
    }

    export function setNegativePrompt(text) {
        negativePrompt = text;
        showNegativePrompt = true;
    }

    export function setSeed(value) {
        seed = value;
    }

    export function addBinIds(ids) {
        // A single-image tool: a new drop replaces the old one.
        images = singleImageTool
            ? ids.length
                ? [{ binId: ids[ids.length - 1] }]
                : images
            : [...images, ...ids.map((binId) => ({ binId }))];
    }

    function handleShortcut(event) {
        if (event.key === "Escape" && generating) {
            event.preventDefault();
            onabort();
            return;
        }

        if (
            event.ctrlKey &&
            (event.key === "Enter" || event.key.toLowerCase() === "e")
        ) {
            event.preventDefault();
            submit();
        }
    }
</script>

<svelte:window onkeydown={handleShortcut} />

<form
    class="form"
    onsubmit={(e) => {
        e.preventDefault();
        submit();
    }}
>
    {#if !isAudio && !singleImageTool}
    <div class="template-pick">
        <label class="field">
            <span class="label mono">template</span>
            <TemplateCombobox
                bind:value={templateName}
                templates={sorted}
                disabled={generating}
            />
        </label>
        {#if activeTemplate}
            <button
                class="config-button"
                type="button"
                onclick={() => {
                    editTemplateName = activeTemplate.name;
                    showTemplatesDialog = true;
                }}
                disabled={generating}
            >
                edit
            </button>
        {/if}
        <button
            class="config-button"
            type="button"
            onclick={() => {
                editTemplateName = "";
                showTemplatesDialog = true;
            }}
            disabled={generating}
        >
            manage
        </button>
    </div>
    {/if}

    {#if !singleImageTool}
    <label class="field">
        <span class="label mono">{isAudio ? "text" : "prompt"}</span>
        <textarea
            class:drop-target={promptDragging}
            bind:value={prompt}
            rows="4"
            placeholder={prompting
                ? "describing image…"
                : isAudio
                  ? "Text to speak…"
                  : isVideo
                    ? "Describe the scene, the motion, and the sound you want to hear…"
                    : "Place prompt here... (drop an image to generate a prompt from it)"}
            disabled={generating || prompting}
            ondragover={(e) => {
                if (isImageDrag(e)) {
                    e.preventDefault();
                    promptDragging = true;
                }
            }}
            ondragleave={() => (promptDragging = false)}
            ondrop={handlePromptDrop}></textarea>
        {#if isAudio}
            <span
                class="hint mono"
                class:error-note={!textValid}
            >
                {textLength} / {MAX_SPEECH_CHARS}
            </span>
        {/if}
        {#if activeTemplate && !isAudio}
            <p
                class="final-prompt mono"
                title={finalPrompt}
            >
                → {finalPrompt}
            </p>
        {/if}
    </label>
    {/if}

    {#if negativeActive}
        <label class="field">
            <span class="label mono">negative prompt</span>
            <textarea
                bind:value={negativePrompt}
                rows="2"
                placeholder="Things to avoid... (only applies when CFG is above 1)"
                disabled={generating}></textarea>
        </label>
    {/if}

    <button
        class="cta"
        type="submit"
        disabled={!canSubmit}
    >
        {generating
            ? isVector
                ? "vectorizing…"
                : isUpscale
                  ? "upscaling…"
                  : "developing…"
            : prompting
              ? "Describing..."
              : isAudio
                ? "speak"
                : isVector
                  ? "vectorize"
                  : isUpscale
                  ? "upscale"
                  : isVideo
                  ? keyframes.length
                      ? "animate"
                      : "generate video"
                  : images.length
                    ? "edit"
                    : "generate"}
    </button>

    {#if isAudio}
        <div class="field voice-field">
            <span class="label mono">voice</span>
            <div
                class="voice-pick"
                class:drop-target={voiceDragging}
                role="group"
                aria-label="Voice"
                ondragover={(e) => {
                    if (isAudioDrag(e)) {
                        e.preventDefault();
                        voiceDragging = true;
                    }
                }}
                ondragleave={(e) => {
                    if (!e.currentTarget.contains(e.relatedTarget))
                        voiceDragging = false;
                }}
                ondrop={handleVoiceDrop}
            >
                <select
                    value={voiceSelectValue}
                    onchange={(e) => (voiceChoice = e.currentTarget.value)}
                    disabled={generating}
                    aria-label="Voice"
                >
                    <option value=""
                        >default{serverDefaultVoice
                            ? ` (${serverDefaultVoice})`
                            : ""}</option
                    >
                    {#if voiceList.length}
                        <optgroup label="built-in">
                            {#each voiceList as voice}
                                <option value={voice}>{voice}</option>
                            {/each}
                        </optgroup>
                    {/if}
                    {#if audioEntries.length}
                        <optgroup label="clone from media bin">
                            {#each audioEntries as entry, i}
                                <option value={binVoice(entry.id)}
                                    >{entry.name ??
                                        `clip ${audioEntries.length - i}`}</option
                                >
                            {/each}
                        </optgroup>
                    {/if}
                </select>
            </div>
            <span class="hint mono">
                {#if voiceTarget.kind === "bin"}
                    cloning “{voiceTarget.entry.name ?? "voice clip"}” · 5–30 s
                    of clean speech works best
                {:else if audioEntries.length === 0}
                    drop an audio clip into the media bin to clone its voice
                {:else}
                    drag a clip from the media bin here to clone its voice
                {/if}
            </span>
            {#if voiceNote}
                <span
                    class="hint mono error-note"
                    role="alert">{voiceNote}</span
                >
            {/if}
        </div>
    {:else}
        <EditingImages
            bind:images
            onbinids={addBinIds}
            labels={isVideo
                ? ["first frame", "last frame"]
                : singleImageTool
                  ? ["source"]
                  : []}
            dropHint={isVideo
                ? "drop up to two keyframes here from the media bin (first, last)"
                : isVector
                  ? "drop the image to vectorize here from the media bin"
                  : isUpscale
                    ? "drop the image to upscale here from the media bin"
                    : undefined}
        />
        {#if singleImageTool && images.length > 1}
            <p class="hint mono">
                only the first image is {isVector ? "vectorized" : "upscaled"}
            </p>
        {/if}
        {#if isVideo && images.length > MAX_KEYFRAMES}
            <p class="hint mono">
                only the first two images are used (first and last frame)
            </p>
        {/if}
    {/if}

    {#if !isAudio && !singleImageTool}
    <div class="rewrite-row">
        {#if !isVideo}
            <label class="rewrite-toggle">
                <input
                    type="checkbox"
                    bind:checked={rewritePrompt}
                    disabled={generating}
                />
                <span>rewrite prompt</span>
            </label>
        {/if}
        {#if supportsNegativePrompt}
            <label class="rewrite-toggle">
                <input
                    type="checkbox"
                    bind:checked={showNegativePrompt}
                    disabled={generating}
                />
                <span>negative prompt</span>
            </label>
        {/if}
        {#if !isVideo}
            <label class="rewrite-toggle">
                <input
                    type="checkbox"
                    bind:checked={resizeInputImages}
                    disabled={generating}
                />
                <span>resize media</span>
            </label>
        {/if}
    </div>
    {/if}

    {#if promptNote}
        <span
            class="hint mono error-note"
            role="alert"
        >
            {promptNote}
        </span>
    {/if}

    <div class="row">
        <div class="field grow model-field">
            <span class="label mono">model</span>
            <div class="model-pick">
                <select
                    bind:value={model}
                    disabled={generating}
                >
                    <option value="">default ({defaultBackend || "…"})</option>
                    {#if backendGroups.video.length || backendGroups.audio.length || backendGroups.upscale.length || backendGroups.vector.length}
                        <optgroup label="image">
                            {#each backendGroups.image as b}
                                <option value={b}>{b}</option>
                            {/each}
                        </optgroup>
                        {#if backendGroups.video.length}
                            <optgroup label="video">
                                {#each backendGroups.video as b}
                                    <option value={b}>{b}</option>
                                {/each}
                            </optgroup>
                        {/if}
                        {#if backendGroups.audio.length}
                            <optgroup label="speech">
                                {#each backendGroups.audio as b}
                                    <option value={b}>{b}</option>
                                {/each}
                            </optgroup>
                        {/if}
                        {#if backendGroups.upscale.length}
                            <optgroup label="upscale">
                                {#each backendGroups.upscale as b}
                                    <option value={b}>{b}</option>
                                {/each}
                            </optgroup>
                        {/if}
                        {#if backendGroups.vector.length}
                            <optgroup label="vectorize">
                                {#each backendGroups.vector as b}
                                    <option value={b}>{b}</option>
                                {/each}
                            </optgroup>
                        {/if}
                    {:else}
                        {#each backends as b}
                            <option value={b}>{b}</option>
                        {/each}
                    {/if}
                </select>
                <button
                    class="config-button"
                    type="button"
                    onclick={handleUnload}
                    disabled={generating || unloading}
                    title="Unload all models from the backend server"
                >
                    {unloading ? "unloading…" : "unload"}
                </button>
            </div>
            {#if unloadNote}
                <span class="hint mono">{unloadNote}</span>
            {/if}
        </div>

        {#if !isVideo && !isAudio && !singleImageTool}
            <label class="field">
                <span class="label mono">images</span>
                <select
                    bind:value={n}
                    disabled={generating}
                >
                    <option value={1}>1</option>
                    <option value={2}>2</option>
                    <option value={3}>3</option>
                    <option value={4}>4</option>
                </select>
            </label>
        {/if}
    </div>

    <div class="row">
        {#if isAudio}
            <label class="field">
                <span class="label mono">speed</span>
                <input
                    type="number"
                    bind:value={speechSpeed}
                    min={MIN_SPEED}
                    max={MAX_SPEED}
                    step="0.05"
                    class:invalid={!speedValid}
                    aria-invalid={!speedValid}
                    disabled={generating}
                />
                <span class="hint mono">
                    {speedValid
                        ? "pitch is kept"
                        : `${MIN_SPEED} to ${MAX_SPEED}×`}
                </span>
            </label>

            <label class="field">
                <span class="label mono">format</span>
                <select
                    bind:value={speechFormat}
                    disabled={generating}
                >
                    {#each SPEECH_FORMATS as option}
                        <option value={option.value}>{option.label}</option>
                    {/each}
                </select>
            </label>
        {:else if isUpscale}
            <label class="field">
                <span class="label mono">scale</span>
                <select
                    value={effectiveFactor}
                    onchange={(e) =>
                        (upscaleFactor = Number(e.currentTarget.value))}
                    disabled={generating}
                    aria-label="Scale"
                >
                    {#each upscale.factors as factor}
                        <option value={factor}>{factorLabel(factor)}</option>
                    {/each}
                </select>
                <span
                    class="hint mono"
                    class:error-note={upscaleTooLarge}
                    role={upscaleTooLarge ? "alert" : undefined}
                >
                    {#if upscaleTooLarge}
                        {upscaleOutput.width}×{upscaleOutput.height} is over the
                        {upscale.maxOutputEdge}px limit
                    {:else if upscaleOutput}
                        {effectiveSourceSize.width}×{effectiveSourceSize.height} → {upscaleOutput.width}×{upscaleOutput.height}
                    {:else}
                        longest edge up to {upscale.maxOutputEdge}px
                    {/if}
                </span>
            </label>

            <label class="field grow">
                <span class="label mono">creativity</span>
                <input
                    type="range"
                    min={upscale.creativityMin}
                    max={upscale.creativityMax}
                    step="1"
                    value={effectiveLevel}
                    oninput={(e) =>
                        (upscaleCreativity = Number(e.currentTarget.value))}
                    disabled={generating}
                    aria-label="Creativity"
                    aria-valuetext="{effectiveLevel}, {creativityHint(
                        effectiveLevel,
                        upscale.creativityMin,
                        upscale.creativityMax,
                    )}"
                />
                <span class="hint mono">
                    {effectiveLevel} · {creativityHint(
                        effectiveLevel,
                        upscale.creativityMin,
                        upscale.creativityMax,
                    )}
                </span>
            </label>
        {:else if isVector}
            <label class="field grow">
                <span class="label mono">temperature</span>
                <input
                    type="range"
                    min={vectorTemperature.min}
                    max={vectorTemperature.max}
                    step="0.05"
                    value={effectiveTemperature}
                    oninput={(e) =>
                        (temperaturePicked = Number(e.currentTarget.value))}
                    disabled={generating}
                    aria-label="Temperature"
                />
                <span class="hint mono">
                    {effectiveTemperature} · 0 is deterministic, higher varies
                    the result
                </span>
            </label>
        {:else if isVideo}
            <label class="field">
                <span class="label mono">size</span>
                <select
                    bind:value={videoSize}
                    disabled={generating}
                >
                    {#if keyframes.length}
                        <option value={MATCH_SOURCE}>Match source</option>
                    {/if}
                    {#each VIDEO_SIZES as option}
                        <option value={option.value}>{option.label}</option>
                    {/each}
                </select>
            </label>

            {#if videoMatchSource}
                <label class="field">
                    <span class="label mono">output</span>
                    <input
                        type="number"
                        bind:value={videoOutputSize}
                        min={MIN_VIDEO_OUTPUT_SIZE}
                        max={MAX_VIDEO_OUTPUT_SIZE}
                        step="1"
                        class:invalid={!outputValid}
                        aria-invalid={!outputValid}
                        disabled={generating}
                    />
                </label>
            {/if}

            <label class="field">
                <span class="label mono">seconds</span>
                <input
                    type="number"
                    bind:value={videoSeconds}
                    min={MIN_VIDEO_SECONDS}
                    max={MAX_VIDEO_SECONDS}
                    step="any"
                    class:invalid={!secondsValid}
                    aria-invalid={!secondsValid}
                    disabled={generating}
                />
                <span class="hint mono">
                    {secondsValid
                        ? lengthSummary(videoSeconds)
                        : `${MIN_VIDEO_SECONDS} to ${MAX_VIDEO_SECONDS} s`}
                </span>
            </label>
        {:else}
            <label class="field">
                <span class="label mono">aspect</span>
                <select
                    bind:value={aspectRatio}
                    disabled={generating}
                >
                    {#each aspectRatioGroups as group}
                        <optgroup label={group.label}>
                            {#each group.options as option}
                                <option value={option.value}
                                    >{option.label}</option
                                >
                            {/each}
                        </optgroup>
                    {/each}
                </select>
            </label>

            <label class="field">
                <span class="label mono">output</span>
                <input
                    type="number"
                    placeholder="default"
                    bind:value={outputSize}
                    min="256"
                    max="8192"
                    disabled={generating}
                />
            </label>
        {/if}

        {#if supportsSteps}
            <label class="field">
                <span class="label mono">steps</span>
                <input
                    type="number"
                    bind:value={steps}
                    min="1"
                    max="100"
                    placeholder={isVideo ? "default" : undefined}
                    disabled={generating}
                />
            </label>
        {/if}

        {#if supportsCfg}
            <label class="field small">
                <span class="label mono">cfg scale</span>
                <input
                    type="number"
                    bind:value={trueCfgScale}
                    min="0"
                    step="0.1"
                    placeholder="default"
                    disabled={generating}
                />
                {#if cfgExperimental}
                    <span class="hint mono">
                        CFG-free distillation — values above 1 run an untrained
                        guidance path (experimental)
                    </span>
                {/if}
            </label>
        {/if}

        {#if supportsSeed}
            <label class="field">
                <span class="label mono">seed</span>
                <input
                    type="number"
                    bind:value={seed}
                    min="0"
                    max="4294967295"
                    step="1"
                    placeholder="random"
                    disabled={generating}
                />
            </label>
        {/if}

        {#if schedulerOptions.length > 0}
            <label class="field">
                <span class="label mono">scheduler</span>
                <select
                    bind:value={scheduler}
                    disabled={generating}
                >
                    <option value="">default</option>
                    {#each schedulerOptions as option}
                        <option value={option}>{option}</option>
                    {/each}
                </select>
            </label>
        {/if}
    </div>

    {#if isAudio}
        <p class="hint mono">
            speech runs on the CPU, next to whatever model is loaded · esc
            stops it between sentences · a cloned voice is encoded on first
            use
        </p>
    {:else if isUpscale}
        <p class="hint mono">
            works in 1024px tiles, so big ×4 jobs take a minute or more · esc
            stops it between tiles · output is a PNG without transparency · the
            model keeps ~11 GB of GPU memory until you unload it
        </p>
    {:else if isVideo}
        <p class="hint mono">
            video takes minutes · esc stops it at the next step · the model
            keeps most of the GPU's memory until you unload it
        </p>
    {:else if n > 1}
        <p class="hint mono">
            {n} images render sequentially — allow ~{n}× the time
        </p>
    {/if}
</form>

{#if showTemplatesDialog}
    <PromptTemplates
        editName={editTemplateName}
        onchange={handleTemplatesChange}
        onclose={() => (showTemplatesDialog = false)}
    />
{/if}

<style lang="scss">
    .form {
        display: flex;
        flex-direction: column;
        gap: 0.9rem;

        .field {
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            &.grow {
                flex: 1;
            }
            &.small {
                flex: 0 0 4rem;
            }
            label {
                font-size: 0.68rem;
                letter-spacing: 0.14em;
                text-transform: uppercase;
                color: var(--muted);
            }
        }
        textarea,
        select,
        input[type="number"] {
            font-family: var(--font-display);
            font-size: 0.92rem;
            color: var(--text);
            background: var(--bg-deep);
            border: 1px solid var(--border);
            border-radius: 7px;
            padding: 0.55rem 0.7rem;
            transition: border-color 0.15s;
        }

        textarea {
            resize: vertical;
            min-height: 90px;
        }

        textarea:focus,
        select:focus,
        input[type="number"]:focus {
            outline: none;
            border-color: var(--amber);
        }

        input[type="number"].invalid,
        input[type="number"].invalid:focus {
            border-color: var(--danger);
        }

        textarea.drop-target {
            border-color: var(--amber);
            background: var(--amber-dim);
        }

        textarea:disabled,
        select:disabled,
        input[type="number"]:disabled {
            opacity: 0.5;
        }

        input[type="range"] {
            accent-color: var(--amber);
            margin: 0.55rem 0;
            width: 100%;
        }

        input[type="range"]:disabled {
            opacity: 0.5;
        }
        /* --------------------------- */

        .cta {
            font-family: var(--font-mono);
            font-size: 0.85rem;
            letter-spacing: 0.1em;
            text-transform: lowercase;
            color: var(--bg-deep);
            background: var(--amber);
            border: none;
            border-radius: 8px;
            padding: 0.75rem;
            cursor: pointer;
            transition:
                background 0.15s,
                transform 0.1s;

            &:hover:not(:disabled) {
                background: var(--amber-bright);
            }

            &:active:not(:disabled) {
                transform: translateY(1px);
            }

            &:disabled {
                background: var(--border);
                color: var(--muted);
                cursor: not-allowed;
            }
        }

        /* --------------------------- */

        .model-pick {
            display: flex;
            gap: 0.45rem;
            align-items: center;

            select {
                flex: 1;
            }
        }

        /* --------------------------- */

        .rewrite-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }

        .rewrite-toggle {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            color: var(--muted);
            font-size: 0.8rem;
            cursor: pointer;

            &:has(input:disabled) {
                cursor: not-allowed;
                opacity: 0.5;
            }

            input {
                accent-color: var(--amber);
            }
        }

        /* --------------------------- */

        .upload {
            display: flex;
            flex-direction: column;
            gap: 0.6rem;
        }
    }
</style>

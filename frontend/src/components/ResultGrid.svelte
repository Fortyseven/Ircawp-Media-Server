<script>
    import { speechExtension } from "../lib/audio-options.js";

    let { result = null } = $props();

    let comparing = $state(false);
    let sourceDimensions = $state(null);
    let outputDimensions = $state({});

    const sourceImage = $derived(result?.sourceImage ?? null);

    const isVideo = $derived(result?.kind === "video");
    const isAudio = $derived(result?.kind === "audio");
    const isUpscale = $derived(result?.kind === "upscale");
    // Generated speech lives in history as a Blob, like video.
    let audioUrl = $state(null);
    let audioEl = $state(null);
    let audioDuration = $state(null);
    const fps = $derived(result?.video?.fps ?? 24);
    // Videos live in history as Blobs; the player needs an object URL that is
    // released as soon as the result changes or this view goes away.
    let videoUrl = $state(null);
    let videoEl = $state(null);
    // Real frame size and length, known once the browser has read the file.
    let videoInfo = $state(null);

    $effect(() => {
        result;
        comparing = false;
        sourceDimensions = null;
        outputDimensions = {};
        videoInfo = null;
        audioDuration = null;
    });

    // An upscale's before/after sizes are the point of the result, so read the
    // source's size up front instead of waiting for the compare key.
    $effect(() => {
        if (result?.kind !== "upscale" || !result.sourceImage) return;
        let stale = false;
        const probe = new Image();
        probe.onload = () => {
            if (!stale) {
                sourceDimensions = {
                    width: probe.naturalWidth,
                    height: probe.naturalHeight,
                };
            }
        };
        probe.src = result.sourceImage;
        return () => {
            stale = true;
        };
    });

    $effect(() => {
        const blob = result?.audio?.blob;
        if (!blob) {
            audioUrl = null;
            return;
        }
        const url = URL.createObjectURL(blob);
        audioUrl = url;
        return () => URL.revokeObjectURL(url);
    });

    // A fresh clip plays right away; browsers may refuse until the user has
    // interacted, in which case the controls are right there.
    $effect(() => {
        if (audioEl && audioUrl) audioEl.play?.()?.catch?.(() => {});
    });

    $effect(() => {
        const blob = result?.video?.blob;
        if (!blob) {
            videoUrl = null;
            return;
        }
        const url = URL.createObjectURL(blob);
        videoUrl = url;
        return () => URL.revokeObjectURL(url);
    });

    // A fresh result starts playing; browsers may refuse until the user
    // interacts, in which case the controls are right there.
    $effect(() => {
        if (videoEl && videoUrl) videoEl.play?.()?.catch?.(() => {});
    });

    function saveVideoInfo(event) {
        const el = event.currentTarget;
        videoInfo = {
            width: el.videoWidth,
            height: el.videoHeight,
            duration: el.duration,
        };
    }

    function videoSummary(info) {
        return `${info.width}×${info.height} · ${info.duration.toFixed(2)} s · ${fps} fps`;
    }

    function handleKeyDown(event) {
        if (event.target instanceof HTMLTextAreaElement) return;
        if (event.ctrlKey || event.metaKey || event.altKey) return;

        if (event.key.toLowerCase() === "z" && sourceImage) {
            event.preventDefault();
            comparing = true;
        }
    }

    function handleKeyUp(event) {
        if (event.key.toLowerCase() === "z") comparing = false;
    }

    function saveSourceDimensions(event) {
        sourceDimensions = {
            width: event.currentTarget.naturalWidth,
            height: event.currentTarget.naturalHeight,
        };
    }

    function saveOutputDimensions(index, event) {
        outputDimensions[index] = {
            width: event.currentTarget.naturalWidth,
            height: event.currentTarget.naturalHeight,
        };
    }

    function comparisonStyle(index) {
        const output = outputDimensions[index];
        if (!sourceDimensions || !output) return undefined;

        const sourceEdge = Math.max(
            sourceDimensions.width,
            sourceDimensions.height,
        );
        const outputEdge = Math.max(output.width, output.height);
        if (sourceEdge >= outputEdge) return undefined;

        const scale = outputEdge / sourceEdge;
        // return `width: ${sourceDimensions.width * scale}px;`;
        return `width: 100%;`;
    }
</script>

<svelte:window
    onkeydown={handleKeyDown}
    onkeyup={handleKeyUp}
    onblur={() => (comparing = false)}
/>

{#if result}
    <div class="result-meta mono">
        <span>{result.model}</span>
        {#if isVideo && videoInfo}
            <span>{videoSummary(videoInfo)}</span>
        {:else if result.aspectRatio && result.outputSize}
            <span>{result.aspectRatio} · {result.outputSize}px</span>
        {:else if result.size}
            <span>{result.size}</span>
        {/if}
        {#if isUpscale}
            <span>×{result.upscaleFactor} · creativity {result.creativity}</span>
            {#if sourceDimensions && outputDimensions[0]}
                <span
                    >{sourceDimensions.width}×{sourceDimensions.height} → {outputDimensions[0]
                        .width}×{outputDimensions[0].height}</span
                >
            {:else if outputDimensions[0]}
                <span
                    >{outputDimensions[0].width}×{outputDimensions[0]
                        .height}</span
                >
            {/if}
        {/if}
        {#if isAudio}
            {#if result.voice}<span>{result.voice}</span>{/if}
            {#if result.speed != null && result.speed !== 1}
                <span>{result.speed}×</span>
            {/if}
        {/if}
        {#if result.seed !== undefined}
            <span>seed {result.seed}</span>
        {/if}
        {#if result.quality && result.quality !== "standard"}
            <span>{result.quality}</span>
        {/if}
        <span>{new Date(result.created * 1000).toLocaleTimeString()}</span>
    </div>

    {#if isAudio}
        <div class="grid">
            <figure class="shot audio-shot">
                {#if audioUrl}
                    <!-- Generated speech: the text is the prompt line below. -->
                    <!-- svelte-ignore a11y_media_has_caption -->
                    <audio
                        bind:this={audioEl}
                        src={audioUrl}
                        controls
                        preload="auto"
                        aria-label={result.prompt}
                        onloadedmetadata={(e) =>
                            (audioDuration = e.currentTarget.duration)}
                    ></audio>
                    <figcaption class="mono">
                        <span>
                            {result.format ?? "audio"}{audioDuration
                                ? ` · ${audioDuration.toFixed(1)} s`
                                : ""}
                        </span>
                        <a
                            class="dl"
                            href={audioUrl}
                            download="ircawp-{result.created}.{speechExtension(
                                result.format,
                            )}"
                        >
                            download
                        </a>
                    </figcaption>
                {:else}
                    <div class="video-expired">
                        <p class="mono">
                            audio no longer stored — the text and seed are
                            still in history.
                        </p>
                    </div>
                {/if}
            </figure>
        </div>
    {:else if isVideo}
        <div class="grid">
            <figure class="shot">
                {#if videoUrl}
                    <!-- Generated audio (music, effects, speech) has no caption
                         source; an empty <track> would only hide this warning. -->
                    <!-- svelte-ignore a11y_media_has_caption -->
                    <video
                        bind:this={videoEl}
                        src={videoUrl}
                        poster={result.poster ?? undefined}
                        controls
                        loop
                        playsinline
                        preload="auto"
                        aria-label={result.prompt}
                        onloadedmetadata={saveVideoInfo}
                    ></video>
                    <figcaption class="mono">
                        <span>
                            {#if result.keyframeCount === 1}
                                from first frame
                            {:else if result.keyframeCount >= 2}
                                from first + last frame
                            {:else}
                                text to video
                            {/if}
                        </span>
                        <a
                            class="dl"
                            href={videoUrl}
                            download="ircawp-{result.created}.mp4"
                        >
                            download
                        </a>
                    </figcaption>
                {:else}
                    <div class="video-expired">
                        {#if result.poster}
                            <img
                                src={result.poster}
                                alt={result.prompt}
                            />
                        {/if}
                        <p class="mono">
                            video no longer stored — only the newest clips
                            keep their file. The prompt and seed are still
                            in history.
                        </p>
                    </div>
                {/if}
            </figure>
        </div>
    {:else}
    <div
        class="grid"
        class:multi={result.images.length > 1}
    >
        {#each result.images as img, i}
            <figure class="shot">
                <img
                    src={comparing && sourceImage
                        ? sourceImage
                        : `data:image/png;base64,${img.b64_json}`}
                    alt={comparing ? "Original input image" : result.prompt}
                    style={comparing ? comparisonStyle(i) : undefined}
                    onload={(event) => {
                        if (comparing) {
                            saveSourceDimensions(event);
                        } else {
                            saveOutputDimensions(i, event);
                        }
                    }}
                />
                <figcaption class="mono">
                    {#if comparing}
                        <span class="comparison-label"
                            >original · release z</span
                        >
                    {:else if img.revised_prompt}
                        <span
                            class="revised"
                            title={img.revised_prompt}>revised</span
                        >
                    {/if}
                    <a
                        class="dl"
                        href="data:image/png;base64,{img.b64_json}"
                        download="ircawp-{result.created}-{i + 1}.png"
                    >
                        download
                    </a>
                </figcaption>
            </figure>
        {/each}
    </div>
    {/if}

    {#if sourceImage}
        <p class="comparison-hint mono">hold z to compare original</p>
    {/if}

    {#if !isUpscale}
        <p class="prompt-line">“{result.prompt}”</p>
    {/if}
{/if}

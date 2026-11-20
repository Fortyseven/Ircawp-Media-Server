<script>
    let { result = null } = $props();

    let comparing = $state(false);
    let sourceDimensions = $state(null);
    let outputDimensions = $state({});

    const sourceImage = $derived(result?.sourceImage ?? null);

    const isVideo = $derived(result?.kind === "video");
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
        {#if result.seed !== undefined}
            <span>seed {result.seed}</span>
        {/if}
        {#if result.quality && result.quality !== "standard"}
            <span>{result.quality}</span>
        {/if}
        <span>{new Date(result.created * 1000).toLocaleTimeString()}</span>
    </div>

    {#if isVideo}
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

    <p class="prompt-line">“{result.prompt}”</p>
{/if}

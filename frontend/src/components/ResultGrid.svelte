<script module>
    // Inline SVG ids live in the page's one document, so every prepared SVG
    // needs a scope no other result (or other grid instance) has used.
    let inlineSerial = 0;
</script>

<script>
    import { tick } from "svelte";
    import { rescaleDrawable } from "../lib/resize.js";
    import { speechExtension } from "../lib/audio-options.js";
    import { prepareInlineSvg } from "../lib/svg-inline.js";
    import { stepZoom, zoomLabel } from "../lib/zoom.js";

    let { result = null } = $props();

    let comparing = $state(false);
    // Shift+Z: show the upscaled image rescaled back to the original size
    // (the same image "copy original size" puts on the clipboard). The
    // rescaled data URLs are generated once and cached per result.
    let showingRescaled = $state(false);
    let rescaledUrls = $state({});
    const rescaledInFlight = {};
    let sourceDimensions = $state(null);
    let outputDimensions = $state({});

    const sourceImage = $derived(result?.sourceImage ?? null);

    const isVideo = $derived(result?.kind === "video");
    const isAudio = $derived(result?.kind === "audio");
    const isUpscale = $derived(result?.kind === "upscale");
    const isVector = $derived(result?.kind === "vector");
    // At ×1 the output already is the original size, so there is nothing to
    // resize back to; the button only earns its place above that.
    const showOriginalSizeCopy = $derived(
        isUpscale && (result?.upscaleFactor ?? 1) > 1,
    );

    // A new scope for every result, so ids never repeat across consecutive
    // results; the image index separates the images within one result.
    const inlineScope = $derived.by(() => {
        result;
        return `svg${++inlineSerial}`;
    });
    // Vectorized images drawn as a real inline <svg> (null: use the PNG
    // preview <img>). Prepared once per result, not per render.
    const prepared = $derived(
        isVector
            ? result.images.map((img, i) =>
                  img.svg
                      ? prepareInlineSvg(img.svg, `${inlineScope}-${i}`)
                      : null,
              )
            : [],
    );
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

    // Per-image zoom level (see lib/zoom.js); absent means "fit the window".
    // It belongs to one result: a different history entry or a fresh
    // generation starts fitted again. `.pre` so the new image never gets a
    // frame at the old zoom.
    let zoom = $state({});
    let altHeld = $state(false);
    // The prompt line clamps to a few lines; when the clamp actually cuts
    // text the line turns into a button that opens the full prompt in a
    // dialog. `promptOverflows` is measured, not guessed.
    let promptModal = $state(false);
    let promptEl = $state(null);
    let promptOverflows = $state(false);
    // Ctrl+Space held: clicking zooms (Alt: out). Plain Space held: dragging
    // pans a zoomed picture. `panning` is the drag in progress, if any.
    let zoomArmed = $state(false);
    let spaceHeld = $state(false);
    let panning = $state(null);

    $effect.pre(() => {
        result;
        zoom = {};
    });

    $effect(() => {
        result;
        comparing = false;
        showingRescaled = false;
        rescaledUrls = {};
        for (const key of Object.keys(rescaledInFlight)) delete rescaledInFlight[key];
        sourceDimensions = null;
        outputDimensions = {};
        videoInfo = null;
        audioDuration = null;
        promptModal = false;
    });

    // scrollHeight above clientHeight means the clamp is cutting text.
    // Re-measured when the prompt changes and when the column resizes.
    $effect(() => {
        const el = promptEl;
        result?.prompt;
        if (!el) return;
        const measure = () => {
            promptOverflows = el.scrollHeight > el.clientHeight;
        };
        measure();
        if (typeof ResizeObserver === "undefined") return;
        const observer = new ResizeObserver(measure);
        observer.observe(el);
        return () => observer.disconnect();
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

    // Space and Ctrl+Space belong to the zoom tools only when typing or a
    // control isn't using them, and only for pictures.
    function spaceIsOurs(event) {
        if (isVideo || isAudio) return false;
        const target = event.target;
        return !(
            target instanceof Element &&
            target.closest(
                "input, textarea, select, button, a, video, audio, [contenteditable]",
            )
        );
    }

    // ── copy the zoomed view ───────────────────────────────────

    // The frame of each image, and which one was zoomed last: Ctrl+C copies
    // that one when several are on screen.
    let shotViews = $state([]);
    let lastZoomed = null;
    let copyNote = $state(null);
    let copyNoteTimer;

    function copyIndex() {
        if (lastZoomed !== null && zoom[lastZoomed] != null) return lastZoomed;
        const first = Object.keys(zoom)[0];
        return first === undefined ? null : Number(first);
    }

    function showCopyNote(index, text) {
        copyNote = { index, text };
        clearTimeout(copyNoteTimer);
        copyNoteTimer = setTimeout(() => (copyNote = null), 2500);
    }

    // What is on screen for image `index`, as something canvas can draw: the
    // <img> itself, or (an inline svg has no pixels of its own) the SVG
    // rasterized through a detached Image. `boxElement` is the element whose
    // rectangle is the whole picture.
    async function drawSource(index) {
        const frame = shotViews[index];
        if (!frame) return null;
        const img = frame.querySelector("img");
        if (img) {
            if (!img.naturalWidth) return null;
            return {
                drawable: img,
                naturalWidth: img.naturalWidth,
                naturalHeight: img.naturalHeight,
                boxElement: img,
            };
        }
        const boxElement = frame.querySelector(".inline-svg");
        const dims = dimsOf(index);
        const svg = result.images[index]?.svg;
        if (!boxElement || !dims || !svg) return null;

        const raster = new Image();
        await new Promise((resolve, reject) => {
            raster.onload = resolve;
            raster.onerror = () => reject(new Error("could not render the svg"));
            raster.src = svgUrl(svg);
        });
        // Some engines report no intrinsic size for an SVG; the prepared size
        // is what the picture is laid out at anyway.
        return {
            drawable: raster,
            naturalWidth: raster.naturalWidth || dims.width,
            naturalHeight: raster.naturalHeight || dims.height,
            boxElement,
        };
    }

    // Zoomed: draw exactly what the frame is showing, the part of the picture
    // that is inside the frame right now, at screen size (times the display's
    // pixel ratio). It paints whichever picture is on screen, so with z held
    // it is the original, framed identically to the output.
    // Not zoomed there is no "view" to speak of: the whole picture at its own
    // resolution.
    function renderView(index, source, zoomed) {
        const { drawable, naturalWidth, naturalHeight, boxElement } = source;
        const canvas = document.createElement("canvas");

        if (!zoomed) {
            canvas.width = naturalWidth;
            canvas.height = naturalHeight;
            canvas
                .getContext("2d")
                .drawImage(drawable, 0, 0, naturalWidth, naturalHeight);
            return canvas;
        }

        const frame = shotViews[index];
        const view = frame.getBoundingClientRect();
        const box = boxElement.getBoundingClientRect();
        const left = Math.max(box.left, view.left);
        const top = Math.max(box.top, view.top);
        // clientWidth/Height leave out the scrollbars.
        const right = Math.min(box.right, view.left + frame.clientWidth);
        const bottom = Math.min(box.bottom, view.top + frame.clientHeight);
        if (right <= left || bottom <= top) return null;

        const scaleX = naturalWidth / box.width;
        const scaleY = naturalHeight / box.height;
        const ratio = window.devicePixelRatio || 1;

        canvas.width = Math.round((right - left) * ratio);
        canvas.height = Math.round((bottom - top) * ratio);
        canvas.getContext("2d").drawImage(
            drawable,
            (left - box.left) * scaleX,
            (top - box.top) * scaleY,
            (right - left) * scaleX,
            (bottom - top) * scaleY,
            0,
            0,
            canvas.width,
            canvas.height,
        );
        return canvas;
    }

    // Encode a canvas as a PNG and put it on the clipboard, then report the
    // copy. Shared by the zoomed-view copy and the original-size copy.
    async function writeCanvasToClipboard(index, canvas, note) {
        // The async clipboard only exists on https or localhost.
        if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
            throw new Error("clipboard needs https or localhost");
        }
        const blob = await new Promise((resolve, reject) =>
            canvas.toBlob(
                (b) => (b ? resolve(b) : reject(new Error("encode failed"))),
                "image/png",
            ),
        );
        await navigator.clipboard.write([
            new ClipboardItem({ "image/png": blob }),
        ]);
        showCopyNote(index, note);
    }

    async function copyView(index) {
        try {
            const source = await drawSource(index);
            const canvas = source
                ? renderView(index, source, zoom[index] != null)
                : null;
            if (!canvas) throw new Error("nothing to copy");
            await writeCanvasToClipboard(index, canvas, "copied view");
        } catch (error) {
            showCopyNote(index, `copy failed: ${error.message}`);
        }
    }

    function loadImage(dataUrl) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = () => reject(new Error("could not decode the image"));
            img.src = dataUrl;
        });
    }

    // The size the upscaled image is resized back to: the probed source size
    // when known, otherwise the output divided by the scale factor (the
    // backend crops its output to exactly factor × the input, so the two
    // agree whenever both are known). Null when neither is available.
    function originalSizeTarget(naturalWidth, naturalHeight) {
        if (sourceDimensions) return sourceDimensions;
        const factor = result?.upscaleFactor;
        if (!factor || factor <= 1 || !naturalWidth || !naturalHeight) return null;
        return {
            width: Math.max(1, Math.round(naturalWidth / factor)),
            height: Math.max(1, Math.round(naturalHeight / factor)),
        };
    }

    // Copy the whole upscaled image (never the zoomed or compared view)
    // downscaled back to the original resolution, so added detail survives
    // at the size the picture was made at.
    async function copyAtOriginalSize(index) {
        try {
            const img = result.images[index];
            if (!img?.b64_json) throw new Error("nothing to copy");
            const drawable = await loadImage(imageUrl(img));
            const target = originalSizeTarget(
                drawable.naturalWidth,
                drawable.naturalHeight,
            );
            if (!target) throw new Error("original size unknown");
            // Stepwise (halving) rescale: a single 4× drawImage aliases;
            // see lib/resize.js.
            const canvas = rescaleDrawable(
                drawable,
                drawable.naturalWidth,
                drawable.naturalHeight,
                target.width,
                target.height,
            );
            await writeCanvasToClipboard(
                index,
                canvas,
                `copied at ${target.width}×${target.height}`,
            );
        } catch (error) {
            showCopyNote(index, `copy failed: ${error.message}`);
        }
    }

    // The Shift+Z view: the same stepwise rescale copyAtOriginalSize makes,
    // as a data URL to swap into the <img> instead of putting on the
    // clipboard. Cached per image; a new result clears the cache, and a
    // stale generation for a replaced result is dropped.
    async function generateRescaled(index) {
        if (rescaledUrls[index] || rescaledInFlight[index]) return;
        const snapshot = result;
        const img = snapshot?.images[index];
        if (!img?.b64_json) return;
        rescaledInFlight[index] = true;
        try {
            const drawable = await loadImage(imageUrl(img));
            const target = originalSizeTarget(
                drawable.naturalWidth,
                drawable.naturalHeight,
            );
            if (!target || result !== snapshot) return;
            const canvas = rescaleDrawable(
                drawable,
                drawable.naturalWidth,
                drawable.naturalHeight,
                target.width,
                target.height,
            );
            rescaledUrls[index] = canvas.toDataURL("image/png");
        } catch {
            // Keep showing the output; the next Shift+Z retries.
        } finally {
            delete rescaledInFlight[index];
        }
    }

    function ensureRescaled() {
        for (let i = 0; i < (result?.images.length ?? 0); i++) {
            generateRescaled(i);
        }
    }

    // Ctrl+C belongs to us only while a picture is zoomed and the user isn't
    // copying something else (selected text, a field's contents).
    function handleCopyKey(event) {
        if (!(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey) {
            return false;
        }
        if (event.key.toLowerCase() !== "c") return false;
        const index = copyIndex();
        if (index === null) return false;
        if (window.getSelection()?.toString()) return false;
        if (
            event.target instanceof Element &&
            event.target.closest("input, textarea, select, [contenteditable]")
        ) {
            return false;
        }
        event.preventDefault();
        copyView(index);
        return true;
    }

    function handleKeyDown(event) {
        // While the prompt dialog is up it owns the keyboard: Escape closes
        // it and nothing else reaches the zoom tools behind it.
        if (promptModal) {
            if (event.key === "Escape") promptModal = false;
            return;
        }
        altHeld = event.altKey;
        if (handleCopyKey(event)) return;

        if (event.code === "Space" && spaceIsOurs(event)) {
            if (event.ctrlKey) {
                // Magnifier: click to zoom in, with Alt to zoom out.
                event.preventDefault();
                zoomArmed = true;
                return;
            }
            if (!event.metaKey && !event.altKey) {
                // Hand: drag a zoomed picture around. Swallow the key so the
                // page doesn't scroll, whether or not anything is zoomed yet.
                event.preventDefault();
                spaceHeld = true;
                return;
            }
        }

        if (event.target instanceof HTMLTextAreaElement) return;
        if (event.ctrlKey || event.metaKey || event.altKey) return;

        if (event.key.toLowerCase() === "z") {
            if (event.shiftKey) {
                if (!showOriginalSizeCopy) return;
                event.preventDefault();
                if (!showingRescaled) {
                    showingRescaled = true;
                    comparing = false;
                    ensureRescaled();
                }
                return;
            }
            if (sourceImage) {
                event.preventDefault();
                comparing = true;
                showingRescaled = false;
            }
        }
    }

    function handlePromptKeydown(event) {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        promptModal = true;
    }

    function handleKeyUp(event) {
        altHeld = event.altKey;
        if (event.code === "Space") {
            zoomArmed = false;
            spaceHeld = false;
        }
        if (event.key === "Control") zoomArmed = false;
        if (event.key.toLowerCase() === "z") {
            comparing = false;
            showingRescaled = false;
        }
    }

    function releaseKeys() {
        comparing = false;
        showingRescaled = false;
        zoomArmed = false;
        spaceHeld = false;
        altHeld = false;
        panning = null;
    }

    // The scale at which image `index` exactly fits its frame. Measured from
    // the viewport wrapper rather than the <img>, because a zoomed <img> is
    // no longer the size of the frame.
    function fitScale(index, viewport) {
        const dims = dimsOf(index);
        if (!dims || !viewport) return 0;
        return Math.min(
            viewport.offsetWidth / dims.width,
            viewport.offsetHeight / dims.height,
        );
    }

    // Drag-to-pan while Space is held over a zoomed picture.
    function handlePointerDown(index, event) {
        if (!spaceHeld || zoom[index] == null) return;
        const viewport = event.currentTarget.parentElement;
        event.currentTarget.setPointerCapture?.(event.pointerId);
        panning = {
            index,
            x: event.clientX,
            y: event.clientY,
            left: viewport.scrollLeft,
            top: viewport.scrollTop,
        };
    }

    function handlePointerMove(event) {
        if (!panning) return;
        const viewport = event.currentTarget.parentElement;
        viewport.scrollLeft = panning.left - (event.clientX - panning.x);
        viewport.scrollTop = panning.top - (event.clientY - panning.y);
    }

    function handlePointerUp() {
        panning = null;
    }

    // With Ctrl+Space held, a click zooms in a step and an Alt-click zooms
    // out; zooming out far enough lands back on fit. The point under the
    // pointer stays under the pointer.
    async function handleZoomClick(index, event) {
        if (!zoomArmed || comparing || showingRescaled) return;
        const img = event.currentTarget;
        const viewport = img.parentElement;
        const dims = dimsOf(index);
        const fit = fitScale(index, viewport);
        if (!dims || !(fit > 0)) return;

        const before = zoom[index] ?? fit;
        const next = stepZoom(
            zoom[index] ?? null,
            fit,
            event.altKey ? "out" : "in",
        );
        if (next === (zoom[index] ?? null)) return;

        // Where the pointer sits on the picture itself, as a fraction. A
        // fitted picture is letterboxed inside its <img> box, so find the
        // picture's own edges first.
        const rect = img.getBoundingClientRect();
        const shownWidth = dims.width * before;
        const shownHeight = dims.height * before;
        const left = rect.left + (rect.width - shownWidth) / 2;
        const top = rect.top + (rect.height - shownHeight) / 2;
        const fx = Math.min(Math.max((event.clientX - left) / shownWidth, 0), 1);
        const fy = Math.min(Math.max((event.clientY - top) / shownHeight, 0), 1);

        const view = viewport.getBoundingClientRect();
        const pointerX = event.clientX - view.left;
        const pointerY = event.clientY - view.top;

        if (next === null) {
            delete zoom[index];
        } else {
            zoom[index] = next;
            lastZoomed = index;
        }
        await tick();

        if (next !== null) {
            viewport.scrollLeft = fx * dims.width * next - pointerX;
            viewport.scrollTop = fy * dims.height * next - pointerY;
        }
    }

    // Both the output and the original are drawn at the output's zoomed size,
    // so holding z flips between them at identical framing and scroll.
    function zoomStyle(index) {
        const level = zoom[index];
        const dims = dimsOf(index);
        if (level == null || !dims) return undefined;
        return `width: ${dims.width * level}px; max-width: none; height: auto; flex: none;`;
    }

    // Generated images are PNGs; a picture viewed from the media bin carries
    // whatever type it was added as.
    function imageUrl(img) {
        return `data:${img.mime ?? "image/png"};base64,${img.b64_json}`;
    }

    function svgUrl(svg) {
        return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
    }

    function imageExtension(img) {
        const subtype = (img.mime ?? "image/png").split("/")[1] ?? "png";
        return subtype === "jpeg" ? "jpg" : subtype.split("+")[0];
    }

    function saveSourceDimensions(event) {
        sourceDimensions = {
            width: event.currentTarget.naturalWidth,
            height: event.currentTarget.naturalHeight,
        };
    }

    // The picture's own size: known up front for an inline svg, otherwise
    // read from the <img> once it has loaded.
    function dimsOf(index) {
        const inline = prepared[index];
        if (inline) return { width: inline.width, height: inline.height };
        return outputDimensions[index];
    }

    function saveOutputDimensions(index, event) {
        outputDimensions[index] = {
            width: event.currentTarget.naturalWidth,
            height: event.currentTarget.naturalHeight,
        };
    }

    function comparisonStyle(index) {
        const output = dimsOf(index);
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
    onblur={releaseKeys}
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
        {#if isVector}
            <span
                >SVG · {result.images[0].width}×{result.images[0]
                    .height}{result.temperature !== undefined
                    ? ` · temperature ${result.temperature}`
                    : ""}</span
            >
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
            {@const inline = prepared[i]}
            <figure class="shot">
                <div
                    class="shot-view"
                    class:zoomed={zoom[i] != null}
                    bind:this={shotViews[i]}
                >
                    <!-- Zoom and pan are pointer conveniences gated on held
                         keys; the picture itself is not a control. -->
                    {#if inline && !(comparing && sourceImage) && !showingRescaled}
                        <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
                        <div
                            class="inline-svg"
                            class:zoomed={zoom[i] != null}
                            class:zoom-in={zoomArmed && !altHeld}
                            class:zoom-out={zoomArmed && altHeld}
                            class:pan={!zoomArmed && spaceHeld && zoom[i] != null}
                            class:panning={panning?.index === i}
                            role="img"
                            aria-label={result.prompt || result.model}
                            style={zoomStyle(i)}
                            onpointerdown={(event) => handlePointerDown(i, event)}
                            onpointermove={handlePointerMove}
                            onpointerup={handlePointerUp}
                            onpointercancel={handlePointerUp}
                            onclick={(event) => handleZoomClick(i, event)}
                        >
                            {@html inline.markup}
                        </div>
                    {:else}
                    <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
                    <img
                        draggable="false"
                        class:zoom-in={zoomArmed && !altHeld}
                        class:zoom-out={zoomArmed && altHeld}
                        class:pan={!zoomArmed && spaceHeld && zoom[i] != null}
                        class:panning={panning?.index === i}
                        src={comparing && sourceImage
                            ? sourceImage
                            : showingRescaled && rescaledUrls[i]
                                ? rescaledUrls[i]
                                : imageUrl(img)}
                        alt={comparing
                            ? "Original input image"
                            : showingRescaled
                                ? "Upscaled image resized back to original size"
                                : result.prompt || result.model}
                        style={zoomStyle(i) ??
                            (comparing || showingRescaled
                                ? comparisonStyle(i)
                                : undefined)}
                        onpointerdown={(event) => handlePointerDown(i, event)}
                        onpointermove={handlePointerMove}
                        onpointerup={handlePointerUp}
                        onpointercancel={handlePointerUp}
                        onclick={(event) => handleZoomClick(i, event)}
                        onload={(event) => {
                            // The rescaled view's natural size is the target,
                            // not the output's: leave outputDimensions alone.
                            if (comparing) {
                                saveSourceDimensions(event);
                            } else if (!showingRescaled) {
                                saveOutputDimensions(i, event);
                            }
                        }}
                    />
                    {/if}
                </div>
                <figcaption class="mono">
                    {#if comparing}
                        <span class="comparison-label"
                            >original · release z</span
                        >
                    {:else if showingRescaled}
                        <span class="comparison-label"
                            >rescaled to original size · release shift+z</span
                        >
                    {:else if zoom[i] != null}
                        <span class="zoom-label">{zoomLabel(zoom[i])}</span>
                    {:else if img.revised_prompt}
                        <span
                            class="revised"
                            title={img.revised_prompt}>revised</span
                        >
                    {/if}
                    <span class="caption-actions">
                        {#if copyNote?.index === i}
                            <span class="copy-note">{copyNote.text}</span>
                        {/if}
                        <button
                            type="button"
                            class="dl"
                            title={zoom[i] != null
                                ? "copy the zoomed view to the clipboard (ctrl+c)"
                                : "copy the image to the clipboard"}
                            onclick={(event) => {
                                // Leave focus free for the space/arrow keys.
                                event.currentTarget.blur();
                                copyView(i);
                            }}
                        >
                            copy
                        </button>
                        {#if showOriginalSizeCopy}
                            <button
                                type="button"
                                class="dl"
                                title={sourceDimensions
                                    ? `copy the upscaled image resized back to ${sourceDimensions.width}×${sourceDimensions.height}`
                                    : "copy the upscaled image resized back to its original size"}
                                onclick={(event) => {
                                    event.currentTarget.blur();
                                    copyAtOriginalSize(i);
                                }}
                            >
                                copy original size
                            </button>
                        {/if}
                        {#if img.svg}
                            <a
                                class="dl"
                                href={svgUrl(img.svg)}
                                download="ircawp-{result.created}-{i + 1}.svg"
                            >
                                download svg
                            </a>
                        {/if}
                        <a
                            class="dl"
                            href={imageUrl(img)}
                            download="ircawp-{result.created}-{i + 1}.{imageExtension(img)}"
                        >
                            download
                        </a>
                    </span>
                </figcaption>
            </figure>
        {/each}
    </div>
    {/if}

    {#if !isVideo && !isAudio}
        <p class="comparison-hint mono">
            ctrl+space click to zoom · +alt to zoom out · space drag to pan · ctrl+c copy zoomed view{#if sourceImage}
                · hold z to compare original{/if}{#if showOriginalSizeCopy}
                · hold shift+z to compare the 1× rescale{/if}
        </p>
    {/if}

    {#if !isUpscale && result.prompt}
        <p
            class="prompt-line"
            class:truncated={promptOverflows}
            bind:this={promptEl}
            role="button"
            tabindex="0"
            title="click to read the full prompt"
            onclick={() => (promptModal = true)}
            onkeydown={handlePromptKeydown}
        >“{result.prompt}”</p>
    {/if}

    {#if promptModal && result?.prompt}
        <div
            class="modal-backdrop"
            role="presentation"
            onclick={(e) => {
                if (e.currentTarget === e.target) promptModal = false;
            }}
        >
            <div
                class="prompt-dialog"
                role="dialog"
                aria-modal="true"
                aria-labelledby="prompt-dialog-title"
            >
                <div class="dialog-head">
                    <h2 id="prompt-dialog-title">prompt</h2>
                    <button
                        type="button"
                        class="dialog-close"
                        aria-label="Close prompt"
                        onclick={() => (promptModal = false)}>close</button
                    >
                </div>
                <p class="prompt-full">“{result.prompt}”</p>
            </div>
        </div>
    {/if}
{/if}

<style>
    /* The inline <svg> of a vectorized result stands in for the <img>: the
       wrapper takes the <img>'s place in the frame (see ".shot img" in
       style.css) and the svg fills it, letterboxed like object-fit: contain. */
    .inline-svg {
        display: flex;
        flex-direction: column;
        width: 100%;
        max-width: 100%;
        margin: 0 auto;
        flex: 1;
        min-height: 0;
    }

    .inline-svg :global(svg) {
        display: block;
        width: 100%;
        height: 100%;
        min-height: 0;
    }

    /* Zoomed: the wrapper gets an explicit pixel width (inline style), the
       frame scrolls, and the svg's height follows its aspect ratio. */
    .inline-svg.zoomed {
        margin: auto;
    }

    .inline-svg.zoomed :global(svg) {
        height: auto;
    }

    .inline-svg.zoom-in {
        cursor: zoom-in;
    }

    .inline-svg.zoom-out {
        cursor: zoom-out;
    }

    .inline-svg.pan {
        cursor: grab;
    }

    .inline-svg.panning {
        cursor: grabbing;
    }
</style>

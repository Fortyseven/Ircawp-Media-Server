<script>
    // Region-crop dialog for a staged image. Drag a selection over the
    // image, then Apply to commit it as a normalized {x, y, w, h}
    // rectangle (0..1 image coordinates); Cancel discards it. A plain
    // click selects the whole image, which applied is a reset to full.
    let { src, crop = null, onclose, onapply } = $props();

    let stageEl;
    let sel = $state(crop ? { ...crop } : null); // committed selection; null = whole image
    let dragRect = $state(null); // rectangle being drawn
    let dragStart = null; // normalized pointer position at pointerdown
    let natural = $state(null); // { width, height } in source pixels

    function clamp01(value) {
        return Math.min(1, Math.max(0, value));
    }

    // Probe the source size for the pixel readout; the browser cache
    // already holds the thumbnail, so this is usually a cache hit.
    $effect(() => {
        let stale = false;
        const probe = new Image();
        probe.onload = () => {
            if (!stale) {
                natural = { width: probe.naturalWidth, height: probe.naturalHeight };
            }
        };
        probe.src = src;
        return () => {
            stale = true;
        };
    });

    const shown = $derived(dragRect ?? sel);

    function normPoint(event) {
        const rect = stageEl.getBoundingClientRect();
        if (!rect.width || !rect.height) return { x: 0, y: 0 };
        return {
            x: clamp01((event.clientX - rect.left) / rect.width),
            y: clamp01((event.clientY - rect.top) / rect.height),
        };
    }

    function onPointerDown(event) {
        if (event.button !== 0) return;
        event.preventDefault();
        stageEl.setPointerCapture?.(event.pointerId);
        dragStart = normPoint(event);
        dragRect = { x: dragStart.x, y: dragStart.y, w: 0, h: 0 };
    }

    function onPointerMove(event) {
        if (!dragStart || !dragRect) return;
        const p = normPoint(event);
        dragRect = {
            x: Math.min(dragStart.x, p.x),
            y: Math.min(dragStart.y, p.y),
            w: Math.abs(p.x - dragStart.x),
            h: Math.abs(p.y - dragStart.y),
        };
    }

    function onPointerUp() {
        if (!dragRect) return;
        const rect = dragRect;
        dragRect = null;
        // A press that barely moved is a click: select the whole image.
        sel = rect.w < 0.005 || rect.h < 0.005 ? null : { ...rect };
    }

    // A (near-)whole-image selection means "no crop".
    const selectionIsCrop = $derived(!!shown && shown.w < 0.999 && shown.h < 0.999);

    const readout = $derived(
        natural
            ? selectionIsCrop
                ? `${Math.max(1, Math.round(natural.width * shown.w))}×${Math.max(
                      1,
                      Math.round(natural.height * shown.h),
                  )} of ${natural.width}×${natural.height}`
                : `${natural.width}×${natural.height} · whole image`
            : "",
    );

    function apply() {
        onapply(selectionIsCrop ? { ...shown } : null);
    }

    function handleKeydown(event) {
        if (event.key === "Escape") onclose?.();
    }
</script>

<svelte:window onkeydown={handleKeydown} />

<div
    class="modal-backdrop"
    role="presentation"
    onclick={(e) => {
        if (e.currentTarget === e.target) onclose?.();
    }}
>
    <div
        class="crop-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="crop-title"
    >
        <div class="dialog-head">
            <h2 id="crop-title">crop image</h2>
            <span
                class="crop-readout mono"
                aria-live="polite"
                >{readout}</span
            >
        </div>

        <div class="crop-stage-wrap">
            <div
                class="crop-stage"
                role="application"
                aria-label="select the region to keep by dragging"
                bind:this={stageEl}
                onpointerdown={onPointerDown}
                onpointermove={onPointerMove}
                onpointerup={onPointerUp}
                onpointercancel={onPointerUp}
            >
                <img
                    {src}
                    alt="original"
                    draggable="false"
                />
                {#if shown}
                    <div
                        class="crop-rect"
                        style={`left: ${shown.x * 100}%; top: ${shown.y * 100}%; width: ${shown.w * 100}%; height: ${shown.h * 100}%;`}
                        aria-hidden="true"
                    ></div>
                {:else}
                    <div
                        class="crop-rect crop-rect-full"
                        aria-hidden="true"
                    ></div>
                {/if}
            </div>
        </div>

        <p class="crop-hint mono">
            drag to select a region · a plain click selects the whole image
        </p>

        <div class="dialog-actions">
            {#if crop}
                <button
                    type="button"
                    class="ghost"
                    onclick={() => onapply(null)}
                >
                    reset
                </button>
            {/if}
            <button
                type="button"
                class="ghost"
                onclick={() => onclose?.()}
            >
                cancel
            </button>
            <button
                type="button"
                class="cta"
                onclick={apply}
            >
                apply
            </button>
        </div>
    </div>
</div>

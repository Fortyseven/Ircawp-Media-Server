<script>
    import ImageSizeCaption from "./ImageSizeCaption.svelte";
    import CropDialog from "./CropDialog.svelte";
    import { entryKind, getEntry } from "../lib/media-bin.svelte.js";

    const BIN_TYPE = "application/x-ircawp-bin";

    // `images` holds pointers into the media bin ({ binId }), never copies.
    // An image may also carry a `crop` (normalized {x,y,w,h}); it is applied
    // at the API edge and dies with the item. `labels` names each position
    // (video: first / last frame); positions past the list read "unused".
    // `dropHint` overrides the empty-state text.
    let {
        images = $bindable([]),
        onbinids,
        labels = [],
        dropHint = undefined,
    } = $props();

    let dragging = $state(false);
    let draggedIndex = $state(null);
    // Index of the staged image being cropped, or null while closed.
    let cropTarget = $state(null);
    const cropState = $derived.by(() => {
        if (cropTarget === null || !images[cropTarget]) return null;
        const item = images[cropTarget];
        const entry = getEntry(item.binId);
        if (!entry || entryKind(entry) !== "image") return null;
        return { index: cropTarget, item, entry };
    });

    function isBinDrag(event) {
        return event.dataTransfer?.types?.includes(BIN_TYPE);
    }

    function readBinIds(dataTransfer) {
        try {
            const ids = JSON.parse(dataTransfer.getData(BIN_TYPE));
            return Array.isArray(ids) ? ids : [];
        } catch {
            return [];
        }
    }

    // A bin frame dropped onto this section adds its entries to the tray.
    function handleBinDrop(event) {
        event.preventDefault();
        event.stopPropagation();
        dragging = false;
        const ids = readBinIds(event.dataTransfer);
        if (ids.length) onbinids(ids);
    }

    function removeAt(i) {
        images = images.filter((_, j) => j !== i);
    }

    function moveImage(from, to) {
        if (from === null || from === to) return;
        const reordered = [...images];
        const [image] = reordered.splice(from, 1);
        reordered.splice(to, 0, image);
        images = reordered;
    }

    // Store (or clear) the crop on one tray item. The crop is staging
    // state, so it rides on the item and is gone when the item is removed.
    function setCropAt(index, crop) {
        images = images.map((img, j) =>
            j === index ? (crop ? { ...img, crop } : { binId: img.binId }) : img,
        );
    }
</script>

<div
    class="upload"
    class:dragging
    role="group"
    aria-label="Editing images"
    ondragover={(e) => {
        if (isBinDrag(e)) {
            e.preventDefault();
            dragging = true;
        }
    }}
    ondragleave={(e) => {
        // dragleave also fires when moving between children; only clear
        // when the pointer actually leaves the section.
        if (!e.currentTarget.contains(e.relatedTarget)) dragging = false;
    }}
    ondrop={(e) => {
        if (isBinDrag(e)) handleBinDrop(e);
    }}
>
    <div
        class="dropzone dropzone-hint"
        aria-hidden="true"
    >
        <span class="mono"
            >{dropHint ??
                (images.length
                    ? "drop more media here from the media bin"
                    : "drop media here from the media bin")}</span
        >
    </div>

    {#if images.length}
        <div
            class="thumbs"
            role="list"
        >
            {#each images as img, i}
                {@const entry = getEntry(img.binId)}
                {@const src = entry?.dataUrl ?? ""}
                {@const isImage = !!entry && entryKind(entry) === "image"}
                {@const crop = isImage ? (img.crop ?? null) : null}
                <div
                    class="thumb"
                    role="listitem"
                    draggable={true}
                    ondragstart={() => (draggedIndex = i)}
                    ondragend={() => (draggedIndex = null)}
                    ondragover={(event) => {
                        if (draggedIndex !== null) event.preventDefault();
                    }}
                    ondrop={(event) => {
                        if (isBinDrag(event)) {
                            handleBinDrop(event);
                            return;
                        }
                        event.preventDefault();
                        event.stopPropagation();
                        moveImage(draggedIndex, i);
                    }}
                >
                    {#if crop}
                        <!-- A cropped candidate shows the region that will
                             actually be sent, zoomed into the same tile. -->
                        <div
                            class="thumb-img"
                            role="img"
                            aria-label="cropped editing image {i + 1}"
                            style={`background-image: url('${src}'); background-size: ${(100 / crop.w).toFixed(3)}% ${(100 / crop.h).toFixed(3)}%; background-position: ${crop.w >= 1
                                ? 0
                                : (crop.x / (1 - crop.w)) * 100}% ${crop.h >= 1
                                  ? 0
                                  : (crop.y / (1 - crop.h)) * 100}%;`}
                        ></div>
                    {:else}
                        <img
                            {src}
                            alt="editing image {i + 1}"
                        />
                    {/if}
                    {#if labels.length}
                        <span
                            class="thumb-caption mono"
                            class:unused={i >= labels.length}
                            >{labels[i] ?? "unused"}</span
                        >
                    {/if}
                    <ImageSizeCaption {src} />
                    {#if isImage}
                        <button
                            type="button"
                            class="thumb-crop"
                            class:active={!!crop}
                            title={crop
                                ? "crop active — open to adjust or reset"
                                : "crop the region sent to the model"}
                            aria-label={crop
                                ? `re-crop image ${i + 1}`
                                : `crop image ${i + 1}`}
                            onclick={() => (cropTarget = i)}
                        >
                            ✂
                        </button>
                    {/if}
                    <button
                        type="button"
                        class="thumb-del"
                        onclick={() => removeAt(i)}
                        aria-label="remove image {i + 1}"
                    >
                        ×
                    </button>
                </div>
            {/each}
        </div>
    {/if}

    {#if cropState}
        <CropDialog
            src={cropState.entry.dataUrl}
            crop={cropState.item.crop ?? null}
            onclose={() => (cropTarget = null)}
            onapply={(crop) => {
                setCropAt(cropState.index, crop);
                cropTarget = null;
            }}
        />
    {/if}
</div>

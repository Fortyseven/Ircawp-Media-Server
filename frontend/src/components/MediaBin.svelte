<script>
    import MediaFrame from "./MediaFrame.svelte";
    import { extractImageFiles } from "../lib/clipboard-images.js";
    import { createSelection } from "../lib/selection.js";
    import {
        getEntries,
        getTrayIds,
        getInitError,
        retryInit,
        addFiles,
        entryKind,
        isAudioEntry,
        remove,
        removeMany,
        clear,
    } from "../lib/media-bin.svelte.js";

    let { onimportfromhistory, onview = null } = $props();

    const BIN_TYPE = "application/x-ircawp-bin";
    // Audio clips drag under their own type so the image drop targets (editing
    // tray, describe-from-image prompt) never see them.
    const BIN_AUDIO_TYPE = "application/x-ircawp-bin-audio";
    const HISTORY_TYPE = "application/x-ircawp-history";

    const entries = $derived(getEntries());
    const traySet = $derived(new Set(getTrayIds()));
    const initError = $derived(getInitError());

    const FILTERS = ["all", "image", "video", "audio"];
    let filter = $state("all");
    const counts = $derived({
        all: entries.length,
        image: entries.filter((e) => entryKind(e) === "image").length,
        video: entries.filter((e) => entryKind(e) === "video").length,
        audio: entries.filter((e) => entryKind(e) === "audio").length,
    });
    // A filter whose last entry was deleted falls back to showing everything.
    const activeFilter = $derived(counts[filter] > 0 ? filter : "all");
    const visible = $derived(
        activeFilter === "all"
            ? entries
            : entries.filter((e) => entryKind(e) === activeFilter),
    );
    // "clear" acts on what is shown, so clearing the audio view keeps the images.
    const clearable = $derived(
        visible.filter((e) => !traySet.has(e.id)),
    );

    function clearVisible() {
        const keep = new Set(traySet);
        for (const entry of entries) {
            if (!visible.includes(entry)) keep.add(entry.id);
        }
        clear(keep);
    }
    // Ctrl+click toggles entries, Ctrl+Shift+click selects a range, and the
    // header deletes the lot. Only what is shown and not in the editing queue
    // can be selected, so a bulk delete never removes something unseen or in
    // use. A plain click views an image and deselects.
    const selection = createSelection();
    const selectableIds = $derived(
        visible.filter((e) => !traySet.has(e.id)).map((e) => e.id),
    );

    $effect(() => selection.prune(selectableIds));

    function deleteSelected() {
        const ids = selection.ids;
        selection.clear();
        removeMany(ids);
    }

    let dragging = $state(false);

    let fileInput;

    function handlePaste(event) {
        const files = extractImageFiles(event.clipboardData);
        if (!files.length) return;
        event.preventDefault();
        addFiles(files);
    }

    // dragover can't read payloads, only their types.
    function isRelevantDrag(event) {
        const types = event.dataTransfer?.types;
        if (!types) return false;
        return types.includes(HISTORY_TYPE) || types.includes("Files");
    }

    function handleDrop(event) {
        event.preventDefault();
        dragging = false;
        const historyId = event.dataTransfer.getData(HISTORY_TYPE);
        if (historyId) {
            onimportfromhistory(historyId);
            return;
        }
        if (event.dataTransfer.files?.length) {
            addFiles(event.dataTransfer.files);
        }
    }

    function handleBrowse() {
        addFiles(fileInput.files);
        fileInput.value = "";
    }
</script>

<svelte:window
    onpaste={handlePaste}
    onkeydown={(e) => {
        if (e.key === "Escape" && selection.size) selection.clear();
    }}
/>

<section
    class="media-bin panel"
    class:dragging
    ondragover={(e) => {
        if (isRelevantDrag(e)) {
            e.preventDefault();
            dragging = true;
        }
    }}
    ondragleave={(e) => {
        // dragleave also fires when moving between children; only clear
        // when the pointer actually leaves the section.
        if (!e.currentTarget.contains(e.relatedTarget)) dragging = false;
    }}
    ondrop={handleDrop}
>
    <div class="media-bin-head">
        <div class="media-bin-title">
            <h2 class="mono">
                media bin · {activeFilter === "all"
                    ? entries.length
                    : `${visible.length} of ${entries.length}`}
            </h2>
            {#if entries.length}
                <div
                    class="bin-filters"
                    role="group"
                    aria-label="Filter media"
                >
                    {#each FILTERS as kind}
                        <button
                            type="button"
                            class="bin-filter mono"
                            class:active={activeFilter === kind}
                            aria-pressed={activeFilter === kind}
                            disabled={counts[kind] === 0}
                            title={counts[kind] === 0
                                ? `no ${kind} in the bin`
                                : `${counts[kind]} ${kind}`}
                            onclick={() => (filter = kind)}
                        >
                            {kind}
                        </button>
                    {/each}
                </div>
            {/if}
        </div>
        {#if entries.length}
            <div class="media-bin-actions">
                {#if selection.size}
                    <button
                        type="button"
                        class="ghost mono"
                        onclick={() => selection.clear()}
                    >
                        deselect
                    </button>
                    <button
                        type="button"
                        class="ghost bulk-delete mono"
                        onclick={deleteSelected}
                    >
                        delete {selection.size}
                    </button>
                {/if}
                <button
                    type="button"
                    class="ghost mono"
                    onclick={() => fileInput.click()}
                >
                    add media
                </button>
                <button
                    type="button"
                    class="ghost mono"
                    disabled={clearable.length === 0}
                    title={traySet.size
                        ? "clears everything shown except images in the editing queue"
                        : undefined}
                    onclick={clearVisible}
                >
                    clear {activeFilter}
                </button>
            </div>
        {/if}
    </div>

    {#if entries.length}
        <div class="bin-grid">
            {#each visible as entry (entry.id)}
                {@const audio = isAudioEntry(entry)}
                <MediaFrame
                    src={audio ? undefined : entry.dataUrl}
                    audioSrc={audio ? entry.dataUrl : null}
                    audioMark={audio}
                    label={audio
                        ? (entry.name ?? "voice clip")
                        : entry.mime.split("/").pop()}
                    showLabel={audio}
                    title={audio
                        ? "drag onto the voice field to speak in this voice"
                        : "drag into editing images, or onto the prompt to describe it"}
                    draggable
                    selected={selection.has(entry.id)}
                    onselect={(e) => selection.pick(e, entry.id, selectableIds)}
                    onview={audio || !onview
                        ? null
                        : () => {
                              selection.clear();
                              onview(entry);
                          }}
                    ondragstart={(e) => {
                        e.dataTransfer.setData(
                            audio ? BIN_AUDIO_TYPE : BIN_TYPE,
                            JSON.stringify([entry.id]),
                        );
                        e.dataTransfer.effectAllowed = "copy";
                    }}
                    badge={traySet.has(entry.id) ? "in queue" : null}
                    deleteDisabled={traySet.has(entry.id)}
                    deleteTitle={traySet.has(entry.id)
                        ? "in use — remove from editing images first"
                        : undefined}
                    ondelete={() => remove(entry.id)}
                />
            {/each}
        </div>
    {:else if initError}
        <div class="bin-error">
            <p class="mono error-note">{initError}</p>
            <button
                type="button"
                class="ghost mono"
                onclick={() => retryInit()}
            >
                retry
            </button>
        </div>
    {:else}
        <button
            type="button"
            class="dropzone"
            onclick={() => fileInput.click()}
        >
            <span class="mono">drop or paste media, or browse</span>
        </button>
    {/if}

    <input
        bind:this={fileInput}
        type="file"
        accept="image/*,audio/*"
        multiple
        hidden
        onchange={handleBrowse}
    />
</section>

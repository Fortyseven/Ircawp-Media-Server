<script>
    import MediaFrame from "./MediaFrame.svelte";
    import KindFilter from "./KindFilter.svelte";
    import { POSTER_PLACEHOLDER } from "../lib/video.js";
    import { AUDIO_PLACEHOLDER } from "../lib/audio-options.js";
    import { createSelection } from "../lib/selection.js";

    const HISTORY_TYPE = "application/x-ircawp-history";

    let {
        items = [],
        activeId = null,
        onview,
        ondelete,
        ondeletemany,
        onclear,
        onuseprompt,
        onusenegative,
        onuseseed,
        oncopytobin,
    } = $props();

    // Menu is fixed-positioned at the section level so the frame's and
    // filmstrip's overflow clipping can't cut it off.
    let openMenuId = $state(null);
    let menuPos = $state({ top: 0, left: 0 });
    const openItem = $derived(items.find((i) => i.id === openMenuId) ?? null);

    // Upscales and vectorizations transform an image; there is no prompt to
    // show, reuse or seed.
    const hasNoPrompt = (item) =>
        item.kind === "upscale" || item.kind === "vector";

    function itemTooltip(item) {
        const lines = hasNoPrompt(item) ? [] : [item.prompt];
        if (item.negativePrompt) lines.push(`Negative: ${item.negativePrompt}`);
        if (item.trueCfgScale != null) lines.push(`CFG: ${item.trueCfgScale}`);
        if (item.seed != null) lines.push(`Seed: ${item.seed}`);
        if (item.scheduler) lines.push(`Scheduler: ${item.scheduler}`);
        if (item.kind === "audio") {
            if (item.voice) lines.push(`Voice: ${item.voice}`);
            if (item.speed != null && item.speed !== 1)
                lines.push(`Speed: ${item.speed}×`);
        }
        if (item.kind === "upscale") {
            lines.push(`Upscale ×${item.upscaleFactor}, creativity ${item.creativity}`);
        }
        if (item.kind === "vector") {
            lines.push("Vectorize");
            if (item.temperature !== undefined)
                lines.push(`temperature ${item.temperature}`);
        }
        if (item.kind === "video") {
            if (item.seconds) lines.push(`Length: ${item.seconds} s`);
            if (item.size) lines.push(`Size: ${item.size}`);
            if (item.video?.expired) lines.push("(video file no longer stored)");
        }
        return lines.join("\n");
    }

    function frameSource(item) {
        if (item.kind === "audio") return AUDIO_PLACEHOLDER;
        if (item.kind === "video") return item.poster ?? POSTER_PLACEHOLDER;
        return `data:image/png;base64,${item.images[0]?.b64_json}`;
    }

    function frameLabel(item) {
        if (item.kind === "audio") {
            return item.voice ? `${item.model} · ${item.voice}` : item.model;
        }
        if (item.kind === "video") {
            return item.seconds ? `${item.model} · ${item.seconds} s` : item.model;
        }
        if (item.kind === "upscale") return `${item.model} · ×${item.upscaleFactor}`;
        if (item.kind === "vector") return `${item.model} · SVG`;
        return item.model + (item.images.length > 1 ? ` ×${item.images.length}` : "");
    }

    // Same all / image / video / audio filter as the media bin. Upscales are
    // pictures. Filtering only changes what is shown; arrows, selection and
    // "clear" all act on the shown entries.
    const FILTERS = ["all", "image", "video", "audio"];
    const kindOf = (item) =>
        item.kind === "video" || item.kind === "audio" ? item.kind : "image";
    let filter = $state("all");
    const counts = $derived({
        all: items.length,
        image: items.filter((i) => kindOf(i) === "image").length,
        video: items.filter((i) => kindOf(i) === "video").length,
        audio: items.filter((i) => kindOf(i) === "audio").length,
    });
    // A filter whose last entry was deleted falls back to showing everything.
    const activeFilter = $derived(counts[filter] > 0 ? filter : "all");
    const visible = $derived(
        activeFilter === "all"
            ? items
            : items.filter((i) => kindOf(i) === activeFilter),
    );

    // Ctrl+click toggles frames, Ctrl+Shift+click selects a range, and the
    // header offers to delete the lot. A plain click views and deselects.
    const selection = createSelection();
    const itemIds = $derived(visible.map((i) => i.id));

    $effect(() => selection.prune(itemIds));

    // "clear" acts on what is shown: everything, or just the filtered kind.
    async function clearVisible() {
        if (activeFilter === "all") {
            onclear();
            return;
        }
        selection.clear();
        await ondeletemany(visible.map((i) => i.id));
    }

    async function deleteSelected() {
        const ids = selection.ids;
        selection.clear();
        await ondeletemany(ids);
    }

    // Arrow keys step through history and view each entry, from anywhere that
    // isn't using the arrows itself (a text field, a select, a media player's
    // seek bar). Up/Left is the previous entry in the strip, Down/Right the
    // next; the strip is a column on desktop and a row on narrow screens, so
    // all four work. With nothing from history on screen yet, any arrow lands
    // on the first entry.
    const ARROW_STEP = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1 };

    function handleArrowKey(event) {
        const step = ARROW_STEP[event.key];
        if (!step || !visible.length) return;
        if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
        if (
            event.target instanceof Element &&
            event.target.closest(
                "input, textarea, select, video, audio, [contenteditable]",
            )
        ) {
            return;
        }

        const current = visible.findIndex((i) => i.id === activeId);
        const next =
            current === -1
                ? 0
                : Math.min(Math.max(current + step, 0), visible.length - 1);

        event.preventDefault();
        if (next === current) return;
        selection.clear();
        closeMenu();
        onview(visible[next]);
    }

    // Keep the viewed entry on screen as the arrows walk through a strip that
    // scrolls.
    let filmstrip = $state(null);

    $effect(() => {
        activeId;
        filmstrip?.querySelector(".frame.active")?.scrollIntoView?.({
            block: "nearest",
            inline: "nearest",
        });
    });

    function toggleMenu(id, e) {
        if (openMenuId === id) {
            openMenuId = null;
            return;
        }
        const r = e.currentTarget.getBoundingClientRect();
        menuPos = { top: r.bottom + 4, left: r.left };
        openMenuId = id;
    }

    function closeMenu() {
        openMenuId = null;
    }
</script>

<svelte:window
    onclick={closeMenu}
    onkeydown={(e) => {
        if (e.key === "Escape" && selection.size) selection.clear();
        handleArrowKey(e);
    }}
/>

{#if items.length}
    <section class="history">
        <div class="history-head">
            <div class="history-title">
                <h2 class="mono">
                    history · {activeFilter === "all"
                        ? items.length
                        : `${visible.length} of ${items.length}`}
                </h2>
                <KindFilter
                    kinds={FILTERS}
                    {counts}
                    active={activeFilter}
                    label="history"
                    onselect={(kind) => (filter = kind)}
                />
            </div>
            <div class="head-actions">
                {#if selection.size}
                    <button
                        class="ghost mono"
                        onclick={() => selection.clear()}
                        >deselect</button
                    >
                    <button
                        class="ghost bulk-delete mono"
                        onclick={deleteSelected}
                        >delete {selection.size}</button
                    >
                {/if}
                <button
                    class="ghost mono"
                    onclick={clearVisible}>clear {activeFilter}</button
                >
            </div>
        </div>

        <div
            class="filmstrip"
            bind:this={filmstrip}
            onscroll={closeMenu}
        >
            <div class="strip-track">
                {#each visible as item (item.id)}
                    <MediaFrame
                        src={frameSource(item)}
                        label={frameLabel(item)}
                        alt={item.prompt}
                        showDimensions={kindOf(item) === "image"}
                        title={itemTooltip(item)}
                        active={item.id === activeId}
                        selected={selection.has(item.id)}
                        onselect={(e) => selection.pick(e, item.id, itemIds)}
                        video={item.kind === "video"}
                        audioMark={item.kind === "audio"}
                        badge={item.kind === "video" && item.video?.expired
                            ? "expired"
                            : null}
                        draggable
                        ondragstart={(e) => {
                            e.dataTransfer.setData(
                                HISTORY_TYPE,
                                String(item.id),
                            );
                            e.dataTransfer.effectAllowed = "copy";
                        }}
                        onview={() => {
                            selection.clear();
                            onview(item);
                        }}
                        ondelete={() => ondelete(item.id)}
                    >
                        <div class="frame-menu">
                            <button
                                type="button"
                                class="frame-useprompt"
                                aria-label="prompt options"
                                aria-haspopup="true"
                                aria-expanded={openMenuId === item.id}
                                class:open={openMenuId === item.id}
                                title="prompt options"
                                onclick={(e) => {
                                    e.stopPropagation();
                                    toggleMenu(item.id, e);
                                }}
                            >
                                ⎘
                            </button>
                        </div>
                    </MediaFrame>
                {/each}
            </div>
        </div>

        {#if openItem}
            <div
                class="frame-menu-list"
                role="menu"
                style:top="{menuPos.top}px"
                style:left="{menuPos.left}px"
            >
                {#if !hasNoPrompt(openItem)}
                <button
                    type="button"
                    role="menuitem"
                    onclick={(e) => {
                        e.stopPropagation();
                        onuseprompt(openItem.prompt);
                        closeMenu();
                    }}
                >
                    use prompt
                </button>
                {/if}
                {#if openItem.negativePrompt}
                    <button
                        type="button"
                        role="menuitem"
                        title={openItem.negativePrompt}
                        onclick={(e) => {
                            e.stopPropagation();
                            onusenegative(openItem.negativePrompt);
                            closeMenu();
                        }}
                    >
                        use negative prompt
                    </button>
                {/if}
                {#if !hasNoPrompt(openItem)}
                <button
                    type="button"
                    role="menuitem"
                    disabled={openItem.seed == null || openItem.seed === ""}
                    title={openItem.seed == null || openItem.seed === ""
                        ? "This generation used a random seed"
                        : `Seed: ${openItem.seed}`}
                    onclick={(e) => {
                        e.stopPropagation();
                        onuseseed(openItem.seed);
                        closeMenu();
                    }}
                >
                    use seed
                </button>
                {/if}
                {#if openItem.kind !== "video" && (openItem.kind !== "audio" || openItem.audio?.blob)}
                    <button
                        type="button"
                        role="menuitem"
                        title={openItem.kind === "audio"
                            ? "Import a copy of this clip into the media bin (usable as a voice sample)"
                            : "Import a copy of this image into the media bin"}
                        onclick={(e) => {
                            e.stopPropagation();
                            oncopytobin(openItem);
                            closeMenu();
                        }}
                    >
                        copy to media bin
                    </button>
                {/if}
            </div>
        {/if}
    </section>
{/if}

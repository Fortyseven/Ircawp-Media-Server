<script>
    import MediaFrame from "./MediaFrame.svelte";
    import { POSTER_PLACEHOLDER } from "../lib/video.js";
    import { AUDIO_PLACEHOLDER } from "../lib/audio-options.js";

    const HISTORY_TYPE = "application/x-ircawp-history";

    let {
        items = [],
        activeId = null,
        onview,
        ondelete,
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

    function itemTooltip(item) {
        const lines = item.kind === "upscale" ? [] : [item.prompt];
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
        return item.model + (item.images.length > 1 ? ` ×${item.images.length}` : "");
    }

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

<svelte:window onclick={closeMenu} />

{#if items.length}
    <section class="history">
        <div class="history-head">
            <h2 class="mono">history · {items.length}</h2>
            <button
                class="ghost mono"
                onclick={onclear}>clear all</button
            >
        </div>

        <div
            class="filmstrip"
            onscroll={closeMenu}
        >
            <div class="strip-track">
                {#each items as item (item.id)}
                    <MediaFrame
                        src={frameSource(item)}
                        label={frameLabel(item)}
                        alt={item.prompt}
                        title={itemTooltip(item)}
                        active={item.id === activeId}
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
                        onview={() => onview(item)}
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
                {#if openItem.kind !== "upscale"}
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
                {#if openItem.kind !== "upscale"}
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

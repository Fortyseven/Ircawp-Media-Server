<script>
    import AudioThumb from "./AudioThumb.svelte";

    // Shared frame chrome for the media bin grid and the history filmstrip:
    // image + label, optional view button, optional "in queue" badge, delete
    // control, and a slot for corner extras (history's prompt-options menu).
    // `audioSrc` swaps the image for a play tile (static frames only: a play
    // button cannot nest inside the view button).
    let {
        src,
        label,
        showLabel = true,
        alt = undefined,
        title = undefined,
        active = false,
        draggable = false,
        // Marks a video entry (the poster gets a play mark).
        video = false,
        // Marks an audio entry (the label gets a note mark).
        audioMark = false,
        // Data URL of an audio clip, rendered as a play tile instead of an image.
        audioSrc = null,
        badge = null,
        onview = null,
        ondragstart = null,
        ondelete,
        deleteDisabled = false,
        deleteTitle = undefined,
    } = $props();
</script>

<div
    class="frame"
    class:active
    class:video
    class:audio={audioMark}
    {draggable}
    {ondragstart}
>
    {#if onview}
        <button
            type="button"
            class="frame-view"
            onclick={onview}
            {title}
        >
            <img
                {src}
                alt={alt ?? label}
                loading="lazy"
            />
            {#if showLabel}
                <span class="frame-label mono">{label}</span>
            {/if}
        </button>
    {:else}
        <div
            class="frame-view frame-static"
            {title}
        >
            {#if audioSrc}
                <AudioThumb
                    src={audioSrc}
                    {label}
                />
            {:else}
                <img
                    {src}
                    alt={alt ?? label}
                    loading="lazy"
                />
            {/if}
            {#if showLabel}
                <span class="frame-label mono">{label}</span>
            {/if}
        </div>
    {/if}
    {#if badge}
        <span class="frame-badge mono">{badge}</span>
    {/if}
    <button
        type="button"
        class="frame-del"
        aria-label="delete"
        disabled={deleteDisabled}
        title={deleteTitle}
        onclick={(e) => {
            e.stopPropagation();
            ondelete();
        }}
    >
        ×
    </button>
    <slot />
</div>

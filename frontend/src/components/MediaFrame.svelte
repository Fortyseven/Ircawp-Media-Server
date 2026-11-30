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
        // Add the picture's pixel size to the hover tooltip once it has loaded.
        showDimensions = false,
        alt = undefined,
        title = undefined,
        active = false,
        // Part of a multi-selection (history / media bin).
        selected = false,
        // Called for a Ctrl/Cmd-click anywhere on the frame, instead of the
        // click reaching the view button or the delete control.
        onselect = null,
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

    // Read from the image itself once the browser has decoded it.
    let size = $state(null);

    function saveSize(event) {
        const { naturalWidth, naturalHeight } = event.currentTarget;
        size = naturalWidth && naturalHeight ? `${naturalWidth}×${naturalHeight}` : null;
    }

    // Native tooltip: the caller's text, then the size on its own line.
    const tooltip = $derived(
        showDimensions && size
            ? [title, `Size: ${size}`].filter(Boolean).join("\n")
            : title,
    );
</script>

<!-- Capture phase, so a modifier-click selects without also viewing,
     playing or deleting whatever it landed on. -->
<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
<div
    class="frame"
    class:active
    class:selected
    onclickcapture={(e) => {
        if (onselect && (e.ctrlKey || e.metaKey)) {
            e.preventDefault();
            e.stopPropagation();
            onselect(e);
        }
    }}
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
            title={tooltip}
        >
            <img
                {src}
                alt={alt ?? label}
                loading="lazy"
                onload={saveSize}
            />
            {#if showLabel}
                <span class="frame-label mono">{label}</span>
            {/if}
        </button>
    {:else}
        <div
            class="frame-view frame-static"
            title={tooltip}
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
                onload={saveSize}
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

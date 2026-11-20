<script>
    // Shared frame chrome for the media bin grid and the history filmstrip:
    // image + label, optional view button, optional "in queue" badge, delete
    // control, and a slot for corner extras (history's prompt-options menu).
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
            <img
                {src}
                alt={alt ?? label}
                loading="lazy"
            />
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

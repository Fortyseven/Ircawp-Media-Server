<script>
    // The all / image / video / audio filter shared by the media bin and the
    // history strip. The parent owns the selection and the counts; a kind with
    // nothing in it is disabled.
    let { kinds, counts, active, label = "media", onselect } = $props();
</script>

<div
    class="bin-filters"
    role="group"
    aria-label="Filter {label}"
>
    {#each kinds as kind}
        <button
            type="button"
            class="bin-filter mono"
            class:active={active === kind}
            aria-pressed={active === kind}
            disabled={counts[kind] === 0}
            title={counts[kind] === 0
                ? `no ${kind} in the ${label === "history" ? "history" : "bin"}`
                : `${counts[kind]} ${kind}`}
            onclick={() => onselect(kind)}
        >
            {kind}
        </button>
    {/each}
</div>

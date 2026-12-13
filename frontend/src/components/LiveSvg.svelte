<script module>
    // Inline SVG ids live in the page's one document, so every instance needs
    // a scope no other prepared SVG on the page has used.
    let instanceSerial = 0;
</script>

<script>
    import { prepareInlineSvg } from "../lib/svg-inline.js";

    // The server's partial drawing of a running vectorization (a sanitized,
    // closed, cropped <svg> string), or null before there is one.
    let { svg = null } = $props();

    const scope = `live${++instanceSerial}`;

    // The last drawing that prepared cleanly. A new string that is unusable
    // (truncated, a <style>, not an svg...) keeps showing it instead of
    // flickering to nothing mid-job. Not reactive state: it is only a memo
    // read back by the derived below.
    let lastGood = null;
    const markup = $derived.by(() => {
        const prepared = svg ? prepareInlineSvg(svg, scope) : null;
        if (prepared) lastGood = prepared.markup;
        return lastGood;
    });
</script>

{#if markup}
    <div
        class="live-svg"
        role="img"
        aria-label="Live preview"
    >
        {@html markup}
    </div>
{/if}

<style>
    .live-svg {
        width: 100%;
        max-width: min(100%, 520px);
        max-height: 50vh;
        margin: 0 auto;
        display: flex;
        justify-content: center;
    }

    .live-svg :global(svg) {
        display: block;
        width: 100%;
        height: auto;
        max-height: 50vh;
    }
</style>

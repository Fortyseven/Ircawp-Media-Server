<script>
    // Play/stop tile for an audio clip in the media bin (a voice sample).
    // Stops itself when the tile goes away so a deleted clip never plays on.
    let { src, label = "audio clip" } = $props();

    let playing = $state(false);
    let player = null;

    function toggle(event) {
        event.stopPropagation();
        if (!player) {
            player = new Audio(src);
            player.onplay = () => (playing = true);
            player.onpause = () => (playing = false);
            player.onended = () => (playing = false);
        }
        if (player.paused) {
            player.currentTime = 0;
            player.play?.()?.catch?.(() => (playing = false));
        } else {
            player.pause();
        }
    }

    $effect(() => () => player?.pause());
</script>

<button
    type="button"
    class="audio-thumb"
    class:playing
    aria-label={playing ? `stop ${label}` : `play ${label}`}
    onclick={toggle}
>
    <span
        class="audio-bars"
        aria-hidden="true"
    >
        {#each [40, 70, 50, 90, 60, 80, 45, 65, 35] as height}
            <i style:height="{height}%"></i>
        {/each}
    </span>
    <span
        class="audio-play"
        aria-hidden="true">{playing ? "■" : "▶"}</span
    >
</button>

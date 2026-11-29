import { SvelteSet } from "svelte/reactivity";

// Multi-select for a strip or grid of frames (history, media bin).
//
// `pick` is fed Ctrl-clicks: Ctrl+click toggles one frame, Ctrl+Shift+click
// adds everything between the last Ctrl-clicked frame (the anchor) and this
// one. Ids are whatever the list uses; `ordered` is the ids that can be
// selected right now, in display order, so hidden or protected frames never
// get swept into a range.
export function createSelection() {
    const selected = new SvelteSet();
    let anchor = null;

    return {
        has: (id) => selected.has(id),

        get size() {
            return selected.size;
        },

        get ids() {
            return [...selected];
        },

        clear() {
            selected.clear();
            anchor = null;
        },

        // Forget anything that is no longer selectable (deleted, filtered out,
        // moved into the editing queue), so a bulk delete never touches a
        // frame the user can't see or isn't allowed to remove.
        prune(selectable) {
            const keep = new Set(selectable);
            for (const id of [...selected]) {
                if (!keep.has(id)) selected.delete(id);
            }
            if (anchor !== null && !keep.has(anchor)) anchor = null;
        },

        pick(event, id, ordered) {
            if (!ordered.includes(id)) return;

            const from = anchor === null ? -1 : ordered.indexOf(anchor);
            if (event.shiftKey && from !== -1) {
                const to = ordered.indexOf(id);
                const [lo, hi] = from < to ? [from, to] : [to, from];
                for (let i = lo; i <= hi; i++) selected.add(ordered[i]);
                return;
            }

            if (selected.has(id)) selected.delete(id);
            else selected.add(id);
            anchor = id;
        },
    };
}

// @vitest-environment jsdom
import { render, screen } from "@testing-library/svelte";
import { afterEach, describe, expect, it } from "vitest";
import LiveSvg from "./LiveSvg.svelte";

const NS = 'xmlns="http://www.w3.org/2000/svg"';

// A drawing as the server sends it: sanitized, closed, cropped.
const drawing = (key, extra = "") =>
    `<svg width="1000" height="600" viewBox="0 205 1024 614.5" ${NS}>` +
    `<rect data-k="${key}" x="0" y="205" width="10" height="10"/>${extra}</svg>`;

const withIds = `<svg width="100" height="50" viewBox="0 0 100 50" ${NS}>
  <defs><linearGradient id="grad"><stop offset="0" stop-color="red"/></linearGradient></defs>
  <rect id="box" data-k="ids" width="10" height="10" fill="url(#grad)"/>
</svg>`;

const preview = () => screen.queryByRole("img", { name: "Live preview" });
const marks = (container) =>
    [...container.querySelectorAll("[data-k]")].map((el) => el.getAttribute("data-k"));

afterEach(() => {
    document.body.innerHTML = "";
});

describe("LiveSvg · rendering", () => {
    it("draws a valid svg inline inside a labelled image wrapper", () => {
        const { container } = render(LiveSvg, { svg: drawing("one") });

        const wrapper = screen.getByRole("img", { name: "Live preview" });
        expect(wrapper.getAttribute("aria-label")).toBe("Live preview");
        const svg = wrapper.querySelector("svg");
        expect(svg).not.toBeNull();
        expect(svg.namespaceURI).toBe("http://www.w3.org/2000/svg");
        expect(marks(container)).toEqual(["one"]);
        // prepareInlineSvg crops to the viewBox, so the size comes from CSS.
        expect(svg.getAttribute("viewBox")).toBe("0 205 1024 614.5");
        expect(svg.hasAttribute("width")).toBe(false);
        expect(svg.hasAttribute("height")).toBe(false);
    });

    it("swaps the drawing when the svg prop changes", async () => {
        const { container, rerender } = render(LiveSvg, { svg: drawing("one") });
        expect(marks(container)).toEqual(["one"]);

        await rerender({ svg: drawing("one", '<circle data-k="two" r="5"/>') });

        expect(marks(container)).toEqual(["one", "two"]);
        expect(container.querySelectorAll("svg").length).toBeGreaterThanOrEqual(1);
        expect(screen.getAllByRole("img", { name: "Live preview" })).toHaveLength(1);

        await rerender({ svg: drawing("three") });

        expect(marks(container)).toEqual(["three"]);
    });

    it.each([
        ["null", null],
        ["undefined", undefined],
        ["an empty string", ""],
    ])("renders nothing for %s", (_label, svg) => {
        const { container } = render(LiveSvg, { svg });

        expect(preview()).toBeNull();
        expect(container.querySelector("svg")).toBeNull();
    });
});

describe("LiveSvg · unusable updates", () => {
    const unusable = [
        ["a <style> element", `<svg viewBox="0 0 10 10" ${NS}><style>rect{fill:red}</style><rect data-k="bad"/></svg>`],
        ["garbage text", "this is not svg at all"],
        ["a truncated document", `<svg viewBox="0 0 10 10" ${NS}><rect data-k="bad"`],
        ["a non-svg root", "<div><rect data-k=\"bad\"/></div>"],
    ];

    it.each(unusable)("keeps the previous drawing when the next string is %s", async (_l, bad) => {
        const { container, rerender } = render(LiveSvg, { svg: drawing("good") });
        expect(marks(container)).toEqual(["good"]);

        await rerender({ svg: bad });

        expect(marks(container)).toEqual(["good"]);
        expect(preview()).not.toBeNull();
        expect(container.querySelector("style")).toBeNull();
    });

    it("accepts a later good drawing after an unusable one", async () => {
        const { container, rerender } = render(LiveSvg, { svg: drawing("one") });

        await rerender({ svg: "garbage" });
        await rerender({ svg: drawing("two") });

        expect(marks(container)).toEqual(["two"]);
    });

    it.each(unusable)("renders nothing when it never had a good drawing (%s)", (_l, bad) => {
        const { container } = render(LiveSvg, { svg: bad });

        expect(preview()).toBeNull();
        expect(container.querySelector("svg")).toBeNull();
        expect(container.querySelector("[data-k]")).toBeNull();
    });

    it("renders nothing, then draws once a usable string arrives", async () => {
        const { container, rerender } = render(LiveSvg, { svg: "garbage" });
        expect(preview()).toBeNull();

        await rerender({ svg: drawing("first") });

        expect(preview()).not.toBeNull();
        expect(marks(container)).toEqual(["first"]);
    });
});

describe("LiveSvg · isolation", () => {
    it("never shares element ids between two instances", () => {
        const a = render(LiveSvg, { svg: withIds });
        const b = render(LiveSvg, { svg: withIds });

        const ids = (c) => [...c.querySelectorAll("[id]")].map((el) => el.id);
        const idsA = ids(a.container);
        const idsB = ids(b.container);
        expect(idsA.length).toBeGreaterThan(0);
        expect(idsB.length).toBe(idsA.length);
        for (const id of idsA) expect(idsB).not.toContain(id);
        // Each instance's own ids are unique and none keeps the bare name.
        expect(new Set(idsA).size).toBe(idsA.length);
        expect(idsA).not.toContain("grad");
        expect(idsA).not.toContain("box");
        // ...and references were rewritten to the instance's own ids.
        const fill = a.container.querySelector("[data-k]").getAttribute("fill");
        const target = fill.match(/^url\(#(.+)\)$/)[1];
        expect(idsA).toContain(target);
        expect(idsB).not.toContain(target);
    });

    it("keeps one instance's ids stable-and-distinct across its own updates", async () => {
        const other = render(LiveSvg, { svg: withIds });
        const mine = render(LiveSvg, { svg: withIds });

        await mine.rerender({ svg: withIds.replace('data-k="ids"', 'data-k="ids2"') });

        const ids = (c) => [...c.querySelectorAll("[id]")].map((el) => el.id);
        for (const id of ids(mine.container)) expect(ids(other.container)).not.toContain(id);
    });

    it("lets no script element or on* attribute reach the DOM", () => {
        const hostile =
            `<svg width="100" height="100" viewBox="0 0 100 100" ${NS} onload="window.pwned=1">` +
            `<script>window.pwned = 2</script>` +
            `<rect data-k="kept" width="5" height="5" onclick="window.pwned=3" onmouseover="window.pwned=4"/>` +
            `<foreignObject><div onclick="window.pwned=5">x</div></foreignObject>` +
            `<a href="javascript:window.pwned=6"><circle data-k="link" r="2"/></a>` +
            `</svg>`;

        const { container } = render(LiveSvg, { svg: hostile });

        expect(container.querySelector("script")).toBeNull();
        expect(container.querySelector("foreignObject, foreignobject")).toBeNull();
        for (const el of container.querySelectorAll("*")) {
            for (const attr of el.attributes) {
                expect(attr.name.toLowerCase().startsWith("on")).toBe(false);
                expect(attr.value.toLowerCase()).not.toContain("javascript:");
            }
        }
        expect(window.pwned).toBeUndefined();
        // The harmless drawing still shows.
        expect(marks(container)).toContain("kept");
    });
});

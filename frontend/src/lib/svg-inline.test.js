// @vitest-environment jsdom
//
// prepareInlineSvg() is the safety/scoping layer between a (server-sanitized)
// model-generated SVG and the page. The SVG is inlined with {@html}, so it
// shares the document with the app: <style> would restyle everything and
// ids / url(#id) / href="#id" could collide with the page or other SVGs.
import { describe, expect, it } from "vitest";
import { prepareInlineSvg } from "./svg-inline.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const XLINK_NS = "http://www.w3.org/1999/xlink";

/** Wrap inner markup in a minimal, valid, 100x50 root <svg>. */
function svg(inner = "", attrs = 'width="100" height="50"') {
    return `<svg xmlns="${SVG_NS}" xmlns:xlink="${XLINK_NS}" ${attrs}>${inner}</svg>`;
}

/** Parse prepared markup back into a DOM, exactly as emitted (no unwrapping). */
function parseRaw(markup) {
    const doc = new DOMParser().parseFromString(markup, "image/svg+xml");
    expect(doc.getElementsByTagName("parsererror").length).toBe(0);
    return doc.documentElement;
}

/**
 * Parse prepared markup into a DOM, then (when present) look THROUGH the
 * viewBox-clip scaffolding: the generated <clipPath> is removed and the single
 * wrapper <g clip-path="url(#<clipPath id>)"> is replaced by its children. The
 * result is the "content view" of the picture, so the many tests below that
 * check content (attributes, ids, order, stripping) keep checking the original
 * content, and keep their full strength, whether or not the scaffolding exists.
 * The scaffolding itself is pinned, via parseRaw, in the "viewBox clipping"
 * describe block at the bottom of this file.
 */
function parse(markup) {
    const root = parseRaw(markup);
    const [clip, group] = Array.from(root.children);
    if (
        clip &&
        group &&
        clip.localName === "clipPath" &&
        group.localName === "g" &&
        group.getAttribute("clip-path") === `url(#${clip.getAttribute("id")})`
    ) {
        clip.remove();
        for (const node of Array.from(group.childNodes)) root.insertBefore(node, group);
        group.remove();
    }
    return root;
}

function prepared(inner, attrs, scope = "s1") {
    const out = prepareInlineSvg(svg(inner, attrs), scope);
    expect(out).not.toBeNull();
    return out;
}

function allElements(root) {
    return [root, ...root.querySelectorAll("*")];
}

function allIds(root) {
    return allElements(root)
        .map((el) => el.getAttribute("id"))
        .filter((id) => id !== null);
}

function xlinkHref(el) {
    return el.getAttributeNS(XLINK_NS, "href");
}

describe("prepareInlineSvg: null cases", () => {
    it.each([
        ["undefined", undefined],
        ["null", null],
        ["a number", 42],
        ["an object", {}],
        ["an array", []],
        ["an empty string", ""],
    ])("returns null for %s", (_label, input) => {
        expect(prepareInlineSvg(input, "s1")).toBeNull();
    });

    it("returns null for XML that does not parse", () => {
        expect(prepareInlineSvg(`<svg xmlns="${SVG_NS}" width="1" height="1"><rect></svg>`, "s1")).toBeNull();
        expect(prepareInlineSvg("this is not xml at all", "s1")).toBeNull();
    });

    it("returns null when the root is not an svg element", () => {
        expect(prepareInlineSvg(`<div xmlns="http://www.w3.org/1999/xhtml">hi</div>`, "s1")).toBeNull();
        expect(prepareInlineSvg(`<g xmlns="${SVG_NS}" width="1" height="1"/>`, "s1")).toBeNull();
    });

    it("returns null when the root svg is not in the SVG namespace", () => {
        expect(prepareInlineSvg(`<svg width="10" height="10"><rect width="1" height="1"/></svg>`, "s1")).toBeNull();
        expect(
            prepareInlineSvg(`<svg xmlns="http://example.com/not-svg" width="10" height="10"/>`, "s1"),
        ).toBeNull();
    });

    it("returns null when the document contains a <style> element (would leak into the page)", () => {
        expect(prepareInlineSvg(svg(`<style>rect { fill: red }</style><rect width="5" height="5"/>`), "s1")).toBeNull();
    });

    it("returns null for a <style> element nested deep inside the tree", () => {
        expect(
            prepareInlineSvg(svg(`<defs><g><style type="text/css">.a{fill:red}</style></g></defs>`), "s1"),
        ).toBeNull();
    });

    it("returns null when width/height and viewBox are all missing", () => {
        expect(prepareInlineSvg(`<svg xmlns="${SVG_NS}"><rect width="1" height="1"/></svg>`, "s1")).toBeNull();
    });

    it.each([
        ["zero width", 'width="0" height="50"'],
        ["zero height", 'width="100" height="0"'],
        ["negative width", 'width="-5" height="50"'],
        ["negative height", 'width="100" height="-5"'],
        ["non-numeric width", 'width="abc" height="50"'],
        ["non-numeric height", 'width="100" height="xyz"'],
        ["zero-area viewBox", 'viewBox="0 0 0 0"'],
        ["negative-size viewBox", 'viewBox="0 0 -10 20"'],
        ["malformed viewBox", 'viewBox="0 0 wide"'],
        ["too-short viewBox", 'viewBox="0 0 10"'],
    ])("returns null for an unusable size: %s", (_label, attrs) => {
        expect(prepareInlineSvg(svg("", attrs), "s1")).toBeNull();
    });
});

describe("prepareInlineSvg: size", () => {
    it("reads plain-number width/height from the root", () => {
        const out = prepared("", 'width="120" height="60"');
        expect(out.width).toBe(120);
        expect(out.height).toBe(60);
    });

    it("accepts px units", () => {
        const out = prepared("", 'width="120px" height="60px"');
        expect(out.width).toBe(120);
        expect(out.height).toBe(60);
    });

    it("accepts fractional sizes", () => {
        const out = prepared("", 'width="12.5" height="7.25"');
        expect(out.width).toBe(12.5);
        expect(out.height).toBe(7.25);
    });

    it("falls back to the viewBox when width/height are absent", () => {
        const out = prepared("", 'viewBox="0 0 640 480"');
        expect(out.width).toBe(640);
        expect(out.height).toBe(480);
    });

    it("accepts a comma-separated viewBox", () => {
        const out = prepared("", 'viewBox="0,0,300,200"');
        expect(out.width).toBe(300);
        expect(out.height).toBe(200);
    });

    it("prefers width/height over the viewBox for the reported pixel size", () => {
        const out = prepared("", 'width="200" height="100" viewBox="0 0 20 10"');
        expect(out.width).toBe(200);
        expect(out.height).toBe(100);
    });

    it("returns plain finite numbers", () => {
        const out = prepared("", 'width="120px" height="60px"');
        expect(typeof out.width).toBe("number");
        expect(typeof out.height).toBe("number");
        expect(Number.isFinite(out.width)).toBe(true);
        expect(Number.isFinite(out.height)).toBe(true);
    });
});

describe("prepareInlineSvg: root normalization", () => {
    it("returns markup as a string starting at the root <svg> (no XML prolog)", () => {
        const text = `<?xml version="1.0" encoding="UTF-8"?>\n${svg('<rect width="1" height="1"/>')}`;
        const out = prepareInlineSvg(text, "s1");
        expect(out).not.toBeNull();
        expect(typeof out.markup).toBe("string");
        expect(out.markup.trimStart().startsWith("<svg")).toBe(true);
        expect(out.markup).not.toContain("<?xml");
    });

    it("removes width/height from the root so CSS sizes it", () => {
        const root = parse(prepared("", 'width="120" height="60"').markup);
        expect(root.hasAttribute("width")).toBe(false);
        expect(root.hasAttribute("height")).toBe(false);
    });

    it("only strips width/height from the root, not from content", () => {
        const root = parse(prepared('<rect width="5" height="6"/>').markup);
        const rect = root.querySelector("rect");
        expect(rect.getAttribute("width")).toBe("5");
        expect(rect.getAttribute("height")).toBe("6");
    });

    it("synthesizes a viewBox from width/height when none was given", () => {
        const root = parse(prepared("", 'width="120" height="60"').markup);
        expect(root.getAttribute("viewBox")).toBe("0 0 120 60");
    });

    it("synthesizes the viewBox from px sizes using the numeric values", () => {
        const root = parse(prepared("", 'width="120px" height="60px"').markup);
        expect(root.getAttribute("viewBox")).toBe("0 0 120 60");
    });

    it("keeps an existing viewBox untouched", () => {
        const root = parse(prepared("", 'width="200" height="100" viewBox="10 20 30 40"').markup);
        expect(root.getAttribute("viewBox")).toBe("10 20 30 40");
    });

    it("keeps a viewBox-only root's viewBox", () => {
        const root = parse(prepared("", 'viewBox="0 0 640 480"').markup);
        expect(root.getAttribute("viewBox")).toBe("0 0 640 480");
    });

    it("guarantees the xmlns and an svg-namespace root", () => {
        const out = prepared('<rect width="1" height="1"/>');
        expect(out.markup).toContain(`xmlns="${SVG_NS}"`);
        const root = parse(out.markup);
        expect(root.namespaceURI).toBe(SVG_NS);
        expect(root.localName).toBe("svg");
    });

    it('adds focusable="false" and role="img"', () => {
        const root = parse(prepared("").markup);
        expect(root.getAttribute("focusable")).toBe("false");
        expect(root.getAttribute("role")).toBe("img");
    });

    it("preserves other root attributes", () => {
        const root = parse(prepared("", 'width="10" height="10" preserveAspectRatio="xMinYMin slice" fill="none"').markup);
        expect(root.getAttribute("preserveAspectRatio")).toBe("xMinYMin slice");
        expect(root.getAttribute("fill")).toBe("none");
    });

    it("preserves content and element order (inside the viewBox-clip wrapper <g>)", () => {
        const root = parseRaw(
            prepared(
                `<rect id="a" width="1" height="1"/><circle r="2"/><g><path d="M0 0L1 1"/><ellipse rx="1" ry="2"/></g><text>hello</text>`,
            ).markup,
        );
        // Root children: the generated <clipPath>, then ONE wrapper <g> holding the content.
        expect(Array.from(root.children).map((c) => c.localName)).toEqual(["clipPath", "g"]);
        const wrapper = root.children[1];
        expect(Array.from(wrapper.children).map((c) => c.localName)).toEqual(["rect", "circle", "g", "text"]);
        const inner = wrapper.querySelector(":scope > g");
        expect(Array.from(inner.children).map((c) => c.localName)).toEqual(["path", "ellipse"]);
        expect(wrapper.querySelector("path").getAttribute("d")).toBe("M0 0L1 1");
        expect(wrapper.querySelector("text").textContent).toBe("hello");
    });
});

describe("prepareInlineSvg: stripping forbidden elements", () => {
    it.each([
        ["script", `<script>alert(1)</script>`],
        ["foreignObject", `<foreignObject width="10" height="10"><div xmlns="http://www.w3.org/1999/xhtml">x</div></foreignObject>`],
        ["iframe", `<iframe src="http://evil.example/"/>`],
        ["object", `<object data="http://evil.example/x.swf"/>`],
        ["embed", `<embed src="http://evil.example/x"/>`],
        ["image", `<image href="http://evil.example/x.png" width="5" height="5"/>`],
        ["image (data URI)", `<image href="data:image/png;base64,AAAA" width="5" height="5"/>`],
        ["audio", `<audio src="http://evil.example/a.mp3"/>`],
        ["video", `<video src="http://evil.example/v.mp4"/>`],
        ["animate", `<animate attributeName="x" from="0" to="10" dur="1s"/>`],
        ["animateMotion", `<animateMotion dur="1s" path="M0,0 L10,10"/>`],
        ["animateTransform", `<animateTransform attributeName="transform" type="rotate" from="0" to="360" dur="1s"/>`],
        ["set", `<set attributeName="fill" to="red"/>`],
    ])("removes <%s>", (name, bad) => {
        const out = prepareInlineSvg(svg(`<rect id="keep" width="1" height="1"/>${bad}<circle r="1"/>`), "s1");
        expect(out).not.toBeNull();
        const root = parse(out.markup);
        const localNames = allElements(root).map((el) => el.localName.toLowerCase());
        expect(localNames).not.toContain(name.split(" ")[0].toLowerCase());
        // Siblings survive, in order.
        expect(Array.from(root.children).map((c) => c.localName)).toEqual(["rect", "circle"]);
    });

    it("removes forbidden elements nested inside kept ones, with their children", () => {
        const root = parse(
            prepared(
                `<g id="outer"><script>alert(1)</script><foreignObject width="1" height="1"><p xmlns="http://www.w3.org/1999/xhtml">hi</p></foreignObject><rect width="1" height="1"/></g>`,
            ).markup,
        );
        expect(Array.from(root.querySelector("g").children).map((c) => c.localName)).toEqual(["rect"]);
        expect(root.textContent).not.toContain("alert");
        expect(root.textContent).not.toContain("hi");
    });

    it("removes <use> whose href is external", () => {
        for (const href of ["http://evil.example/x.svg#a", "https://evil.example/x.svg", "other.svg#a", "data:image/svg+xml;base64,AAAA", "javascript:alert(1)"]) {
            const root = parse(prepared(`<use href="${href}"/><rect width="1" height="1"/>`).markup);
            expect(root.querySelector("use"), href).toBeNull();
            expect(root.querySelector("rect")).not.toBeNull();
        }
    });

    it("removes <use> whose xlink:href is external", () => {
        const root = parse(prepared(`<use xlink:href="http://evil.example/x.svg#a"/><rect width="1" height="1"/>`).markup);
        expect(root.querySelector("use")).toBeNull();
        expect(root.querySelector("rect")).not.toBeNull();
    });

    it('keeps <use> with a "#fragment" href', () => {
        const root = parse(prepared(`<defs><rect id="shape" width="3" height="3"/></defs><use href="#shape"/>`).markup);
        expect(root.querySelector("use")).not.toBeNull();
    });
});

describe("prepareInlineSvg: stripping forbidden attributes", () => {
    it("removes every on* attribute from the root and from content", () => {
        const out = prepareInlineSvg(
            `<svg xmlns="${SVG_NS}" width="10" height="10" onload="alert(1)" onclick="alert(2)">` +
                `<rect width="1" height="1" onmouseover="alert(3)" onfocus="alert(4)" fill="red"/>` +
                `<g onerror="alert(5)"><circle r="1" onactivate="alert(6)"/></g></svg>`,
            "s1",
        );
        expect(out).not.toBeNull();
        const root = parse(out.markup);
        for (const el of allElements(root)) {
            for (const attr of Array.from(el.attributes)) {
                expect(attr.name.toLowerCase().startsWith("on"), `${el.localName}@${attr.name}`).toBe(false);
            }
        }
        // Unrelated attributes survive.
        expect(root.querySelector("rect").getAttribute("fill")).toBe("red");
    });

    it("removes on* attributes regardless of case", () => {
        const root = parse(prepared(`<rect width="1" height="1" onClick="alert(1)" ONLOAD="alert(2)"/>`).markup);
        const rect = root.querySelector("rect");
        expect(Array.from(rect.attributes).map((a) => a.name.toLowerCase()).filter((n) => n.startsWith("on"))).toEqual([]);
    });

    it("removes an href that is not a bare #fragment", () => {
        for (const href of ["http://evil.example/", "https://evil.example/x", "javascript:alert(1)", "data:text/html,hi", "other.svg#a", "//evil.example/x"]) {
            const root = parse(prepared(`<a href="${href}"><rect width="1" height="1"/></a>`).markup);
            const a = root.querySelector("a");
            expect(a, href).not.toBeNull();
            expect(a.hasAttribute("href"), href).toBe(false);
            expect(a.querySelector("rect")).not.toBeNull();
        }
    });

    it("removes an xlink:href that is not a bare #fragment", () => {
        const root = parse(prepared(`<a xlink:href="javascript:alert(1)"><rect width="1" height="1"/></a>`).markup);
        const a = root.querySelector("a");
        expect(a).not.toBeNull();
        expect(xlinkHref(a)).toBeNull();
    });

    it("drops xml:base", () => {
        const out = prepared(`<g xml:base="http://evil.example/"><rect width="1" height="1"/></g>`);
        expect(out.markup).not.toContain("xml:base");
        expect(out.markup).not.toContain("evil.example");
        expect(parse(out.markup).querySelector("rect")).not.toBeNull();
    });

    it("drops xml:base from the root too", () => {
        const out = prepareInlineSvg(
            `<svg xmlns="${SVG_NS}" width="10" height="10" xml:base="http://evil.example/"/>`,
            "s1",
        );
        expect(out).not.toBeNull();
        expect(out.markup).not.toContain("xml:base");
    });

    it.each([
        ["external url()", "fill:url(http://evil.example/x.svg#a)"],
        ["https url()", "fill:url(https://evil.example/x.svg#a)"],
        ["data url()", "fill:url(data:image/svg+xml;base64,AAAA)"],
        ["relative-file url()", "fill:url(other.svg#a)"],
        ["one bad url among good ones", "fill:url(#ok);stroke:url(http://evil.example/x)"],
        ["@import", "@import url(#x)"],
        ["@import (string)", '@import "http://evil.example/x.css"'],
        ["expression()", "width:expression(alert(1))"],
        ["javascript:", "background:javascript:alert(1)"],
    ])("removes a style attribute with %s", (_label, css) => {
        const root = parse(prepared(`<rect width="1" height="1" fill="red" style="${css.replace(/"/g, "&quot;")}"/>`).markup);
        const rect = root.querySelector("rect");
        expect(rect.hasAttribute("style")).toBe(false);
        // Only the offending attribute goes; the element and its other attributes stay.
        expect(rect.getAttribute("fill")).toBe("red");
    });

    it("keeps a harmless style attribute verbatim", () => {
        const root = parse(prepared(`<rect width="1" height="1" style="fill:red;stroke:blue;stroke-width:2"/>`).markup);
        expect(root.querySelector("rect").getAttribute("style")).toBe("fill:red;stroke:blue;stroke-width:2");
    });

    it.each(["fill", "stroke", "filter", "mask", "clip-path", "marker-start", "marker-mid", "marker-end", "cursor"])(
        "removes a %s presentation attribute with an external url()",
        (attr) => {
            const root = parse(prepared(`<rect width="1" height="1" ${attr}="url(http://evil.example/x#a)"/>`).markup);
            expect(root.querySelector("rect").hasAttribute(attr)).toBe(false);
        },
    );

    it("removes presentation attributes containing javascript: / expression(", () => {
        const root = parse(
            prepared(`<rect width="1" height="1" fill="javascript:alert(1)" stroke="expression(alert(1))"/>`).markup,
        );
        const rect = root.querySelector("rect");
        expect(rect.hasAttribute("fill")).toBe(false);
        expect(rect.hasAttribute("stroke")).toBe(false);
    });

    it("keeps plain presentation attributes", () => {
        const root = parse(prepared(`<rect width="1" height="1" fill="#ff0000" stroke="blue" opacity="0.5"/>`).markup);
        const rect = root.querySelector("rect");
        expect(rect.getAttribute("fill")).toBe("#ff0000");
        expect(rect.getAttribute("stroke")).toBe("blue");
        expect(rect.getAttribute("opacity")).toBe("0.5");
    });
});

describe("prepareInlineSvg: id scoping", () => {
    it("prefixes every id with the scope", () => {
        const root = parse(
            prepared(`<defs><linearGradient id="g"/></defs><rect id="r" width="1" height="1"/>`, undefined, "abc").markup,
        );
        expect(root.querySelector("linearGradient").getAttribute("id")).toBe("abc-g");
        expect(root.querySelector("rect").getAttribute("id")).toBe("abc-r");
    });

    it("scopes an id on the root element", () => {
        const out = prepareInlineSvg(`<svg xmlns="${SVG_NS}" id="top" width="10" height="10"/>`, "abc");
        expect(out).not.toBeNull();
        expect(parse(out.markup).getAttribute("id")).toBe("abc-top");
    });

    it("rewrites a gradient fill url(#g) to the scoped id", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="g"><stop offset="0" stop-color="red"/><stop offset="1" stop-color="blue"/></linearGradient></defs>` +
                    `<rect width="100" height="50" fill="url(#g)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        expect(root.querySelector("linearGradient").getAttribute("id")).toBe("abc-g");
        expect(root.querySelector("rect").getAttribute("fill")).toBe("url(#abc-g)");
    });

    it("rewrites stroke url(#id)", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="g"/></defs><rect width="1" height="1" stroke="url(#g)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        expect(root.querySelector("rect").getAttribute("stroke")).toBe("url(#abc-g)");
    });

    it("rewrites clip-path references", () => {
        const root = parse(
            prepared(
                `<defs><clipPath id="c"><rect width="5" height="5"/></clipPath></defs><rect width="9" height="9" clip-path="url(#c)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        expect(root.querySelector("clipPath").getAttribute("id")).toBe("abc-c");
        expect(root.querySelector("rect[clip-path]").getAttribute("clip-path")).toBe("url(#abc-c)");
    });

    it("rewrites mask references", () => {
        const root = parse(
            prepared(
                `<defs><mask id="m"><rect width="5" height="5" fill="white"/></mask></defs><rect width="9" height="9" mask="url(#m)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        expect(root.querySelector("mask").getAttribute("id")).toBe("abc-m");
        expect(root.querySelector("rect[mask]").getAttribute("mask")).toBe("url(#abc-m)");
    });

    it("rewrites filter and marker references", () => {
        const root = parse(
            prepared(
                `<defs><filter id="f"/><marker id="mk"/></defs>` +
                    `<path d="M0 0L5 5" filter="url(#f)" marker-start="url(#mk)" marker-mid="url(#mk)" marker-end="url(#mk)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        const path = root.querySelector("path");
        expect(path.getAttribute("filter")).toBe("url(#abc-f)");
        expect(path.getAttribute("marker-start")).toBe("url(#abc-mk)");
        expect(path.getAttribute("marker-mid")).toBe("url(#abc-mk)");
        expect(path.getAttribute("marker-end")).toBe("url(#abc-mk)");
    });

    it("rewrites <use href=#id>", () => {
        const root = parse(
            prepared(`<defs><rect id="shape" width="3" height="3"/></defs><use href="#shape" x="5"/>`, undefined, "abc")
                .markup,
        );
        expect(root.querySelector("rect").getAttribute("id")).toBe("abc-shape");
        const use = root.querySelector("use");
        expect(use.getAttribute("href")).toBe("#abc-shape");
        expect(use.getAttribute("x")).toBe("5");
    });

    it("rewrites xlink:href=#id", () => {
        const root = parse(
            prepared(`<defs><rect id="shape" width="3" height="3"/></defs><use xlink:href="#shape"/>`, undefined, "abc")
                .markup,
        );
        expect(root.querySelector("rect").getAttribute("id")).toBe("abc-shape");
        expect(xlinkHref(root.querySelector("use"))).toBe("#abc-shape");
    });

    it("rewrites gradient inheritance via href (linearGradient href=#base)", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="base"/><linearGradient id="derived" href="#base"/></defs>`,
                undefined,
                "abc",
            ).markup,
        );
        const [base, derived] = Array.from(root.querySelectorAll("linearGradient"));
        expect(base.getAttribute("id")).toBe("abc-base");
        expect(derived.getAttribute("id")).toBe("abc-derived");
        expect(derived.getAttribute("href")).toBe("#abc-base");
    });

    it("rewrites url(#id) inside a style attribute", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="x"/></defs><rect width="1" height="1" style="fill:url(#x)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        expect(root.querySelector("rect").getAttribute("style")).toBe("fill:url(#abc-x)");
    });

    it("rewrites several url(#id) references inside one style attribute", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="a"/><linearGradient id="b"/></defs>` +
                    `<rect width="1" height="1" style="fill:url(#a);stroke:url(#b);stroke-width:2"/>`,
                undefined,
                "abc",
            ).markup,
        );
        expect(root.querySelector("rect").getAttribute("style")).toBe("fill:url(#abc-a);stroke:url(#abc-b);stroke-width:2");
    });

    it("does not confuse ids that share a prefix", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="g"/><linearGradient id="g2"/></defs>` +
                    `<rect width="1" height="1" fill="url(#g2)"/><rect width="1" height="1" fill="url(#g)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        const [r1, r2] = Array.from(root.querySelectorAll("rect"));
        expect(r1.getAttribute("fill")).toBe("url(#abc-g2)");
        expect(r2.getAttribute("fill")).toBe("url(#abc-g)");
    });

    it("scopes references that appear before the definition (forward references)", () => {
        const root = parse(
            prepared(
                `<rect width="1" height="1" fill="url(#late)"/><defs><linearGradient id="late"/></defs>`,
                undefined,
                "abc",
            ).markup,
        );
        expect(root.querySelector("rect").getAttribute("fill")).toBe("url(#abc-late)");
        expect(root.querySelector("linearGradient").getAttribute("id")).toBe("abc-late");
    });

    it("leaves url(#id) alone when the id does not exist in the document (pinned: not removed, not scoped)", () => {
        const root = parse(prepared(`<rect width="1" height="1" fill="url(#missing)"/>`, undefined, "abc").markup);
        expect(root.querySelector("rect").getAttribute("fill")).toBe("url(#missing)");
    });

    it("leaves href=#id alone when the id does not exist in the document (pinned: not removed, not scoped)", () => {
        const root = parse(prepared(`<use href="#missing"/>`, undefined, "abc").markup);
        expect(root.querySelector("use").getAttribute("href")).toBe("#missing");
    });

    it("scopes existing ids while leaving dangling ones in the same element alone", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="here"/></defs><rect width="1" height="1" fill="url(#here)" stroke="url(#gone)"/>`,
                undefined,
                "abc",
            ).markup,
        );
        const rect = root.querySelector("rect");
        expect(rect.getAttribute("fill")).toBe("url(#abc-here)");
        expect(rect.getAttribute("stroke")).toBe("url(#gone)");
    });

    it("every url(#...) and #href in the output resolves to an id in the output (when it did in the input)", () => {
        const root = parse(
            prepared(
                `<defs><linearGradient id="g"/><clipPath id="c"><rect id="cr" width="2" height="2"/></clipPath><mask id="m"/></defs>` +
                    `<rect id="a" width="9" height="9" fill="url(#g)" clip-path="url(#c)" mask="url(#m)"/><use href="#a"/><use xlink:href="#cr"/>`,
                undefined,
                "z",
            ).markup,
        );
        const ids = new Set(allIds(root));
        const refs = [];
        for (const el of allElements(root)) {
            for (const attr of Array.from(el.attributes)) {
                for (const m of attr.value.matchAll(/url\(#([^)]+)\)/g)) refs.push(m[1]);
                if (attr.localName === "href" && attr.value.startsWith("#")) refs.push(attr.value.slice(1));
            }
        }
        // fill, clip-path, mask (3 url refs) + two <use> hrefs = 5.
        expect(refs.length).toBe(5);
        for (const ref of refs) expect(ids.has(ref), ref).toBe(true);
    });

    it("produces markup sharing no id between two different scopes", () => {
        const input = svg(
            `<defs><linearGradient id="g"/><clipPath id="c"><rect id="cr" width="2" height="2"/></clipPath></defs>` +
                `<rect id="a" width="9" height="9" fill="url(#g)" clip-path="url(#c)"/><use href="#a"/>`,
        );
        const a = prepareInlineSvg(input, "one");
        const b = prepareInlineSvg(input, "two");
        expect(a).not.toBeNull();
        expect(b).not.toBeNull();
        const idsA = allIds(parse(a.markup));
        const idsB = allIds(parse(b.markup));
        expect(idsA.length).toBeGreaterThan(0);
        expect(idsA.length).toBe(idsB.length);
        expect(idsA.filter((id) => idsB.includes(id))).toEqual([]);
        expect(a.markup).not.toBe(b.markup);
    });

    it("never leaves an unscoped id in the output", () => {
        const root = parse(
            prepared(`<g id="a"><rect id="b" width="1" height="1"/><circle id="c" r="1"/></g>`, undefined, "q").markup,
        );
        for (const id of allIds(root)) expect(id.startsWith("q-"), id).toBe(true);
    });
});

describe("prepareInlineSvg: scope sanitising", () => {
    it("keeps a safe scope unchanged", () => {
        const root = parse(prepared(`<rect id="r" width="1" height="1"/>`, undefined, "Result_1-a").markup);
        expect(root.querySelector("rect").getAttribute("id")).toBe("Result_1-a-r");
    });

    it("replaces every character outside [A-Za-z0-9_-] with an underscore (pinned)", () => {
        const root = parse(prepared(`<rect id="r" width="1" height="1"/>`, undefined, "my scope!/1").markup);
        expect(root.querySelector("rect").getAttribute("id")).toBe("my_scope__1-r");
    });

    it("neutralizes quotes, angle brackets, parens and hash in the scope", () => {
        const out = prepared(
            `<defs><linearGradient id="g"/></defs><rect width="1" height="1" fill="url(#g)"/>`,
            undefined,
            `a"b'c<d>e(f)g#h`,
        );
        const root = parse(out.markup);
        const id = root.querySelector("linearGradient").getAttribute("id");
        expect(id).toMatch(/^[A-Za-z0-9_-]+$/);
        expect(id.endsWith("-g")).toBe(true);
        // The reference still resolves to the (sanitised) id.
        expect(root.querySelector("rect").getAttribute("fill")).toBe(`url(#${id})`);
    });

    it("keeps references consistent with ids for an odd scope", () => {
        const root = parse(
            prepared(
                `<defs><rect id="s" width="1" height="1"/></defs><use href="#s"/>`,
                undefined,
                "history item 3 (copy)",
            ).markup,
        );
        const id = root.querySelector("rect").getAttribute("id");
        expect(id).toMatch(/^[A-Za-z0-9_-]+$/);
        expect(root.querySelector("use").getAttribute("href")).toBe(`#${id}`);
    });
});

describe("prepareInlineSvg: purity", () => {
    const input = svg(
        `<defs><linearGradient id="g"/></defs><rect id="r" width="1" height="1" fill="url(#g)" onclick="x()"/><script>1</script>`,
    );

    it("returns identical output when called twice with the same arguments", () => {
        const a = prepareInlineSvg(input, "s1");
        const b = prepareInlineSvg(input, "s1");
        expect(a).not.toBeNull();
        expect(b).toEqual(a);
    });

    it("does not leak state between calls with different scopes", () => {
        const first = prepareInlineSvg(input, "s1");
        prepareInlineSvg(input, "s2");
        const again = prepareInlineSvg(input, "s1");
        expect(again).toEqual(first);
    });

    it("does not leak state after a null result", () => {
        prepareInlineSvg(svg(`<style>a{}</style>`), "s1");
        prepareInlineSvg("nope", "s1");
        const out = prepareInlineSvg(input, "s1");
        expect(out).not.toBeNull();
        expect(parse(out.markup).querySelector("rect").getAttribute("id")).toBe("s1-r");
    });

    it("returns only plain data: a string and two numbers", () => {
        const out = prepareInlineSvg(input, "s1");
        expect(Object.keys(out).sort()).toEqual(["height", "markup", "width"]);
        expect(typeof out.markup).toBe("string");
        expect(typeof out.width).toBe("number");
        expect(typeof out.height).toBe("number");
    });

    it("does not add anything to the live page document", () => {
        const before = document.documentElement.outerHTML;
        prepareInlineSvg(input, "s1");
        expect(document.documentElement.outerHTML).toBe(before);
    });
});

// ── clip everything drawn to the viewBox ───────────────────────────
// The inline <svg> is shown in a frame whose aspect ratio can differ from the
// picture's, so the svg element's BOX is larger than its viewBox (letterbox
// bands). Browsers clip a root <svg> to its box, not to its viewBox, so content
// the model drew outside the viewBox would spill into the bands. The fix, pinned
// here: the root's element children become
//   <clipPath id="${scope}-viewbox-clip"><rect = the viewBox/></clipPath>
//   <g clip-path="url(#${scope}-viewbox-clip)"> ...ALL original children... </g>
// Pinned choices:
//   * an svg with no children still gets the clipPath and an empty wrapper <g>
//     (uniform structure; harmless).
//   * root-level comments / stray text are not kept as direct children of the
//     root (they may be dropped or moved into the wrapper): the root's only
//     children are the clipPath and the <g> (plus whitespace-only text).
//   * id collision rule: the base id is `${scope}-viewbox-clip`; while that id is
//     taken by an (already scoped) id of the document, try `${base}-2`,
//     `${base}-3`, ... (first free one wins). The authored element keeps its id.
describe("prepareInlineSvg: viewBox clipping", () => {
    /** Raw output split into its scaffolding parts. */
    function parts(inner, attrs, scope = "s1") {
        const root = parseRaw(prepared(inner, attrs, scope).markup);
        const [clip, group] = Array.from(root.children);
        return { root, clip, group };
    }
    const nums = (rect) => ["x", "y", "width", "height"].map((a) => Number(rect.getAttribute(a)));

    it("makes the root's children a <clipPath> first and a single wrapper <g> second", () => {
        const { root } = parts(
            `<defs><linearGradient id="g"/></defs><rect width="9" height="9" fill="url(#g)"/><circle r="2"/><text>hi</text>`,
        );
        expect(Array.from(root.children).map((c) => c.localName)).toEqual(["clipPath", "g"]);
        expect(root.namespaceURI).toBe(SVG_NS);
        expect(root.children[0].namespaceURI).toBe(SVG_NS);
        expect(root.children[1].namespaceURI).toBe(SVG_NS);
    });

    it("names the clipPath `${scope}-viewbox-clip` and points the wrapper's clip-path at it", () => {
        const { clip, group } = parts(`<rect width="9" height="9"/>`, undefined, "abc");
        expect(clip.getAttribute("id")).toBe("abc-viewbox-clip");
        expect(group.getAttribute("clip-path")).toBe("url(#abc-viewbox-clip)");
    });

    it("gives the wrapper <g> no attributes other than clip-path", () => {
        const { group } = parts(`<rect width="9" height="9"/>`);
        expect(Array.from(group.attributes).map((a) => a.name)).toEqual(["clip-path"]);
    });

    it("puts exactly one <rect> in the clipPath, in user space", () => {
        const { clip } = parts(`<rect width="9" height="9"/>`);
        expect(Array.from(clip.children).map((c) => c.localName)).toEqual(["rect"]);
        // userSpaceOnUse is the default; objectBoundingBox would clip to nothing sensible.
        const units = clip.getAttribute("clipPathUnits");
        expect(units === null || units === "userSpaceOnUse").toBe(true);
    });

    it.each([
        ["a plain viewBox", 'width="200" height="100" viewBox="0 0 640 480"', [0, 0, 640, 480]],
        ["an offset viewBox", 'width="200" height="100" viewBox="10 20 30 40"', [10, 20, 30, 40]],
        ["a negative-origin, fractional viewBox", 'viewBox="-5 -10 30.5 40.25"', [-5, -10, 30.5, 40.25]],
        ["a comma-separated viewBox", 'viewBox="0,0,300,200"', [0, 0, 300, 200]],
        ["a viewBox with extra whitespace", 'viewBox="  1   2   3   4 "', [1, 2, 3, 4]],
    ])("clips to the viewBox rect for %s", (_label, attrs, expected) => {
        const { root, clip } = parts(`<rect width="9" height="9"/>`, attrs);
        expect(nums(clip.firstElementChild)).toEqual(expected);
        // ...and that is the viewBox the root really ends up with.
        expect(root.getAttribute("viewBox").trim().split(/[\s,]+/).map(Number)).toEqual(expected);
    });

    it.each([
        ["plain sizes", 'width="120" height="60"', [0, 0, 120, 60]],
        ["px sizes", 'width="120px" height="60px"', [0, 0, 120, 60]],
        ["fractional sizes", 'width="12.5" height="7.25"', [0, 0, 12.5, 7.25]],
    ])("clips to the synthesized viewBox `0 0 w h` for %s", (_label, attrs, expected) => {
        const { root, clip } = parts(`<rect width="9" height="9"/>`, attrs);
        expect(nums(clip.firstElementChild)).toEqual(expected);
        expect(root.getAttribute("viewBox")).toBe(`0 0 ${expected[2]} ${expected[3]}`);
    });

    it("wraps ALL original root children, in their original order, inside the wrapper", () => {
        const { root, group } = parts(
            `<defs><linearGradient id="g"/></defs><rect id="a" width="1" height="1"/><circle r="2"/><g><path d="M0 0L1 1"/></g><text>hello</text>`,
        );
        expect(Array.from(group.children).map((c) => c.localName)).toEqual(["defs", "rect", "circle", "g", "text"]);
        // Nothing but the clipPath and the wrapper sits directly under the root.
        expect(root.children.length).toBe(2);
        expect(group.querySelector("path").getAttribute("d")).toBe("M0 0L1 1");
        expect(group.querySelector("text").textContent).toBe("hello");
    });

    it("keeps <defs> and gradients inside the wrapper, with references still resolving in the document", () => {
        const { root, group } = parts(
            `<defs><linearGradient id="g"/><rect id="shape" width="3" height="3"/></defs>` +
                `<rect id="r" width="9" height="9" fill="url(#g)"/><use href="#shape"/>`,
            undefined,
            "abc",
        );
        expect(group.querySelector(":scope > defs > linearGradient").getAttribute("id")).toBe("abc-g");
        const fill = group.querySelector("#abc-r").getAttribute("fill");
        expect(fill).toBe("url(#abc-g)");
        expect(root.querySelector("#abc-g")).not.toBeNull();
        expect(group.querySelector("use").getAttribute("href")).toBe("#abc-shape");
        expect(root.querySelector("#abc-shape")).not.toBeNull();
    });

    it("keeps authored clip-path references working (authored clipPath stays in the wrapper)", () => {
        const { root, group } = parts(
            `<defs><clipPath id="c"><rect width="5" height="5"/></clipPath></defs><rect id="r" width="9" height="9" clip-path="url(#c)"/>`,
            undefined,
            "abc",
        );
        expect(group.querySelector(":scope > defs > clipPath").getAttribute("id")).toBe("abc-c");
        expect(group.querySelector("#abc-r").getAttribute("clip-path")).toBe("url(#abc-c)");
        // Exactly two clipPaths now: the authored one and ours.
        expect(root.getElementsByTagName("clipPath").length).toBe(2);
    });

    it("keeps non-clip root attributes on the root, not on the wrapper", () => {
        const { root, group } = parts(
            `<rect width="9" height="9"/>`,
            'width="10" height="10" preserveAspectRatio="xMinYMin slice" fill="none"',
        );
        expect(root.getAttribute("preserveAspectRatio")).toBe("xMinYMin slice");
        expect(root.getAttribute("fill")).toBe("none");
        expect(root.getAttribute("role")).toBe("img");
        expect(root.getAttribute("focusable")).toBe("false");
        expect(group.hasAttribute("fill")).toBe(false);
        expect(group.hasAttribute("role")).toBe(false);
    });

    it("scopes the clip id with the sanitised scope, like every other id", () => {
        const { clip, group } = parts(`<rect width="9" height="9"/>`, undefined, "my scope!/1");
        expect(clip.getAttribute("id")).toBe("my_scope__1-viewbox-clip");
        expect(group.getAttribute("clip-path")).toBe("url(#my_scope__1-viewbox-clip)");
    });

    it("falls back to the default scope name when the scope sanitises to nothing", () => {
        const out = prepareInlineSvg(svg(`<rect width="9" height="9"/>`), "");
        expect(out).not.toBeNull();
        const [clip, group] = Array.from(parseRaw(out.markup).children);
        expect(clip.getAttribute("id")).toBe("svg-viewbox-clip");
        expect(group.getAttribute("clip-path")).toBe("url(#svg-viewbox-clip)");
    });

    it("every id in the output, including the clip id, starts with the scope prefix and is unique", () => {
        const root = parseRaw(
            prepared(
                `<defs><linearGradient id="g"/></defs><g id="a"><rect id="b" width="1" height="1" fill="url(#g)"/></g>`,
                undefined,
                "q",
            ).markup,
        );
        const ids = allIds(root);
        expect(ids).toContain("q-viewbox-clip");
        for (const id of ids) expect(id.startsWith("q-"), id).toBe(true);
        expect(new Set(ids).size).toBe(ids.length);
    });

    it("every url(#...) / #href in the raw output resolves to an id in the raw output", () => {
        const root = parseRaw(
            prepared(
                `<defs><linearGradient id="g"/><clipPath id="c"><rect id="cr" width="2" height="2"/></clipPath></defs>` +
                    `<rect id="a" width="9" height="9" fill="url(#g)" clip-path="url(#c)"/><use href="#a"/>`,
                undefined,
                "z",
            ).markup,
        );
        const ids = new Set(allIds(root));
        let refs = 0;
        for (const el of allElements(root)) {
            for (const attr of Array.from(el.attributes)) {
                for (const m of attr.value.matchAll(/url\(#([^)]+)\)/g)) {
                    refs++;
                    expect(ids.has(m[1]), m[1]).toBe(true);
                }
                if (attr.localName === "href" && attr.value.startsWith("#")) {
                    refs++;
                    expect(ids.has(attr.value.slice(1)), attr.value).toBe(true);
                }
            }
        }
        // fill, clip-path, <use> href, plus the wrapper's own clip-path.
        expect(refs).toBe(4);
    });

    it("shares no id between two different scopes (clip id included)", () => {
        const input = svg(`<defs><linearGradient id="g"/></defs><rect id="a" width="9" height="9" fill="url(#g)"/>`);
        const idsA = allIds(parseRaw(prepareInlineSvg(input, "one").markup));
        const idsB = allIds(parseRaw(prepareInlineSvg(input, "two").markup));
        expect(idsA).toContain("one-viewbox-clip");
        expect(idsB).toContain("two-viewbox-clip");
        expect(idsA.filter((id) => idsB.includes(id))).toEqual([]);
    });

    it("never collides with an authored id: `viewbox-clip` makes the generated id `${scope}-viewbox-clip-2`", () => {
        const { root, clip, group } = parts(
            `<defs><clipPath id="viewbox-clip"><rect width="5" height="5"/></clipPath></defs>` +
                `<rect id="r" width="9" height="9" clip-path="url(#viewbox-clip)"/>`,
            undefined,
            "s1",
        );
        // The authored element keeps the (scoped) id it always had...
        const authored = group.querySelector(":scope > defs > clipPath");
        expect(authored.getAttribute("id")).toBe("s1-viewbox-clip");
        // ...and the authored reference still points at IT, not at the generated clip.
        expect(group.querySelector("#s1-r").getAttribute("clip-path")).toBe("url(#s1-viewbox-clip)");
        // The generated clip takes the next free id.
        expect(clip).not.toBe(authored);
        expect(clip.getAttribute("id")).toBe("s1-viewbox-clip-2");
        expect(group.getAttribute("clip-path")).toBe("url(#s1-viewbox-clip-2)");
        const ids = allIds(root);
        expect(new Set(ids).size).toBe(ids.length);
    });

    it("keeps counting up past taken ids (`-2` taken -> `-3`)", () => {
        const { root, clip, group } = parts(
            `<g id="viewbox-clip"/><g id="viewbox-clip-2"/><rect width="9" height="9"/>`,
            undefined,
            "s1",
        );
        expect(clip.getAttribute("id")).toBe("s1-viewbox-clip-3");
        expect(group.getAttribute("clip-path")).toBe("url(#s1-viewbox-clip-3)");
        const ids = allIds(root);
        expect(ids).toEqual(expect.arrayContaining(["s1-viewbox-clip", "s1-viewbox-clip-2", "s1-viewbox-clip-3"]));
        expect(new Set(ids).size).toBe(ids.length);
    });

    it("picks the base id when only a lookalike (`viewbox-clip-2`) is taken", () => {
        const { clip } = parts(`<g id="viewbox-clip-2"/><rect width="9" height="9"/>`, undefined, "s1");
        expect(clip.getAttribute("id")).toBe("s1-viewbox-clip");
    });

    it("gives an svg with no children the clipPath and an empty wrapper <g> (pinned)", () => {
        const { root, clip, group } = parts("", 'width="100" height="50"', "s1");
        expect(Array.from(root.children).map((c) => c.localName)).toEqual(["clipPath", "g"]);
        expect(clip.getAttribute("id")).toBe("s1-viewbox-clip");
        expect(nums(clip.firstElementChild)).toEqual([0, 0, 100, 50]);
        expect(group.children.length).toBe(0);
        expect(group.getAttribute("clip-path")).toBe("url(#s1-viewbox-clip)");
    });

    it("leaves no comments or stray text as direct children of the root (pinned)", () => {
        const { root, group } = parts(`<!-- hello --><rect width="9" height="9"/>stray text<circle r="2"/>`);
        expect(Array.from(root.children).map((c) => c.localName)).toEqual(["clipPath", "g"]);
        for (const node of Array.from(root.childNodes)) {
            if (node.nodeType === 1) continue;
            expect(node.nodeType, "only whitespace text may sit beside the scaffolding").toBe(3);
            expect(node.textContent.trim()).toBe("");
        }
        // Element content and its order are untouched either way.
        expect(Array.from(group.children).map((c) => c.localName)).toEqual(["rect", "circle"]);
    });

    it("still strips forbidden content, now from inside the wrapper (and nowhere else)", () => {
        const out = prepared(
            `<script>alert(1)</script><g onclick="x()"><image href="http://evil.example/x.png" width="1" height="1"/>` +
                `<foreignObject width="1" height="1"><p xmlns="http://www.w3.org/1999/xhtml">hi</p></foreignObject><rect width="1" height="1" fill="url(http://evil.example/x#a)"/></g>`,
        );
        const root = parseRaw(out.markup);
        expect(Array.from(root.children).map((c) => c.localName)).toEqual(["clipPath", "g"]);
        const names = allElements(root).map((el) => el.localName.toLowerCase());
        for (const bad of ["script", "image", "foreignobject", "p"]) expect(names).not.toContain(bad);
        expect(out.markup).not.toContain("alert");
        expect(out.markup).not.toContain("evil.example");
        for (const el of allElements(root)) {
            for (const attr of Array.from(el.attributes)) {
                expect(attr.name.toLowerCase().startsWith("on"), `${el.localName}@${attr.name}`).toBe(false);
            }
        }
        // Only the scaffolding's own (local) url() reference exists.
        const wrapper = root.children[1];
        expect(wrapper.getAttribute("clip-path")).toBe("url(#s1-viewbox-clip)");
        expect(wrapper.querySelector("rect").hasAttribute("fill")).toBe(false);
    });

    it("never lets the generated clip rect carry anything but its geometry", () => {
        const { clip } = parts(`<rect width="9" height="9"/>`, 'viewBox="1 2 30 40"');
        const names = Array.from(clip.firstElementChild.attributes).map((a) => a.name).sort();
        expect(names).toEqual(["height", "width", "x", "y"]);
    });

    it("is deterministic: the same input and scope give identical markup", () => {
        const input = svg(`<defs><linearGradient id="g"/></defs><rect width="9" height="9" fill="url(#g)"/>`);
        expect(prepareInlineSvg(input, "s1")).toEqual(prepareInlineSvg(input, "s1"));
    });
});

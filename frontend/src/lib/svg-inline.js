// ── inline SVG preparation ─────────────────────────────────────
// Threat model: a vectorized SVG is injected into the app page with {@html},
// so it SHARES the document with the app (unlike <img src=...>, which is
// sandboxed). Two things go wrong when untrusted markup shares the page:
//   * a global <style> restyles the whole UI; class/style tricks can overlay it
//   * ids collide with the page or with other inlined SVGs (and `url(#id)` /
//     `href="#id"` then point at the wrong element, or clobber page lookups)
// plus the usual script / external-resource vectors.
//
// This module is DEFENSE IN DEPTH. The server already sanitizes the SVG; this
// is the second, independent layer that runs in the browser right before
// injection. It never trusts the first layer, and any doubt means "drop it"
// (or return null so the caller falls back to an <img>).
//
// prepareInlineSvg(svgText, scope) -> null | { markup, width, height }
//   null     parse failure, non-SVG root, any <style>, or no usable size
//   markup   serialized root <svg>, width/height removed (CSS sizes it), viewBox
//            guaranteed, every id and its references prefixed with `${scope}-`,
//            and everything drawn clipped to the viewBox: the root's children are
//            a generated <clipPath id="${scope}-viewbox-clip"> (the viewBox rect)
//            followed by one <g clip-path="url(#...)"> wrapping all the original
//            children (browsers clip a root <svg> to its box, not its viewBox,
//            so out-of-viewBox content would otherwise spill into letterbox bands)
//   width/height   the natural pixel size (root width/height, else viewBox)
//
// Notes on the design:
//   * Output is XML-serialized but will be parsed by the HTML parser (innerHTML).
//     So elements outside the SVG namespace are dropped: HTML parsers break out
//     of foreign content on things like <p>/<img>, a classic mXSS route.
//   * Reference values (href, url(...)) are an allowlist: only a bare local
//     `#fragment` / `url(#fragment)` survives. Anything else (whitespace or
//     quote variants, other schemes, relative files) is removed. This is
//     checked on the ORIGINAL value, before any id rewriting.
//   * Pure: works on a detached DOMParser document and returns plain data.

const SVG_NS = "http://www.w3.org/2000/svg";

// Matched on lowercased localName, in any namespace. <style> is not listed:
// its presence makes the whole SVG unusable (null), not merely stripped.
const FORBIDDEN_ELEMENTS = new Set([
    "script", "foreignobject", "iframe", "frame", "frameset", "object", "embed",
    "applet", "image", "img", "audio", "video", "source", "track", "canvas",
    "link", "meta", "base", "form", "input", "button", "select", "textarea",
    "template", "noscript", "noembed", "noframes", "xmp", "plaintext", "math",
    "animate", "animatemotion", "animatetransform", "animatecolor", "set",
    "discard", "handler", "listener",
]);

// Local `#fragment` only: no whitespace, quotes, parens, backslashes.
const BARE_FRAGMENT = /^#[^\s"'()<>\\]+$/;
// Every `url(` occurrence must be exactly `url(#id)` (case-insensitive).
const URL_CALL = /url\s*\(/gi;
const LOCAL_URL = /url\(#([^\s"'()<>\\]+)\)/gi;
// Script-ish / CSS-escape / remote-loading constructs, tested on a copy of the
// value with whitespace and control characters removed. A backslash is rejected
// outright so CSS escapes (`\75rl(`) cannot smuggle a function name past us.
const DANGEROUS_VALUE =
    /javascript:|vbscript:|expression\(|@import|-moz-binding|behavior:|image-set|cross-fade|\\|(^|[^\w-])(image|src|element|paint)\(/i;

const NUMBER = "(?:\\d+(?:\\.\\d+)?|\\.\\d+)";
const PX_LENGTH = new RegExp(`^\\s*(${NUMBER})\\s*(?:px)?\\s*$`, "i");

function parseLength(value) {
    if (value === null) return null;
    const m = PX_LENGTH.exec(value);
    if (!m) return null;
    const n = Number(m[1]);
    return Number.isFinite(n) && n > 0 ? n : null;
}

function parseViewBox(value) {
    if (value === null) return null;
    const parts = value.trim().split(/[\s,]+/);
    if (parts.length !== 4) return null;
    const nums = parts.map(Number);
    if (!nums.every((n) => Number.isFinite(n))) return null;
    return nums[2] > 0 && nums[3] > 0 ? nums : null;
}

function hasOnlyLocalUrls(value) {
    const calls = value.match(URL_CALL)?.length ?? 0;
    const local = value.match(LOCAL_URL)?.length ?? 0;
    return calls === local;
}

function isSafeValue(value) {
    // eslint-disable-next-line no-control-regex
    const squeezed = value.replace(/[\s\u0000-\u001f]/g, "");
    return !DANGEROUS_VALUE.test(squeezed) && hasOnlyLocalUrls(value);
}

function parseSvg(text) {
    if (typeof text !== "string" || text.trim() === "") return null;
    let doc;
    try {
        doc = new DOMParser().parseFromString(text, "image/svg+xml");
    } catch {
        return null;
    }
    // Chrome/Firefox embed a <parsererror>; so does jsdom.
    if (!doc || doc.getElementsByTagName("parsererror").length > 0) return null;
    const root = doc.documentElement;
    if (!root || root.localName !== "svg" || root.namespaceURI !== SVG_NS) return null;
    return root;
}

// A static snapshot (safe to iterate while removing nodes): root, then descendants.
function allElements(root) {
    return [root, ...root.getElementsByTagName("*")];
}

function isHref(attr) {
    return attr.localName.toLowerCase() === "href";
}

// Pass 1: drop forbidden elements/attributes. Returns nothing; mutates `root`.
function sanitize(root) {
    for (const el of allElements(root)) {
        const name = el.localName.toLowerCase();
        if (el !== root && (FORBIDDEN_ELEMENTS.has(name) || el.namespaceURI !== SVG_NS)) {
            el.remove();
            continue;
        }
        for (const attr of Array.from(el.attributes)) {
            const attrName = attr.name.toLowerCase();
            const attrLocal = attr.localName.toLowerCase();
            let drop = false;
            if (attrName.startsWith("on") || attrLocal.startsWith("on")) {
                drop = true;
            } else if (attrLocal === "base" && attr.prefix === "xml") {
                drop = true;
            } else if (attrName === "class") {
                // No <style> is allowed, so a class can only hit the host page's CSS.
                drop = true;
            } else if (el === root && attrName === "style") {
                // The root is a real CSS box on the page (position:fixed overlays etc.).
                drop = true;
            } else if (isHref(attr)) {
                if (!BARE_FRAGMENT.test(attr.value)) {
                    if (name === "use") {
                        el.remove();
                        break;
                    }
                    drop = true;
                }
            } else if (attrName.startsWith("xmlns")) {
                drop = false;
            } else if (!isSafeValue(attr.value)) {
                drop = true;
            }
            if (drop) el.removeAttributeNode(attr);
        }
    }
}

function collectIds(root) {
    const ids = new Set();
    for (const el of allElements(root)) {
        const id = el.getAttribute("id");
        if (id !== null) ids.add(id);
    }
    return ids;
}

// Pass 2: prefix ids and every surviving reference to a known id.
// Dangling references are left untouched (they resolve to nothing either way).
function scopeIds(root, prefix) {
    const ids = collectIds(root);
    for (const el of allElements(root)) {
        for (const attr of Array.from(el.attributes)) {
            if (attr.name === "id") {
                attr.value = prefix + attr.value;
            } else if (isHref(attr)) {
                const id = attr.value.slice(1);
                if (ids.has(id)) attr.value = `#${prefix}${id}`;
            } else if (/url/i.test(attr.value)) {
                attr.value = attr.value.replace(LOCAL_URL, (match, id) =>
                    ids.has(id) ? `url(#${prefix}${id})` : match,
                );
            }
        }
    }
}

// Pass 3: clip everything drawn to the viewBox. A browser clips a root <svg> to
// its BOX, not its viewBox, and the frame's aspect ratio can differ from the
// picture's (letterbox bands), so content drawn outside the viewBox would spill
// into the bands. Wrap all of the root's children in a <g> clipped by a generated
// <clipPath> holding the viewBox rect. Runs after scopeIds, so the generated id
// only has to avoid the already-scoped ones (`-2`, `-3`, ... on collision).
function clipToViewBox(root, prefix, [x, y, w, h]) {
    const doc = root.ownerDocument;
    const make = (name, attrs) => {
        const el = doc.createElementNS(SVG_NS, name);
        for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, String(value));
        return el;
    };

    const taken = collectIds(root);
    const base = `${prefix}viewbox-clip`;
    let id = base;
    for (let n = 2; taken.has(id); n++) id = `${base}-${n}`;

    const clip = make("clipPath", { id });
    clip.append(make("rect", { x, y, width: w, height: h }));
    const group = make("g", { "clip-path": `url(#${id})` });
    group.append(...root.childNodes);
    root.append(clip, group);
}

export function prepareInlineSvg(svgText, scope) {
    const root = parseSvg(svgText);
    if (!root) return null;
    if (allElements(root).some((el) => el.localName.toLowerCase() === "style")) {
        return null;
    }

    const attrWidth = parseLength(root.getAttribute("width"));
    const attrHeight = parseLength(root.getAttribute("height"));
    const viewBox = parseViewBox(root.getAttribute("viewBox"));
    let width, height;
    if (attrWidth !== null && attrHeight !== null) {
        width = attrWidth;
        height = attrHeight;
    } else if (viewBox) {
        width = viewBox[2];
        height = viewBox[3];
    } else {
        return null;
    }

    sanitize(root);
    const safeScope = String(scope ?? "").replace(/[^A-Za-z0-9_-]/g, "_") || "svg";
    scopeIds(root, `${safeScope}-`);

    root.removeAttribute("width");
    root.removeAttribute("height");
    if (!viewBox) root.setAttribute("viewBox", `0 0 ${width} ${height}`);
    clipToViewBox(root, `${safeScope}-`, viewBox ?? [0, 0, width, height]);
    root.setAttribute("role", "img");
    root.setAttribute("focusable", "false");

    return { markup: new XMLSerializer().serializeToString(root), width, height };
}

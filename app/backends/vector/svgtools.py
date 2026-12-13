"""Pure SVG helpers for vectorizer backends: no torch, no GPU.

The model sees a square, gray-padded canvas and answers with raw text. These helpers
prepare that input, pull the SVG out of the reply, make it safe to serve to browsers,
crop it back to the source aspect ratio and render a PNG preview.
"""

import math
import re
import xml.etree.ElementTree as ET

import resvg_py
from PIL import Image, ImageOps

from . import VectorizationFailed

PAD_SIZE = 2048
PAD_COLOR = (127, 127, 127)

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
XML_NS = "http://www.w3.org/XML/1998/namespace"

# So serialised output says `xlink:href`, never `ns1:href`.
ET.register_namespace("xlink", XLINK_NS)

_SVG_BLOCK = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
_DTD = re.compile(r"<!\s*(?:doctype|entity)", re.IGNORECASE)

# Active, embedding or animating elements. Animation can rewrite href to javascript:.
_FORBIDDEN_TAGS = frozenset(
    {
        "script",
        "foreignobject",
        "iframe",
        "object",
        "embed",
        "image",
        "audio",
        "video",
        "animate",
        "animatecolor",
        "animatetransform",
        "animatemotion",
        "set",
    }
)
_ALLOWED_ATTR_NAMESPACES = frozenset({"", XLINK_NS, XML_NS})
# `xml:base` would re-base relative references; only these `xml:` attributes are harmless.
_ALLOWED_XML_ATTRS = frozenset({"space", "lang"})

_STRIPPED_CHARS = re.compile(r"[\x00-\x20\x7f-\x9f]")
_CSS_FETCH = re.compile(r"@import|image-set\s*\(|\bsrc\s*\(|\\", re.IGNORECASE)
_URL_OPEN = re.compile(r"url\s*\(", re.IGNORECASE)
_URL_FRAGMENT = re.compile(
    r"""url\s*\(\s*(?:'#[^'()]*'|"#[^"()]*"|#[^'"()\s]*)\s*\)""", re.IGNORECASE
)
_PLAIN_LENGTH = re.compile(r"\s*(\d+(?:\.\d+)?)(?:px)?\s*")


def prepare_input(image: Image.Image, pad_size: int = PAD_SIZE) -> Image.Image:
    """Return `image` as an upright RGB `pad_size` square, gray-padded and centred.

    Transparency is flattened onto white (a plain RGB convert would turn transparent
    pixels black) and EXIF rotation is applied first so the model sees the image as
    displayed. The input image is never modified.
    """
    upright = ImageOps.exif_transpose(image)
    rgba = upright.convert("RGBA")
    flat = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    flat.alpha_composite(rgba)
    return ImageOps.pad(
        flat.convert("RGB"),
        (pad_size, pad_size),
        method=Image.Resampling.BICUBIC,
        color=PAD_COLOR,
        centering=(0.5, 0.5),
    )


def pad_geometry(width: int, height: int, pad_size: int = PAD_SIZE) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) of the source inside the padded square.

    Mirrors Pillow's `ImageOps.pad` (contain-sizing, then centred paste) so the box
    matches what `prepare_input` really produces.
    """
    if width / height > 1:
        w, h = pad_size, round(height / width * pad_size)
    elif width / height < 1:
        w, h = round(width / height * pad_size), pad_size
    else:
        w, h = pad_size, pad_size
    return round((pad_size - w) * 0.5), round((pad_size - h) * 0.5), w, h


def extract_svg(raw: str) -> str:
    """Return the first `<svg>...</svg>` block of the model's raw text.

    Models wrap the answer in prose, markdown fences or end-of-turn tokens; a missing
    closing tag means generation was cut off.
    """
    match = _SVG_BLOCK.search(raw)
    if match is None:
        raise VectorizationFailed(
            "the model output contains no complete <svg> block (output incomplete or truncated)"
        )
    return match.group(0)


def sanitize_svg(svg: str) -> str:
    """Return `svg` re-serialised with everything active or external removed.

    The text is untrusted model output that browsers will render, so only an allowlist
    of namespaces survives and anything that can run code or fetch a resource is
    dropped: scripts, embeds, animation, event handlers, non-fragment hrefs and urls.
    """
    if _DTD.search(svg):
        raise VectorizationFailed("SVG contains a DOCTYPE or ENTITY declaration")
    root = _parse(svg.strip())
    if root.tag not in ("svg", f"{{{SVG_NS}}}svg"):
        raise VectorizationFailed("output root element is not <svg>")
    if root.tag == "svg":
        _qualify(root)
    _clean_attributes(root)
    try:
        _clean_children(root)
        return _serialize(root)
    except RecursionError:
        raise VectorizationFailed("SVG is nested too deeply") from None


def fit_to_source(svg: str, source_width: int, source_height: int, pad_size: int = PAD_SIZE) -> str:
    """Crop the SVG's viewBox to the source image's area of the padded canvas.

    The model draws on the padded square canvas; the gray padding has no counterpart in
    the source, so the viewBox is cut back to its aspect ratio and width/height are set
    to the source size.
    """
    root = _parse(svg)
    min_x, min_y, box_w, box_h = _canvas_box(root)
    x, y, w, h = pad_geometry(source_width, source_height, pad_size)
    scale_x, scale_y = box_w / pad_size, box_h / pad_size
    box = (min_x + x * scale_x, min_y + y * scale_y, w * scale_x, h * scale_y)
    root.set("viewBox", " ".join(_number(v) for v in box))
    root.set("width", str(source_width))
    root.set("height", str(source_height))
    return _serialize(root)


def render_preview(svg: str, max_edge: int = 1024) -> bytes:
    """Render the SVG to PNG bytes whose longest edge is `max_edge` pixels."""
    if isinstance(max_edge, bool) or not isinstance(max_edge, int) or max_edge <= 0:
        raise ValueError(f"max_edge must be a positive integer, got {max_edge!r}")
    try:
        # A square target box makes resvg fit the SVG inside it, keeping its aspect.
        return bytes(resvg_py.svg_to_bytes(svg_string=svg, width=max_edge, height=max_edge))
    except ValueError as exc:
        raise VectorizationFailed(f"SVG could not be rendered: {exc}") from exc


def _parse(text: str) -> ET.Element:
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        raise VectorizationFailed(f"SVG is not well-formed XML: {exc}") from exc


def _serialize(root: ET.Element) -> str:
    """Serialise with SVG as the default namespace.

    ElementTree's `default_namespace` refuses plain attribute names, so SVG tags are
    made namespace-less and `xmlns` is written by hand (otherwise every tag is `ns0:`).
    """
    prefix = f"{{{SVG_NS}}}"
    for elem in root.iter():
        elem.tag = elem.tag.removeprefix(prefix)
    root.set("xmlns", SVG_NS)
    try:
        return ET.tostring(root, encoding="unicode")
    except RecursionError:
        raise VectorizationFailed("SVG is nested too deeply") from None


def _qualify(root: ET.Element) -> None:
    """Put namespace-less elements in the SVG namespace; browsers and resvg need it."""
    for elem in root.iter():
        if not elem.tag.startswith("{"):
            elem.tag = f"{{{SVG_NS}}}{elem.tag}"


def _split(name: str) -> tuple[str, str]:
    """Split a Clark-notation name into (namespace, lowercased local name)."""
    namespace, _, local = name.rpartition("}")
    return namespace.lstrip("{"), local.lower()


def _clean_children(parent: ET.Element) -> None:
    """Drop forbidden children (keeping their tail text) and clean the rest."""
    last_kept = None
    for child in list(parent):
        if _is_forbidden(child):
            parent.remove(child)
            if child.tail and last_kept is not None:
                last_kept.tail = (last_kept.tail or "") + child.tail
            elif child.tail:
                parent.text = (parent.text or "") + child.tail
            continue
        _clean_attributes(child)
        _clean_children(child)
        last_kept = child


def _is_forbidden(elem: ET.Element) -> bool:
    namespace, local = _split(elem.tag)
    if namespace != SVG_NS or local in _FORBIDDEN_TAGS:
        return True
    return local == "style" and not _is_safe_css("".join(elem.itertext()))


def _clean_attributes(elem: ET.Element) -> None:
    for name, value in list(elem.attrib.items()):
        if not _is_safe_attribute(name, value):
            del elem.attrib[name]


def _is_safe_attribute(name: str, value: str) -> bool:
    namespace, local = _split(name)
    if namespace not in _ALLOWED_ATTR_NAMESPACES or local.startswith("on"):
        return False
    if namespace == XML_NS and local not in _ALLOWED_XML_ATTRS:
        return False
    if local == "href":
        # Browsers ignore whitespace/control characters inside a scheme (`java\tscript:`).
        return _STRIPPED_CHARS.sub("", value).startswith("#")
    return _is_safe_css(value)


def _is_safe_css(text: str) -> bool:
    """True when `text` fetches nothing: only `url(#fragment)` references are allowed.

    Backslashes are refused outright because CSS escapes can spell `url(` or `@import`.
    """
    if _CSS_FETCH.search(text):
        return False
    return len(_URL_OPEN.findall(text)) == len(_URL_FRAGMENT.findall(text))


def _canvas_box(root: ET.Element) -> tuple[float, float, float, float]:
    """The canvas rectangle the model drew on: viewBox, else width/height."""
    view_box = root.get("viewBox")
    if view_box is not None:
        try:
            min_x, min_y, width, height = (float(v) for v in re.split(r"[\s,]+", view_box.strip()))
        except ValueError:
            raise VectorizationFailed(f"unusable viewBox {view_box!r}") from None
    else:
        sizes = [_PLAIN_LENGTH.fullmatch(root.get(attr, "")) for attr in ("width", "height")]
        if not all(sizes):
            raise VectorizationFailed("SVG has neither a viewBox nor a plain width and height")
        min_x, min_y, width, height = 0.0, 0.0, float(sizes[0][1]), float(sizes[1][1])
    if not all(math.isfinite(v) for v in (min_x, min_y, width, height)) or width <= 0 or height <= 0:
        raise VectorizationFailed("SVG canvas has no usable size")
    return min_x, min_y, width, height


def _number(value: float) -> str:
    """Compact number: at most three decimals, no trailing zeros."""
    rounded = round(value, 3) + 0.0  # + 0.0 turns -0.0 into 0.0
    return f"{rounded:.3f}".rstrip("0").rstrip(".")

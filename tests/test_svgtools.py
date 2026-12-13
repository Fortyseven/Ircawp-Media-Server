"""Pure SVG helpers for the vectorizer backend (torch-free, GPU-free).

Covers app/backends/vector/svgtools.py: input padding + geometry, SVG extraction from
raw model text, sanitising for browser delivery, cropping the model's square canvas
back to the source aspect, and PNG preview rendering. Model inference is not exercised
here and remains unverified by this file.
"""

import re
import unittest
import xml.etree.ElementTree as ET
from io import BytesIO
from xml.sax.saxutils import escape

from PIL import Image, ImageChops

from app.backends.vector import VectorizationFailed
from app.backends.vector import svgtools
from app.backends.vector.svgtools import (
    PAD_SIZE,
    extract_svg,
    fit_to_source,
    pad_geometry,
    prepare_input,
    render_preview,
    sanitize_svg,
)

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
GRAY = (127, 127, 127)
WHITE = (255, 255, 255)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _q(tag):
    return f"{{{SVG_NS}}}{tag}"


def _local(name):
    return name.rsplit("}", 1)[-1] if isinstance(name, str) else ""


def _doc(body, root_attrs='viewBox="0 0 100 100"'):
    return f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" {root_attrs}>{body}</svg>'


def _all_attrs(root):
    for elem in root.iter():
        for name, value in elem.attrib.items():
            yield elem, name, value


def _find_by_local(root, name):
    return [e for e in root.iter() if _local(e.tag) == name]


def _close(a, b, tol=2):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def _non_fill_bbox(image, fill=GRAY):
    """Bounding box (l, t, r, b) of pixels that differ from the fill colour."""
    return ImageChops.difference(image, Image.new("RGB", image.size, fill)).getbbox()


def _with_exif_orientation(image, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = BytesIO()
    image.save(buffer, format="PNG", exif=exif)
    buffer.seek(0)
    loaded = Image.open(buffer)
    loaded.load()
    return loaded


class ModuleSurfaceTests(unittest.TestCase):
    def test_pad_size_constant(self):
        self.assertEqual(PAD_SIZE, 2048)
        self.assertEqual(svgtools.PAD_SIZE, 2048)

    def test_vectorization_failed_is_a_runtime_error(self):
        self.assertTrue(issubclass(VectorizationFailed, RuntimeError))
        with self.assertRaises(RuntimeError):
            raise VectorizationFailed("boom")


class PrepareInputTests(unittest.TestCase):
    def test_transparent_pixels_become_white_not_black(self):
        image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        out = prepare_input(image, pad_size=16)
        self.assertEqual(out.getpixel((8, 8)), WHITE)
        self.assertEqual(out.getpixel((0, 0)), WHITE)

    def test_transparent_pixel_colour_does_not_leak(self):
        # Fully transparent red must flatten to white, not red (naive convert("RGB")).
        image = Image.new("RGBA", (16, 16), (255, 0, 0, 0))
        out = prepare_input(image, pad_size=16)
        self.assertEqual(out.getpixel((8, 8)), WHITE)

    def test_opaque_pixels_are_kept_and_transparent_ones_flattened_side_by_side(self):
        image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        image.paste((255, 0, 0, 255), (0, 0, 8, 16))
        out = prepare_input(image, pad_size=16)
        self.assertEqual(out.getpixel((2, 8)), (255, 0, 0))
        self.assertEqual(out.getpixel((13, 8)), WHITE)

    def test_semi_transparent_black_blends_with_white(self):
        image = Image.new("RGBA", (16, 16), (0, 0, 0, 128))
        out = prepare_input(image, pad_size=16)
        self.assertTrue(_close(out.getpixel((8, 8)), (127, 127, 127), tol=2))

    def test_la_image_transparency_becomes_white(self):
        image = Image.new("LA", (16, 16), (0, 0))
        out = prepare_input(image, pad_size=16)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((8, 8)), WHITE)

    def test_opaque_la_image_keeps_its_gray(self):
        image = Image.new("LA", (16, 16), (100, 255))
        out = prepare_input(image, pad_size=16)
        self.assertEqual(out.getpixel((8, 8)), (100, 100, 100))

    def test_palette_image_with_transparency_becomes_white(self):
        image = Image.new("P", (16, 16), 0)
        image.putpalette([0, 0, 0, 255, 0, 0])
        image.paste(1, (0, 0, 8, 16))
        image.info["transparency"] = 0
        out = prepare_input(image, pad_size=16)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((2, 8)), (255, 0, 0))
        self.assertEqual(out.getpixel((13, 8)), WHITE)

    def test_exif_orientation_6_swaps_dimensions_before_padding(self):
        # 200x100, left half red / right half blue. Orientation 6 = rotate 90 CW for
        # display, so the displayed image is 100x200 with red on top and blue below.
        source = Image.new("RGB", (200, 100), (0, 0, 255))
        source.paste((255, 0, 0), (0, 0, 100, 100))
        image = _with_exif_orientation(source, 6)
        self.assertEqual(image.getexif().get(0x0112), 6, "test fixture lost its EXIF tag")

        out = prepare_input(image, pad_size=400)

        self.assertEqual(out.size, (400, 400))
        # Portrait content (100x200 -> 200x400) is centred horizontally, full height.
        self.assertEqual(_non_fill_bbox(out), (100, 0, 300, 400))
        self.assertEqual(_non_fill_bbox(out), (lambda x, y, w, h: (x, y, x + w, y + h))(
            *pad_geometry(100, 200, 400)
        ))
        self.assertTrue(_close(out.getpixel((200, 50)), (255, 0, 0)))
        self.assertTrue(_close(out.getpixel((200, 350)), (0, 0, 255)))

    def test_image_without_exif_is_not_rotated(self):
        source = Image.new("RGB", (200, 100), WHITE)
        out = prepare_input(source, pad_size=400)
        # Landscape stays landscape: full width, centred vertically.
        self.assertEqual(_non_fill_bbox(out), (0, 100, 400, 300))

    def test_non_square_input_gets_gray_padding_and_centred_content(self):
        image = Image.new("RGB", (64, 32), (255, 0, 0))
        out = prepare_input(image, pad_size=64)
        for corner in [(0, 0), (63, 0), (0, 63), (63, 63)]:
            self.assertEqual(out.getpixel(corner), GRAY, corner)
        self.assertEqual(out.getpixel((32, 32)), (255, 0, 0))
        self.assertEqual(_non_fill_bbox(out), (0, 16, 64, 48))

    def test_tall_input_pads_left_and_right(self):
        image = Image.new("RGB", (32, 64), (0, 255, 0))
        out = prepare_input(image, pad_size=64)
        self.assertEqual(out.getpixel((0, 32)), GRAY)
        self.assertEqual(out.getpixel((63, 32)), GRAY)
        self.assertEqual(out.getpixel((32, 32)), (0, 255, 0))
        self.assertEqual(_non_fill_bbox(out), (16, 0, 48, 64))

    def test_default_pad_size_is_2048_square_rgb(self):
        out = prepare_input(Image.new("RGB", (100, 50), WHITE))
        self.assertEqual(out.size, (PAD_SIZE, PAD_SIZE))
        self.assertEqual(out.mode, "RGB")

    def test_output_is_always_rgb_and_exactly_pad_by_pad(self):
        modes = ["RGB", "RGBA", "L", "LA", "P", "1"]
        for mode in modes:
            for size in [(10, 10), (30, 10), (10, 30), (3, 1)]:
                with self.subTest(mode=mode, size=size):
                    out = prepare_input(Image.new(mode, size), pad_size=64)
                    self.assertEqual(out.mode, "RGB")
                    self.assertEqual(out.size, (64, 64))

    def test_input_image_is_not_mutated(self):
        image = Image.new("RGBA", (30, 20), (10, 20, 30, 0))
        image.paste((200, 100, 50, 255), (0, 0, 15, 20))
        before = (image.mode, image.size, image.tobytes())
        prepare_input(image, pad_size=64)
        self.assertEqual((image.mode, image.size, image.tobytes()), before)

    def test_exif_tagged_input_is_not_mutated(self):
        image = _with_exif_orientation(Image.new("RGB", (40, 20), (1, 2, 3)), 6)
        before = (image.mode, image.size, image.tobytes())
        prepare_input(image, pad_size=64)
        self.assertEqual((image.mode, image.size, image.tobytes()), before)


class PadGeometryTests(unittest.TestCase):
    SIZES = [
        (1000, 600),
        (600, 1000),
        (2048, 2048),
        (512, 512),
        (3000, 1500),
        (640, 384),
        (1, 1),
        (7, 3),
    ]

    def _oracle(self, width, height, pad_size):
        image = Image.new("RGB", (width, height), WHITE)
        out = prepare_input(image, pad_size=pad_size)
        self.assertEqual(out.size, (pad_size, pad_size))
        return _non_fill_bbox(out)

    def test_matches_prepare_input_for_many_sizes(self):
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                x, y, w, h = pad_geometry(width, height)
                self.assertEqual(self._oracle(width, height, PAD_SIZE), (x, y, x + w, y + h))

    def test_matches_prepare_input_with_custom_pad_size(self):
        for width, height in [(100, 50), (50, 100), (64, 64), (7, 3), (5, 11)]:
            with self.subTest(size=(width, height)):
                x, y, w, h = pad_geometry(width, height, 256)
                self.assertEqual(self._oracle(width, height, 256), (x, y, x + w, y + h))

    def test_returns_four_ints_inside_the_square(self):
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                geometry = pad_geometry(width, height)
                self.assertEqual(len(geometry), 4)
                self.assertTrue(all(isinstance(v, int) for v in geometry))
                x, y, w, h = geometry
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertGreater(w, 0)
                self.assertGreater(h, 0)
                self.assertLessEqual(x + w, PAD_SIZE)
                self.assertLessEqual(y + h, PAD_SIZE)

    def test_longest_side_fills_the_square(self):
        x, y, w, h = pad_geometry(1000, 600)
        self.assertEqual((x, w), (0, PAD_SIZE))
        x, y, w, h = pad_geometry(600, 1000)
        self.assertEqual((y, h), (0, PAD_SIZE))

    def test_square_source_fills_everything(self):
        self.assertEqual(pad_geometry(512, 512), (0, 0, PAD_SIZE, PAD_SIZE))


class ExtractSvgTests(unittest.TestCase):
    SVG = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'
        '<path d="M0 0L10 10" fill="red"/></svg>'
    )

    def test_clean_svg_is_returned_unchanged(self):
        self.assertEqual(extract_svg(self.SVG), self.SVG)

    def test_prose_around_the_block_is_dropped(self):
        raw = f"Sure, here is your vector:\n\n{self.SVG}\n\nLet me know if you want changes."
        self.assertEqual(extract_svg(raw), self.SVG)

    def test_markdown_fences_are_dropped(self):
        for tag in ["svg", "xml", ""]:
            with self.subTest(fence=tag):
                raw = f"```{tag}\n{self.SVG}\n```"
                self.assertEqual(extract_svg(raw), self.SVG)

    def test_trailing_end_of_sentence_tokens_are_dropped(self):
        for token in ["<|im_end|>", "</s>", "<|endoftext|>", "<eos>"]:
            with self.subTest(token=token):
                self.assertEqual(extract_svg(self.SVG + token), self.SVG)

    def test_multiline_block_is_matched(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg"\n     viewBox="0 0 10 10">\n'
            '  <rect width="10"\n        height="10"/>\n</svg>'
        )
        self.assertEqual(extract_svg(f"intro\n{svg}\noutro"), svg)

    def test_first_of_two_blocks_wins(self):
        second = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="1"/></svg>'
        self.assertEqual(extract_svg(f"{self.SVG}\nand another:\n{second}"), self.SVG)

    def test_truncated_output_raises_with_a_helpful_message(self):
        raw = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><path d="M0 0L5'
        with self.assertRaisesRegex(VectorizationFailed, r"(?i)incomplete|truncat"):
            extract_svg(raw)

    def test_truncated_inside_fence_raises(self):
        raw = "```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\"><g><path d=\"M0 0"
        with self.assertRaisesRegex(VectorizationFailed, r"(?i)incomplete|truncat"):
            extract_svg(raw)

    def test_empty_and_blank_output_raise(self):
        for raw in ["", "   \n\t  "]:
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(VectorizationFailed, r"(?i)incomplete|truncat"):
                    extract_svg(raw)

    def test_prose_without_svg_raises(self):
        with self.assertRaisesRegex(VectorizationFailed, r"(?i)incomplete|truncat"):
            extract_svg("I'm sorry, I can't turn that into a vector graphic.")

    def test_closing_tag_without_opening_raises(self):
        with self.assertRaises(VectorizationFailed):
            extract_svg("<path d='M0 0'/></svg>")


class SanitizeKeepTests(unittest.TestCase):
    def test_serialises_to_wellformed_svg_with_default_namespace(self):
        out = sanitize_svg(_doc('<rect width="10" height="10"/>'))
        self.assertIsInstance(out, str)
        root = ET.fromstring(out)
        self.assertEqual(root.tag, _q("svg"))
        self.assertNotIn("ns0:", out)
        self.assertIn(f'xmlns="{SVG_NS}"', out)

    def test_basic_shapes_defs_gradients_and_groups_survive(self):
        body = (
            "<defs>"
            '<linearGradient id="grad"><stop offset="0" stop-color="#f00"/>'
            '<stop offset="1" stop-color="#00f"/></linearGradient>'
            "</defs>"
            '<g id="layer1"><path d="M0 0L10 10" fill="url(#grad)" stroke="#000" stroke-width="2"/>'
            '<rect x="1" y="2" width="30" height="40" opacity="0.5"/>'
            '<circle cx="5" cy="5" r="3" fill="#abcdef"/></g>'
        )
        root = ET.fromstring(sanitize_svg(_doc(body)))
        self.assertEqual(len(root.findall(f".//{_q('defs')}")), 1)
        self.assertEqual(len(root.findall(f".//{_q('linearGradient')}")), 1)
        self.assertEqual(len(root.findall(f".//{_q('stop')}")), 2)
        group = root.find(f".//{_q('g')}")
        self.assertEqual(group.get("id"), "layer1")
        path = root.find(f".//{_q('path')}")
        self.assertEqual(path.get("d"), "M0 0L10 10")
        self.assertEqual(path.get("fill"), "url(#grad)")
        self.assertEqual(path.get("stroke"), "#000")
        self.assertEqual(path.get("stroke-width"), "2")
        rect = root.find(f".//{_q('rect')}")
        self.assertEqual((rect.get("x"), rect.get("width"), rect.get("opacity")), ("1", "30", "0.5"))
        circle = root.find(f".//{_q('circle')}")
        self.assertEqual((circle.get("r"), circle.get("fill")), ("3", "#abcdef"))

    def test_text_content_survives(self):
        root = ET.fromstring(sanitize_svg(_doc('<text x="1" y="2">Hello <tspan>big</tspan> world</text>')))
        text = root.find(f".//{_q('text')}")
        self.assertEqual("".join(text.itertext()), "Hello big world")

    def test_fragment_references_survive(self):
        body = (
            '<defs><path id="glyph" d="M0 0L1 1"/><path id="frag" d="M2 2L3 3"/></defs>'
            '<use href="#glyph"/><use xlink:href="#frag"/>'
        )
        out = sanitize_svg(_doc(body))
        root = ET.fromstring(out)
        uses = root.findall(f".//{_q('use')}")
        self.assertEqual(len(uses), 2)
        self.assertEqual(uses[0].get("href"), "#glyph")
        self.assertEqual(uses[1].get(f"{{{XLINK_NS}}}href"), "#frag")
        self.assertIn("xlink:href", out)
        self.assertNotIn("ns1:", out)

    def test_inline_style_attribute_survives(self):
        root = ET.fromstring(sanitize_svg(_doc('<rect style="fill:#fff;stroke:#000" width="1" height="1"/>')))
        rect = root.find(f".//{_q('rect')}")
        self.assertEqual(rect.get("style"), "fill:#fff;stroke:#000")

    def test_style_element_with_plain_css_survives(self):
        css = ".a{fill:#f00}.b{stroke:#00f;stroke-width:2}"
        root = ET.fromstring(sanitize_svg(_doc(f'<style>{css}</style><rect class="a" width="1" height="1"/>')))
        style = root.find(f".//{_q('style')}")
        self.assertIsNotNone(style)
        self.assertEqual(style.text.strip(), css)
        self.assertEqual(root.find(f".//{_q('rect')}").get("class"), "a")

    def test_style_element_may_reference_fragments(self):
        css = ".a{fill:url(#grad)}"
        root = ET.fromstring(sanitize_svg(_doc(f"<style>{css}</style>")))
        self.assertEqual(root.find(f".//{_q('style')}").text.strip(), css)

    def test_style_element_in_cdata_survives(self):
        root = ET.fromstring(sanitize_svg(_doc("<style><![CDATA[ .a > .b { fill: red } ]]></style>")))
        self.assertIn(".a > .b { fill: red }", root.find(f".//{_q('style')}").text)

    def test_fragment_url_variants_survive(self):
        for value in ["url(#grad)", "url('#grad')", 'url("#grad")']:
            with self.subTest(value=value):
                # The value is escaped as an XML attribute (a bare `"` would be malformed XML);
                # the parser decodes it back, so the sanitized attribute equals `value`.
                root = ET.fromstring(sanitize_svg(_doc(f'<rect fill="{escape(value, {chr(34): "&quot;"})}" width="1" height="1"/>')))
                self.assertEqual(root.find(f".//{_q('rect')}").get("fill"), value)

    def test_root_attributes_survive(self):
        root = ET.fromstring(sanitize_svg(_doc("", 'viewBox="0 0 1024 1024" width="512" height="512"')))
        self.assertEqual(root.get("viewBox"), "0 0 1024 1024")
        self.assertEqual((root.get("width"), root.get("height")), ("512", "512"))

    def test_root_without_xmlns_is_accepted(self):
        out = sanitize_svg('<svg viewBox="0 0 10 10"><rect width="1" height="1"/></svg>')
        root = ET.fromstring(out)
        self.assertEqual(_local(root.tag), "svg")
        self.assertEqual(len(_find_by_local(root, "rect")), 1)

    def test_prefixed_svg_namespace_is_accepted(self):
        out = sanitize_svg(
            f'<svg:svg xmlns:svg="{SVG_NS}" viewBox="0 0 1 1"><svg:rect width="1" height="1"/></svg:svg>'
        )
        root = ET.fromstring(out)
        self.assertEqual(root.tag, _q("svg"))
        self.assertEqual(len(root.findall(f".//{_q('rect')}")), 1)

    def test_output_is_idempotent(self):
        body = '<g id="a"><path d="M0 0" fill="url(#g)"/><use xlink:href="#a"/><text>t</text></g>'
        once = sanitize_svg(_doc(body))
        self.assertEqual(sanitize_svg(once), once)


class SanitizeRemoveTests(unittest.TestCase):
    ACTIVE_TAGS = [
        "script",
        "foreignObject",
        "iframe",
        "object",
        "embed",
        "image",
        "audio",
        "video",
        "animate",
        "animateTransform",
        "animateMotion",
        "set",
    ]

    def test_active_elements_are_removed_with_their_subtree(self):
        for tag in self.ACTIVE_TAGS:
            with self.subTest(tag=tag):
                body = (
                    '<rect id="before" width="1" height="1"/>'
                    f'<{tag} href="#x"><path id="inner" d="M0 0"/>payload-text</{tag}>'
                    '<circle id="after" r="1"/>'
                )
                out = sanitize_svg(_doc(body))
                root = ET.fromstring(out)
                self.assertEqual(_find_by_local(root, tag), [])
                self.assertFalse([e for e in root.iter() if e.get("id") == "inner"])
                self.assertNotIn("payload-text", out)

    def test_removing_an_element_keeps_its_siblings(self):
        body = (
            '<g id="wrap"><rect id="a" width="1" height="1"/>'
            '<script>alert(1)</script>'
            '<circle id="b" r="1"/><foreignObject><div>x</div></foreignObject><path id="c" d="M0 0"/></g>'
        )
        out = sanitize_svg(_doc(body))
        root = ET.fromstring(out)
        wrap = root.find(f".//{_q('g')}")
        self.assertEqual([c.get("id") for c in wrap], ["a", "b", "c"])
        self.assertNotIn("alert", out)

    def test_script_nested_deeply_is_removed(self):
        body = '<g><g><g><script>alert(1)</script><rect id="keep" width="1" height="1"/></g></g></g>'
        out = sanitize_svg(_doc(body))
        root = ET.fromstring(out)
        self.assertEqual(_find_by_local(root, "script"), [])
        self.assertEqual(len(_find_by_local(root, "rect")), 1)

    def test_smil_set_cannot_rewrite_href_to_javascript(self):
        body = (
            '<a href="#safe"><rect width="1" height="1"/>'
            '<set attributeName="href" to="javascript:alert(1)"/>'
            '<animate attributeName="href" values="javascript:alert(2)"/></a>'
        )
        out = sanitize_svg(_doc(body))
        self.assertNotIn("javascript", out.lower())
        root = ET.fromstring(out)
        self.assertEqual(_find_by_local(root, "set"), [])
        self.assertEqual(_find_by_local(root, "animate"), [])

    def test_prefixed_forms_are_removed_too(self):
        out = sanitize_svg(
            f'<svg:svg xmlns:svg="{SVG_NS}" viewBox="0 0 1 1">'
            '<svg:script>alert(1)</svg:script>'
            '<svg:foreignObject><svg:rect id="inner"/></svg:foreignObject>'
            '<svg:rect id="keep" width="1" height="1"/></svg:svg>'
        )
        root = ET.fromstring(out)
        self.assertEqual(_find_by_local(root, "script"), [])
        self.assertEqual(_find_by_local(root, "foreignObject"), [])
        self.assertEqual([e.get("id") for e in _find_by_local(root, "rect")], ["keep"])
        self.assertNotIn("alert", out)

    def test_prefixed_declaration_on_inner_element_is_removed(self):
        out = sanitize_svg(
            f'<svg xmlns="{SVG_NS}"><s:script xmlns:s="{SVG_NS}">alert(1)</s:script><rect id="keep"/></svg>'
        )
        self.assertNotIn("alert", out)
        self.assertEqual([e.get("id") for e in _find_by_local(ET.fromstring(out), "rect")], ["keep"])

    def test_event_handler_attributes_are_removed_case_insensitively(self):
        body = (
            '<rect onclick="alert(1)" ONCLICK="alert(2)" OnMouseOver="alert(3)" '
            'onload="alert(4)" onfocusin="alert(5)" width="1" height="1" fill="red"/>'
            '<g onbegin="alert(6)"><circle r="1"/></g>'
        )
        out = sanitize_svg(_doc(body, 'viewBox="0 0 1 1" onload="alert(7)"'))
        root = ET.fromstring(out)
        for _elem, name, _value in _all_attrs(root):
            self.assertFalse(_local(name).lower().startswith("on"), name)
        self.assertNotIn("alert", out)
        rect = root.find(f".//{_q('rect')}")
        self.assertEqual((rect.get("width"), rect.get("fill")), ("1", "red"))
        self.assertEqual(root.get("viewBox"), "0 0 1 1")

    def test_non_fragment_hrefs_are_removed(self):
        values = [
            "https://evil.example/x.svg",
            "http://evil.example/x.svg",
            "//evil.example/x.svg",
            "javascript:alert(1)",
            "data:image/svg+xml;base64,PHN2Zz4=",
            "JaVaScRiPt:alert(1)",
            "  javascript:alert(1)",
            "&#9;javascript:alert(1)",
            "&#10;javascript:alert(1)",
            "java&#9;script:alert(1)",
            "&#32;&#9;&#10;JAVASCRIPT:alert(1)",
            "file:///etc/passwd",
            "relative/path.svg",
        ]
        for value in values:
            for attr in ["href", "xlink:href"]:
                with self.subTest(attr=attr, value=value):
                    out = sanitize_svg(_doc(f'<a {attr}="{value}"><rect width="1" height="1"/></a>'))
                    root = ET.fromstring(out)
                    for _elem, name, val in _all_attrs(root):
                        if _local(name) == "href":
                            self.fail(f"non-fragment href survived: {name}={val!r}")
                    self.assertNotIn("evil.example", out)
                    self.assertNotIn("javascript", out.lower())

    def test_use_with_external_href_loses_the_reference(self):
        out = sanitize_svg(_doc('<use href="https://evil.example/s.svg#a" xlink:href="javascript:alert(1)"/>'))
        self.assertNotIn("evil.example", out)
        self.assertNotIn("javascript", out)

    def test_fragment_href_next_to_bad_href_is_kept(self):
        out = sanitize_svg(_doc('<use href="#ok" xlink:href="https://evil.example/x"/>'))
        root = ET.fromstring(out)
        use = root.find(f".//{_q('use')}")
        self.assertEqual(use.get("href"), "#ok")
        self.assertNotIn("evil.example", out)

    def test_non_fragment_url_in_attribute_values_is_removed(self):
        values = [
            "url(https://evil.example/x)",
            "url(http://evil.example/x)",
            "url('https://evil.example/x')",
            'url("//evil.example/x")',
            "URL(https://evil.example/x)",
            "url( https://evil.example/x )",
            "url(data:image/svg+xml;base64,AAAA)",
        ]
        for attr in ["fill", "stroke", "filter", "clip-path", "mask"]:
            for value in values:
                with self.subTest(attr=attr, value=value):
                    # Escaped as an XML attribute: a bare `"` inside `attr="..."` is malformed XML.
                    escaped = escape(value, {chr(34): "&quot;"})
                    out = sanitize_svg(_doc(f'<rect {attr}="{escaped}" width="1" height="1"/>'))
                    self.assertNotIn("evil.example", out)
                    self.assertNotIn("data:image", out)
                    self.assertEqual(len(_find_by_local(ET.fromstring(out), "rect")), 1)

    def test_non_fragment_url_in_inline_style_is_removed(self):
        values = [
            "background:url(//cdn.example/x)",
            "fill:#fff;background:url(https://cdn.example/x)",
            "fill:url('http://cdn.example/x')",
            "FILL:URL(http://cdn.example/x)",
        ]
        for value in values:
            with self.subTest(value=value):
                out = sanitize_svg(_doc(f'<rect style="{value}" width="1" height="1"/>'))
                self.assertNotIn("cdn.example", out)
                self.assertEqual(len(_find_by_local(ET.fromstring(out), "rect")), 1)

    def test_style_elements_with_imports_or_external_urls_are_dropped_whole(self):
        sheets = [
            "@import url(https://evil.example/x.css); .a{fill:red}",
            "@import 'https://evil.example/x.css'; .a{fill:red}",
            "@IMPORT url(//evil.example/x.css);",
            ".a{fill:red}\n@import url(#local);",
            ".a{background:url(https://evil.example/x.png)}",
            ".a{fill:red}.b{background:URL( //evil.example/y )}",
        ]
        for css in sheets:
            with self.subTest(css=css):
                out = sanitize_svg(_doc(f'<style>{css}</style><rect id="keep" width="1" height="1"/>'))
                root = ET.fromstring(out)
                self.assertEqual(_find_by_local(root, "style"), [])
                self.assertNotIn("evil.example", out)
                self.assertNotIn("@import", out.lower())
                self.assertEqual([e.get("id") for e in _find_by_local(root, "rect")], ["keep"])

    def test_text_tail_after_a_removed_element_is_preserved(self):
        out = sanitize_svg(_doc("<text>A<script>alert(1)</script>B</text>"))
        text = ET.fromstring(out).find(f".//{_q('text')}")
        joined = "".join(text.itertext())
        self.assertIn("A", joined)
        self.assertIn("B", joined)
        self.assertNotIn("alert", joined)

    def test_text_tail_after_removed_sibling_inside_tspan_flow(self):
        out = sanitize_svg(_doc("<text><tspan>one</tspan><set attributeName='x' to='1'/> two</text>"))
        joined = "".join(ET.fromstring(out).find(f".//{_q('text')}").itertext())
        self.assertIn("one", joined)
        self.assertIn("two", joined)

    def test_processing_instructions_are_not_carried_over(self):
        out = sanitize_svg(
            '<?xml-stylesheet href="https://evil.example/x.css" type="text/css"?>' + _doc("<rect/>")
        )
        self.assertNotIn("evil.example", out)

    def test_result_reparses_with_elementtree(self):
        body = (
            '<script>alert(1)</script><g id="g" onclick="x()"><path d="M0 0" fill="url(https://e/x)"/>'
            '<use href="javascript:1"/><text>a &amp; b &lt; c</text></g>'
        )
        out = sanitize_svg(_doc(body))
        root = ET.fromstring(out)
        self.assertEqual(root.tag, _q("svg"))
        self.assertEqual("".join(root.find(f".//{_q('text')}").itertext()), "a & b < c")


class SanitizeRejectTests(unittest.TestCase):
    def test_malformed_xml_raises(self):
        for raw in [
            "",
            "   ",
            "not xml at all",
            f'<svg xmlns="{SVG_NS}"><rect></svg>',
            f'<svg xmlns="{SVG_NS}"><rect/>',
            f'<svg xmlns="{SVG_NS}"><rect width=1/></svg>',
            f'<svg xmlns="{SVG_NS}"></svg><svg xmlns="{SVG_NS}"></svg>',
        ]:
            with self.subTest(raw=raw):
                with self.assertRaises(VectorizationFailed):
                    sanitize_svg(raw)

    def test_non_svg_root_raises(self):
        for raw in [
            "<html><body/></html>",
            f'<div xmlns="{SVG_NS}"/>',
            f'<g xmlns="{SVG_NS}"><rect/></g>',
            '<rect width="1" height="1"/>',
        ]:
            with self.subTest(raw=raw):
                with self.assertRaises(VectorizationFailed):
                    sanitize_svg(raw)

    def test_doctype_and_entities_are_rejected_outright(self):
        docs = [
            f'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd"><svg xmlns="{SVG_NS}"/>',
            f'<!doctype svg><svg xmlns="{SVG_NS}"/>',
            f'<!DocType svg><svg xmlns="{SVG_NS}"/>',
            f'<!DOCTYPE svg [<!ENTITY x "y">]><svg xmlns="{SVG_NS}">&x;</svg>',
            f'<!DOCTYPE svg [<!entity x SYSTEM "file:///etc/passwd">]><svg xmlns="{SVG_NS}">&x;</svg>',
            (
                '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
                '<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
                '<!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">]>'
                f'<svg xmlns="{SVG_NS}"><text>&lol3;</text></svg>'
            ),
            f'<svg xmlns="{SVG_NS}"><!ENTITY x "y"></svg>',
        ]
        for raw in docs:
            with self.subTest(raw=raw[:60]):
                with self.assertRaises(VectorizationFailed):
                    sanitize_svg(raw)


def _canvas(viewbox='viewBox="0 0 1024 1024"', body=None):
    if body is None:
        body = (
            '<rect id="bg" width="100%" height="100%" fill="#fff"/>'
            '<g id="art"><path d="M10 10L20 20" fill="red" stroke="#000"/>'
            '<circle cx="5" cy="5" r="2"/></g><text x="1" y="2">hi</text>'
        )
    return f'<svg xmlns="{SVG_NS}" {viewbox}>{body}</svg>'


def _viewbox(out):
    return [float(v) for v in ET.fromstring(out).get("viewBox").split()]


def _expected_viewbox(source_w, source_h, canvas=(0, 0, 1024, 1024), pad_size=PAD_SIZE):
    x, y, w, h = pad_geometry(source_w, source_h, pad_size)
    min_x, min_y, vb_w, vb_h = canvas
    sx, sy = vb_w / pad_size, vb_h / pad_size
    return (min_x + x * sx, min_y + y * sy, w * sx, h * sy)


def _fmt(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


class FitToSourceTests(unittest.TestCase):
    def assertViewBox(self, out, expected):
        actual = _viewbox(out)
        self.assertEqual(len(actual), 4, actual)
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(got, want, delta=0.001, msg=f"{actual} vs {expected}")

    def test_landscape_source_on_1024_canvas_matches_pad_geometry(self):
        out = fit_to_source(_canvas(), 1000, 600)
        expected = _expected_viewbox(1000, 600)
        self.assertViewBox(out, expected)
        # Full width kept, vertical strip cropped around the centre (about 205..819).
        vx, vy, vw, vh = _viewbox(out)
        self.assertEqual((vx, vw), (0, 1024))
        self.assertAlmostEqual(vy, 205, delta=1)
        self.assertAlmostEqual(vh, 614, delta=1)
        self.assertAlmostEqual(vy * 2 + vh, 1024, delta=1)  # centred

    def test_viewbox_string_is_compact(self):
        out = fit_to_source(_canvas(), 1000, 600)
        expected = " ".join(_fmt(v) for v in _expected_viewbox(1000, 600))
        self.assertEqual(ET.fromstring(out).get("viewBox"), expected)

    def test_numbers_have_no_trailing_zero_noise_and_at_most_three_decimals(self):
        token = re.compile(r"^-?\d+(\.\d{0,2}[1-9])?$")
        for source, viewbox in [
            ((1000, 600), "0 0 1024 1024"),
            ((1000, 600), "0 0 1000 1000"),
            ((7, 3), "0 0 1024 1024"),
            ((640, 384), "0 0 777 777"),
            ((512, 512), "0 0 1024 1024"),
        ]:
            with self.subTest(source=source, viewbox=viewbox):
                out = fit_to_source(_canvas(f'viewBox="{viewbox}"'), *source)
                tokens = ET.fromstring(out).get("viewBox").split()
                self.assertEqual(len(tokens), 4)
                for tok in tokens:
                    self.assertRegex(tok, token)

    def test_square_source_keeps_the_full_canvas(self):
        out = fit_to_source(_canvas(), 512, 512)
        self.assertViewBox(out, (0, 0, 1024, 1024))

    def test_portrait_source_crops_horizontally(self):
        out = fit_to_source(_canvas(), 600, 1000)
        self.assertViewBox(out, _expected_viewbox(600, 1000))
        vx, vy, vw, vh = _viewbox(out)
        self.assertEqual((vy, vh), (0, 1024))
        self.assertGreater(vx, 0)
        self.assertLess(vw, 1024)
        self.assertAlmostEqual(vx * 2 + vw, 1024, delta=1)

    def test_canvas_size_scales_the_rectangle(self):
        for size in [2048, 512, 1000]:
            for source in [(1000, 600), (600, 1000), (3000, 1500), (7, 3)]:
                with self.subTest(canvas=size, source=source):
                    out = fit_to_source(_canvas(f'viewBox="0 0 {size} {size}"'), *source)
                    self.assertViewBox(out, _expected_viewbox(*source, canvas=(0, 0, size, size)))

    def test_canvas_2048_equals_raw_pad_geometry(self):
        out = fit_to_source(_canvas('viewBox="0 0 2048 2048"'), 1000, 600)
        self.assertViewBox(out, pad_geometry(1000, 600))

    def test_viewbox_origin_is_added(self):
        out = fit_to_source(_canvas('viewBox="10 20 1024 1024"'), 1000, 600)
        self.assertViewBox(out, _expected_viewbox(1000, 600, canvas=(10, 20, 1024, 1024)))

    def test_non_square_canvas_scales_each_axis(self):
        out = fit_to_source(_canvas('viewBox="0 0 1024 512"'), 1000, 600)
        self.assertViewBox(out, _expected_viewbox(1000, 600, canvas=(0, 0, 1024, 512)))

    def test_comma_separated_viewbox_is_understood(self):
        out = fit_to_source(_canvas('viewBox="0,0,1024,1024"'), 1000, 600)
        self.assertViewBox(out, _expected_viewbox(1000, 600))

    def test_custom_pad_size(self):
        out = fit_to_source(_canvas('viewBox="0 0 256 256"'), 100, 50, pad_size=512)
        self.assertViewBox(out, _expected_viewbox(100, 50, canvas=(0, 0, 256, 256), pad_size=512))

    def test_width_and_height_equal_the_source_size(self):
        for source in [(1000, 600), (600, 1000), (512, 512), (7, 3)]:
            with self.subTest(source=source):
                root = ET.fromstring(fit_to_source(_canvas(), *source))
                self.assertEqual((root.get("width"), root.get("height")), (str(source[0]), str(source[1])))

    def test_existing_width_and_height_are_overwritten(self):
        root = ET.fromstring(
            fit_to_source(_canvas('viewBox="0 0 1024 1024" width="512" height="100%"'), 1000, 600)
        )
        self.assertEqual((root.get("width"), root.get("height")), ("1000", "600"))

    def test_children_are_untouched(self):
        original = ET.fromstring(_canvas())
        out = fit_to_source(_canvas(), 1000, 600)
        result = ET.fromstring(out)
        self.assertEqual(result.tag, _q("svg"))
        self.assertEqual(len(result), len(original))
        for before, after in zip(original, result):
            self.assertEqual(ET.tostring(before), ET.tostring(after))
        self.assertNotIn("ns0:", out)

    def test_missing_viewbox_falls_back_to_width_and_height(self):
        svg = _canvas('width="800" height="400"')
        out = fit_to_source(svg, 1000, 600)
        self.assertViewBox(out, _expected_viewbox(1000, 600, canvas=(0, 0, 800, 400)))
        root = ET.fromstring(out)
        self.assertEqual((root.get("width"), root.get("height")), ("1000", "600"))

    def test_neither_viewbox_nor_size_raises(self):
        with self.assertRaises(VectorizationFailed):
            fit_to_source(_canvas(""), 1000, 600)

    def test_unusable_canvas_raises(self):
        for attrs in [
            'viewBox="0 0 0 0"',
            'viewBox="not a viewbox"',
            'viewBox="0 0 1024"',
            'width="100%" height="100%"',
        ]:
            with self.subTest(attrs=attrs):
                with self.assertRaises(VectorizationFailed):
                    fit_to_source(_canvas(attrs), 1000, 600)

    def test_cropped_svg_renders_with_the_source_aspect_ratio(self):
        svg = _canvas(body='<rect width="1024" height="1024" fill="#00f"/>')
        for source_w, source_h in [(1000, 600), (600, 1000), (512, 512), (1920, 1080)]:
            with self.subTest(source=(source_w, source_h)):
                out = fit_to_source(svg, source_w, source_h)
                png = render_preview(out, max_edge=1024)
                width, height = Image.open(BytesIO(png)).size
                self.assertEqual(max(width, height), 1024)
                expected_other = 1024 * min(source_w, source_h) / max(source_w, source_h)
                self.assertAlmostEqual(min(width, height), expected_other, delta=1)
                self.assertEqual(width > height, source_w > source_h)


class RenderPreviewTests(unittest.TestCase):
    RED = (
        f'<svg xmlns="{SVG_NS}" width="100" height="50" viewBox="0 0 100 50">'
        '<rect width="100" height="50" fill="#ff0000"/></svg>'
    )

    def _open(self, png):
        image = Image.open(BytesIO(png))
        image.load()
        return image

    def test_returns_png_bytes(self):
        png = render_preview(self.RED)
        self.assertIsInstance(png, bytes)
        self.assertTrue(png.startswith(PNG_SIGNATURE))
        self.assertEqual(self._open(png).format, "PNG")

    def test_default_longest_edge_is_1024(self):
        self.assertEqual(self._open(render_preview(self.RED)).size, (1024, 512))

    def test_custom_max_edge(self):
        self.assertEqual(self._open(render_preview(self.RED, max_edge=256)).size, (256, 128))
        self.assertEqual(self._open(render_preview(self.RED, 256)).size, (256, 128))

    def test_portrait_svg_longest_edge_is_height(self):
        svg = (
            f'<svg xmlns="{SVG_NS}" width="50" height="100" viewBox="0 0 50 100">'
            '<rect width="50" height="100" fill="#ff0000"/></svg>'
        )
        self.assertEqual(self._open(render_preview(svg, max_edge=200)).size, (100, 200))

    def test_aspect_follows_viewbox_when_there_is_no_width_or_height(self):
        svg = (
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 200 100">'
            '<rect width="200" height="100" fill="#ff0000"/></svg>'
        )
        self.assertEqual(self._open(render_preview(svg, max_edge=256)).size, (256, 128))

    def test_aspect_follows_intrinsic_size_over_viewbox_aspect(self):
        svg = (
            f'<svg xmlns="{SVG_NS}" width="1000" height="600" viewBox="0 0 1024 614">'
            '<rect width="1024" height="614" fill="#ff0000"/></svg>'
        )
        width, height = self._open(render_preview(svg, max_edge=500)).size
        self.assertEqual(width, 500)
        self.assertAlmostEqual(height, 300, delta=1)

    def test_center_pixel_is_red(self):
        image = self._open(render_preview(self.RED, max_edge=256)).convert("RGBA")
        self.assertEqual(image.getpixel((128, 64)), (255, 0, 0, 255))

    def test_invalid_svg_raises_vectorization_failed(self):
        for raw in ["", "not svg at all", "<svg", f'<svg xmlns="{SVG_NS}"><rect></svg>']:
            with self.subTest(raw=raw):
                with self.assertRaises(VectorizationFailed):
                    render_preview(raw)

    def test_bad_max_edge_raises_value_error(self):
        for bad in [0, -1, -1024, True, False]:
            with self.subTest(max_edge=bad):
                with self.assertRaises(ValueError):
                    render_preview(self.RED, max_edge=bad)


class HardeningTests(unittest.TestCase):
    """Defence-in-depth cases found by an adversarial review of `sanitize_svg`."""

    def test_xml_base_is_dropped_but_space_and_lang_survive(self):
        svg = (
            f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" viewBox="0 0 10 10" '
            'xml:base="http://evil.example/" xml:space="preserve" xml:lang="en">'
            '<use xlink:href="#a"/></svg>'
        )
        out = sanitize_svg(svg)
        self.assertNotIn("evil.example", out)
        root = ET.fromstring(out)
        xml_ns = "{http://www.w3.org/XML/1998/namespace}"
        self.assertIsNone(root.get(f"{xml_ns}base"))
        self.assertEqual(root.get(f"{xml_ns}space"), "preserve")
        self.assertEqual(root.get(f"{xml_ns}lang"), "en")

    def test_xml_base_is_dropped_on_child_elements_too(self):
        out = sanitize_svg(_doc('<g xml:base="https://evil.example/"><rect width="1" height="1"/></g>'))
        self.assertNotIn("evil.example", out)

    def test_pathologically_deep_nesting_fails_cleanly_in_every_entry_point(self):
        depth = 5000  # far beyond the interpreter's recursion limit
        deep = _doc("<g>" * depth + "</g>" * depth)
        for name, call in [
            ("sanitize_svg", lambda: sanitize_svg(deep)),
            ("fit_to_source", lambda: fit_to_source(deep, 100, 100)),
        ]:
            with self.subTest(entry_point=name):
                with self.assertRaises(VectorizationFailed):
                    call()



# ---- live preview of a half-written SVG -------------------------------------------------
# `close_partial_svg` / `partial_svg` are looked up on the module (not imported by name) so
# that, until they exist, only these tests fail rather than the whole file.


def _cps(raw):
    return svgtools.close_partial_svg(raw)


def _element_count(text):
    return len(list(ET.fromstring(text).iter()))


# Realistic model output: nested groups, defs/gradient, paths, text, self-closing tags, a
# comment, an attribute containing `>` (and one containing `<`), entities, CDATA style.
REALISTIC_BODY = (
    '<!-- background -->'
    '<defs><linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#00f"/>'
    '</linearGradient><style><![CDATA[ .a > .b { fill: red } ]]></style></defs>\n'
    '<rect id="bg" width="100%" height="100%" fill="url(#g1)"/>\n'
    '<g id="layer1" data-x="a>b" transform="translate(1 2)">\n'
    '  <g id="inner" data-y=\'c&lt;d>e\'>\n'
    '    <path d="M10 10 L20 20 L30 10 Z" fill="#123456" stroke="#000" stroke-width="2"/>\n'
    '    <circle cx="5" cy="5" r="3" />\n'
    '  </g>\n'
    '  <?note drawing order?>\n'
    '  <text x="1" y="2">Fish &amp; Chips &#169; &#x41; done</text>\n'
    '</g>\n'
    '<ellipse cx="50" cy="50" rx="10" ry="5"/>\n'
)
REALISTIC_SVG = _doc(REALISTIC_BODY, 'viewBox="0 0 1024 1024" data-root="1>0"')
REALISTIC_RAW = "Here is the vector:\n```svg\n" + REALISTIC_SVG + "\n```\nHope that helps."
SINGLE_QUOTED_SVG = (
    f"<svg xmlns='{SVG_NS}' viewBox='0 0 100 100' data-q='it\"s > fine'>"
    "<g id='a' data-z=\"x'&lt;y>\"><rect width='5' height='5'/><text>t &lt; u &amp; v</text></g>"
    "<path d='M0 0 L5 5'/></svg>"
)


class ClosePartialSvgExactTests(unittest.TestCase):
    def assertCloses(self, raw, expected):
        self.assertEqual(_cps(raw), expected, raw)

    def test_returns_a_string_or_none(self):
        self.assertIsInstance(_cps("<svg><g/>"), str)
        self.assertIsNone(_cps("nothing here"))

    # -- nothing drawable yet ---------------------------------------------------------
    def test_no_svg_start_tag_returns_none(self):
        for raw in ["", "   \n", "Sure, here you go:", "```svg\n", "<sv", "<s", "<", "<g><path/></g>",
                    "<svgx><g/></svgx>", "no tags at all"]:
            with self.subTest(raw=raw):
                self.assertIsNone(_cps(raw))

    def test_incomplete_root_start_tag_returns_none(self):
        for raw in [
            "<svg",
            "<svg ",
            "<svg xmlns",
            '<svg xmlns="http://www.w3.org/2000/svg"',
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1',
            '<svg viewBox="0 0 10 10" data-x="a>',          # `>` inside an open quote
            "<svg data-x='a>b",                             # same, single quotes
            "<svg data-x='a>b'",                            # quote closed, tag not
            "Intro\n```svg\n<svg width=",
        ]:
            with self.subTest(raw=raw):
                self.assertIsNone(_cps(raw))

    def test_bare_complete_root_start_tag_is_closed(self):
        self.assertCloses("<svg>", "<svg></svg>")
        self.assertCloses('<svg viewBox="0 0 1 1">', '<svg viewBox="0 0 1 1"></svg>')

    def test_quoted_gt_in_root_start_tag_does_not_end_the_tag(self):
        self.assertCloses('<svg data-x="a>b">', '<svg data-x="a>b"></svg>')
        self.assertCloses("<svg data-x='a<b>c'>", "<svg data-x='a<b>c'></svg>")

    def test_prose_and_fences_before_the_svg_are_dropped(self):
        self.assertCloses("Sure!\n```svg\n<svg><g/>", "<svg><g/></svg>")
        self.assertCloses("<?xml version='1.0'?>\n<svg><g/>", "<svg><g/></svg>")

    def test_svg_start_tag_is_found_case_insensitively(self):
        self.assertCloses("<SVG><G>", "<SVG><G></G></SVG>")
        self.assertCloses("<SVG><G/></SVG>junk", "<SVG><G/></SVG>")

    def test_prefixed_element_names_are_closed_with_the_same_prefix(self):
        raw = f'<svg:svg xmlns:svg="{SVG_NS}"><svg:g><svg:rect/>'
        self.assertCloses(raw, raw + "</svg:g></svg:svg>")

    # -- cutting at the last complete token -------------------------------------------
    def test_open_elements_are_closed_in_reverse_order(self):
        self.assertCloses("<svg><g><g><path d='M0 0'/>", "<svg><g><g><path d='M0 0'/></g></g></svg>")
        self.assertCloses("<svg><g><defs>", "<svg><g><defs></defs></g></svg>")

    def test_self_closing_tags_are_not_pushed_on_the_stack(self):
        self.assertCloses("<svg><rect/><circle r='1' /><g/>", "<svg><rect/><circle r='1' /><g/></svg>")

    def test_trailing_incomplete_start_tag_is_dropped(self):
        for tail in ['<path d="M0 0 L1', "<circ", "<", "<path", '<path d="M0 0"', '<path d="M0 0" /',
                     "<path d='a>b", '<g data-x="a>b']:
            with self.subTest(tail=tail):
                self.assertCloses(f"<svg><g><rect/>{tail}", "<svg><g><rect/></g></svg>")

    def test_trailing_incomplete_end_tag_is_dropped(self):
        for tail in ["</", "</g", "</g "]:
            with self.subTest(tail=tail):
                self.assertCloses(f"<svg><g><rect/>{tail}", "<svg><g><rect/></g></svg>")

    def test_complete_end_tag_is_kept_and_pops_the_stack(self):
        self.assertCloses("<svg><g><rect/></g>", "<svg><g><rect/></g></svg>")
        self.assertCloses("<svg><g><rect/></g >", "<svg><g><rect/></g ></svg>")

    def test_trailing_incomplete_comment_is_dropped(self):
        for tail in ["<!", "<!-", "<!--", "<!-- foo", "<!-- foo -", "<!-- foo --", "<!-- <g> not a tag >"]:
            with self.subTest(tail=tail):
                self.assertCloses(f"<svg><g>{tail}", "<svg><g></g></svg>")

    def test_complete_comment_is_kept_verbatim_even_if_it_contains_markup(self):
        self.assertCloses("<svg><!-- a <g> b --><rect/>", "<svg><!-- a <g> b --><rect/></svg>")
        self.assertCloses("<svg><g><!-- </svg> -->", "<svg><g><!-- </svg> --></g></svg>")

    def test_trailing_incomplete_cdata_is_dropped_and_complete_cdata_kept(self):
        for tail in ["<![CDATA[", "<![CDATA[ .a > .b {", "<![CDATA[ x ]", "<![CDATA[ x ]]"]:
            with self.subTest(tail=tail):
                self.assertCloses(f"<svg><style>{tail}", "<svg><style></style></svg>")
        self.assertCloses("<svg><style><![CDATA[ .a > .b ]]>", "<svg><style><![CDATA[ .a > .b ]]></style></svg>")

    def test_cdata_content_that_looks_like_tags_is_not_tokenised(self):
        raw = "<svg><style><![CDATA[ </style></svg> <g> ]]><rect/>"
        self.assertCloses(raw, raw + "</style></svg>")

    def test_trailing_incomplete_processing_instruction_is_dropped(self):
        for tail in ["<?", "<?note", "<?note drawing ?"]:
            with self.subTest(tail=tail):
                self.assertCloses(f"<svg><g>{tail}", "<svg><g></g></svg>")
        self.assertCloses("<svg><?note x?><g>", "<svg><?note x?><g></g></svg>")

    def test_quoted_gt_and_lt_inside_attributes_do_not_split_tags(self):
        self.assertCloses('<svg><g data-x="a>b"><path d="M', '<svg><g data-x="a>b"></g></svg>')
        self.assertCloses("<svg><g data-x='a<b>c'><rect/>", "<svg><g data-x='a<b>c'><rect/></g></svg>")
        self.assertCloses("""<svg><g a="it's" b='say "hi"'>""", """<svg><g a="it's" b='say "hi"'></g></svg>""")
        self.assertCloses('<svg><g data-x="a>', "<svg></svg>")
        self.assertCloses('<svg><rect data-x="/>"/>', '<svg><rect data-x="/>"/></svg>')

    # -- text -------------------------------------------------------------------------
    def test_trailing_partial_text_is_kept(self):
        self.assertCloses("<svg><text>SUMM", "<svg><text>SUMM</text></svg>")
        self.assertCloses("<svg><text>one <tspan>two", "<svg><text>one <tspan>two</tspan></text></svg>")
        self.assertCloses("<svg><text>a > b", "<svg><text>a > b</text></svg>")

    def test_trailing_whitespace_text_is_kept(self):
        self.assertCloses("<svg>\n  ", "<svg>\n  </svg>")

    def test_dangling_entity_fragment_at_the_end_is_dropped(self):
        for tail in ["&", "&a", "&am", "&amp", "&#", "&#1", "&#169", "&#x", "&#x4", "&lt"]:
            with self.subTest(tail=tail):
                self.assertCloses(f"<svg><text>a {tail}", "<svg><text>a </text></svg>")

    def test_complete_entities_at_the_end_are_kept(self):
        for entity in ["&amp;", "&lt;", "&gt;", "&quot;", "&apos;", "&#169;", "&#x41;"]:
            with self.subTest(entity=entity):
                self.assertCloses(f"<svg><text>a {entity}", f"<svg><text>a {entity}</text></svg>")

    def test_only_the_dangling_fragment_is_dropped(self):
        self.assertCloses("<svg><text>a &amp; b &am", "<svg><text>a &amp; b </text></svg>")
        self.assertCloses("<svg><text>x&amp;&#x41", "<svg><text>x&amp;</text></svg>")

    def test_text_cut_before_a_tag_keeps_the_text_but_not_the_tag(self):
        self.assertCloses("<svg><text>hi</te", "<svg><text>hi</text></svg>")
        self.assertCloses("<svg><text>hi <tsp", "<svg><text>hi </text></svg>")

    # -- the root close ---------------------------------------------------------------
    def test_complete_document_is_returned_unchanged(self):
        self.assertCloses(REALISTIC_SVG, REALISTIC_SVG)
        self.assertCloses(SINGLE_QUOTED_SVG, SINGLE_QUOTED_SVG)

    def test_everything_after_the_root_close_is_dropped(self):
        self.assertCloses("<svg><g/></svg>\n```\nHope that helps.", "<svg><g/></svg>")
        self.assertCloses("<svg><g/></svg><svg><rect/></svg>", "<svg><g/></svg>")
        self.assertCloses("<svg><g/></svg><svg><rect/>", "<svg><g/></svg>")
        self.assertCloses("<svg><g/></svg>   <!-- x -->", "<svg><g/></svg>")

    def test_realistic_document_wrapped_in_prose_is_extracted_verbatim(self):
        self.assertCloses(REALISTIC_RAW, REALISTIC_SVG)

    def test_root_close_with_whitespace_before_gt_counts(self):
        self.assertCloses("<svg><g/></svg >trailing", "<svg><g/></svg >")

    # -- stray / mismatched end tags --------------------------------------------------
    def test_mismatched_end_tag_ends_the_usable_content(self):
        self.assertCloses("<svg><g></path><rect/></svg>", "<svg><g></g></svg>")
        self.assertCloses("<svg><g><rect/></defs><circle/>", "<svg><g><rect/></g></svg>")
        self.assertCloses("<svg><g><g><rect/></x>", "<svg><g><g><rect/></g></g></svg>")

    def test_stray_end_tag_at_root_level_ends_the_usable_content(self):
        self.assertCloses("<svg></g><rect/>", "<svg></svg>")
        self.assertCloses("<svg><rect/></g>", "<svg><rect/></svg>")

    def test_end_tag_match_is_case_sensitive_like_xml(self):
        self.assertCloses("<svg><g><rect/></G><circle/>", "<svg><g><rect/></g></svg>")

    def test_stray_end_tag_text_after_it_is_not_kept(self):
        self.assertCloses("<svg><text>ab</tspan>cd", "<svg><text>ab</text></svg>")


class ClosePartialSvgPropertyTests(unittest.TestCase):
    DOCS = {
        "realistic": REALISTIC_RAW,
        "realistic_bare": REALISTIC_SVG,
        "single_quoted": SINGLE_QUOTED_SVG,
        "prefixed": (
            f'<svg:svg xmlns:svg="{SVG_NS}" viewBox="0 0 9 9"><svg:g id="a"><svg:rect width="1" height="1"/>'
            "<svg:text>hi &amp; bye</svg:text></svg:g></svg:svg>"
        ),
    }

    def _check_every_prefix(self, name, raw):
        previous = 0
        for n in range(len(raw) + 1):
            prefix = raw[:n]
            with self.subTest(doc=name, prefix_len=n):
                out = _cps(prefix)
                if out is None:
                    count = 0
                else:
                    self.assertIsInstance(out, str)
                    try:
                        count = _element_count(out)
                    except ET.ParseError as exc:
                        self.fail(f"result does not parse ({exc}) for prefix {prefix[-60:]!r} -> {out[-80:]!r}")
                self.assertGreaterEqual(count, previous, f"element count shrank at prefix {n}")
                previous = count
        return previous

    def test_every_prefix_is_none_or_wellformed_and_element_count_never_decreases(self):
        for name, raw in self.DOCS.items():
            final = self._check_every_prefix(name, raw)
            self.assertEqual(final, _element_count(_cps(raw)))

    def test_final_count_matches_the_complete_document(self):
        self.assertEqual(_element_count(_cps(REALISTIC_RAW)), _element_count(REALISTIC_SVG))
        self.assertGreater(_element_count(REALISTIC_SVG), 10)

    def test_nothing_before_the_root_start_tag_is_complete_is_drawable(self):
        start = REALISTIC_RAW.index("<svg")
        marker = 'data-root="1>0">'  # the first `>` after data-root sits inside the quotes
        end = REALISTIC_RAW.index(marker, start) + len(marker)
        for n in range(end):
            with self.subTest(prefix_len=n):
                self.assertIsNone(_cps(REALISTIC_RAW[:n]))
        self.assertIsNotNone(_cps(REALISTIC_RAW[:end]))

    def test_output_is_a_verbatim_slice_of_the_input_followed_only_by_end_tags(self):
        start = REALISTIC_RAW.index("<svg")
        for n in range(start, len(REALISTIC_RAW) + 1, 7):
            with self.subTest(prefix_len=n):
                out = _cps(REALISTIC_RAW[:n])
                if out is None:
                    continue
                seen = REALISTIC_RAW[start:n]
                candidate, ok = out, seen.startswith(out)
                while not ok:
                    match = re.search(r"</[\w:.-]+>$", candidate)
                    self.assertIsNotNone(match, f"output is not input + end tags: {out[-80:]!r}")
                    candidate = candidate[: match.start()]
                    ok = seen.startswith(candidate)

    def test_never_raises_on_random_truncations_and_garbage(self):
        import random

        rng = random.Random(20240607)
        docs = list(self.DOCS.values())
        for _ in range(200):
            doc = rng.choice(docs)
            raw = doc[: rng.randrange(len(doc) + 1)]
            with self.subTest(kind="truncation", raw=raw[-40:]):
                out = _cps(raw)
                self.assertTrue(out is None or isinstance(out, str))
                if out is not None:
                    ET.fromstring(out)  # truncations of valid documents always parse
        alphabet = list("<>/!-?[]\"'&=;: \n\t#") + ["svg", "<svg", "</svg>", "<g>", "</g>", "<!--", "-->",
                                                   "<![CDATA[", "]]>", "<?", "?>", "&amp;", "&#", "x", "é"]
        for _ in range(300):
            raw = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 60)))
            if rng.random() < 0.6:
                raw = "<svg " + raw
            with self.subTest(kind="garbage", raw=raw):
                out = _cps(raw)
                self.assertTrue(out is None or isinstance(out, str))

    def test_never_raises_on_odd_inputs(self):
        for raw in ["\x00", "<svg\x00>", "<svg>" + "\x00" * 5, "<svg>\ud800", "<svg>" + "<" * 1000,
                    "<svg>" + "</" * 1000, "<svg>" + "&" * 1000, "<svg " + 'a="' * 500,
                    "<svg>" + "<!--" * 500, "<svg>" + "<![CDATA[" * 500]:
            with self.subTest(raw=raw[:30]):
                out = _cps(raw)
                self.assertTrue(out is None or isinstance(out, str))

    def test_very_deep_nesting_does_not_hit_the_recursion_limit(self):
        depth = 5000
        out = _cps(_doc("<g>" * depth))
        self.assertIsInstance(out, str)
        self.assertEqual(out.count("</g>"), depth)
        self.assertTrue(out.endswith("</g></svg>"))

    def test_large_input_is_handled_in_reasonable_time(self):
        import time

        raw = _doc('<path d="M0 0 L1 1"/>' * 20000)[:-3]
        started = time.monotonic()
        out = _cps(raw)
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertTrue(out.endswith("</svg>"))
        self.assertEqual(_element_count(out), 20001)


class PartialSvgTests(unittest.TestCase):
    SOURCE = (1000, 600)

    def _partial(self, raw, source=None):
        return svgtools.partial_svg(raw, *(source or self.SOURCE))

    def _viewbox_of(self, out):
        return _viewbox(out)

    def test_returns_none_when_nothing_is_drawable_yet(self):
        for raw in ["", "Let me think about this", "<svg", '<svg viewBox="0 0 1024 1024" ', "```svg\n<svg xmlns="]:
            with self.subTest(raw=raw):
                self.assertIsNone(self._partial(raw))

    def test_truncated_document_becomes_a_cropped_wellformed_preview(self):
        raw = _doc(
            '<rect width="100%" height="100%" fill="#fff"/><g id="art"><path d="M10 10 L20 20" fill="red"/>'
            '<circle cx="5" cy="5" r="2"/><path d="M1 1 L9',
            'viewBox="0 0 1024 1024"',
        )
        out = self._partial(raw)
        self.assertIsInstance(out, str)
        root = ET.fromstring(out)
        self.assertEqual(root.tag, _q("svg"))
        self.assertEqual(len(_find_by_local(root, "path")), 1)
        self.assertEqual(len(_find_by_local(root, "circle")), 1)
        self.assertEqual(len(_find_by_local(root, "rect")), 1)
        self.assertNotIn("ns0:", out)

    def test_root_gets_the_cropped_viewbox_and_source_size(self):
        raw = _doc('<rect width="10" height="10"/><g><path d="M0 0 L5', 'viewBox="0 0 1024 1024"')
        out = self._partial(raw, (1000, 600))
        root = ET.fromstring(out)
        self.assertEqual((root.get("width"), root.get("height")), ("1000", "600"))
        expected = _expected_viewbox(1000, 600)
        actual = self._viewbox_of(out)
        self.assertEqual(len(actual), 4)
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(got, want, delta=0.001)
        vx, vy, vw, vh = actual
        self.assertEqual((vx, vw), (0, 1024))
        self.assertAlmostEqual(vy, 205, delta=1)
        self.assertAlmostEqual(vh, 614, delta=1)

    def test_portrait_source_crops_horizontally(self):
        raw = _doc('<rect width="10" height="10"/><g>', 'viewBox="0 0 1024 1024"')
        vx, vy, vw, vh = self._viewbox_of(self._partial(raw, (600, 1000)))
        self.assertEqual((vy, vh), (0, 1024))
        self.assertGreater(vx, 0)
        self.assertLess(vw, 1024)

    def test_equals_the_manual_pipeline(self):
        raw = "Sure:\n```svg\n" + _doc(
            '<g id="a" onclick="x()"><path d="M0 0" fill="url(https://e.example/x)"/><text>Fish &amp; Ch',
            'viewBox="0 0 1024 1024"',
        )
        expected = fit_to_source(sanitize_svg(svgtools.close_partial_svg(raw)), 1000, 600)
        self.assertEqual(self._partial(raw), expected)

    def test_complete_document_equals_the_full_pipeline(self):
        svg = _doc(REALISTIC_BODY, 'viewBox="0 0 1024 1024"')
        self.assertEqual(
            self._partial("prefix " + svg + " suffix"),
            fit_to_source(sanitize_svg(svg), 1000, 600),
        )

    def test_active_content_is_sanitised_exactly_like_sanitize_svg(self):
        raw = _doc(
            '<script>alert(1)</script>'
            '<g id="wrap" onclick="alert(2)" onmouseover="alert(3)">'
            '<rect id="keep" width="1" height="1" onload="alert(4)"/>'
            '<use id="u1" href="https://evil.example/s.svg#a"/>'
            '<use id="u2" xlink:href="javascript:alert(5)"/>'
            '<image id="img" href="https://evil.example/p.png"/>'
            '<foreignObject><div>payload</div></foreignObject>'
            '<path id="p" d="M0 0 L1 1" fill="url(https://evil.example/f)"/>'
            '<circle id="cut" cx="1" cy="1" r="',
            'viewBox="0 0 1024 1024" onload="alert(6)"',
        )
        out = self._partial(raw)
        self.assertIsInstance(out, str)
        for needle in ["script", "alert", "evil.example", "javascript", "foreignObject", "payload", "<image"]:
            self.assertNotIn(needle, out, needle)
        root = ET.fromstring(out)
        for _elem, name, _value in _all_attrs(root):
            self.assertFalse(_local(name).lower().startswith("on"), name)
            self.assertNotIn("evil.example", _value)
            self.assertNotIn("javascript", _value)
        self.assertEqual([e.get("id") for e in _find_by_local(root, "rect")], ["keep"])
        self.assertEqual(_find_by_local(root, "circle"), [])  # the cut-off tag never made it in
        # ... and it is the same thing sanitize_svg produces on the closed document.
        closed = svgtools.close_partial_svg(raw)
        self.assertEqual(out, fit_to_source(sanitize_svg(closed), 1000, 600))

    def test_script_that_is_still_being_written_is_not_leaked(self):
        raw = _doc('<rect width="1" height="1"/><script>alert(document.coo', 'viewBox="0 0 1024 1024"')
        out = self._partial(raw)
        self.assertIsInstance(out, str)
        self.assertNotIn("alert", out)
        self.assertNotIn("script", out)
        self.assertEqual(len(_find_by_local(ET.fromstring(out), "rect")), 1)

    def test_doctype_and_entity_content_is_rejected(self):
        for raw in [
            f'<!DOCTYPE svg [<!ENTITY x "y">]><svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><text>&x;</text></svg>',
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><!DOCTYPE svg><rect/>',
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><!ENTITY x "y"><text>&x;</text></svg>',
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><!ENTITY x SYSTEM "file:///etc/passwd"><text>&x;',
        ]:
            with self.subTest(raw=raw[:70]):
                self.assertIsNone(self._partial(raw))

    def test_deeply_nested_garbage_returns_none_instead_of_recursion_error(self):
        depth = 5000
        for raw in [
            _doc("<g>" * depth, 'viewBox="0 0 1024 1024"')[: -len("</svg>")],   # still open
            _doc("<g>" * depth + "</g>" * depth, 'viewBox="0 0 1024 1024"'),     # complete
            _doc("<g>" * depth + "<rect/>", 'viewBox="0 0 1024 1024"'),
        ]:
            with self.subTest(raw=raw[-30:]):
                self.assertIsNone(self._partial(raw))

    def test_root_without_a_usable_canvas_returns_none(self):
        for raw in [
            f'<svg xmlns="{SVG_NS}"><rect width="1" height="1"/>',
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 0 0"><rect/>',
            f'<svg xmlns="{SVG_NS}" viewBox="nonsense"><rect/>',
            f'<svg xmlns="{SVG_NS}" width="100%" height="100%"><rect/>',
        ]:
            with self.subTest(raw=raw):
                self.assertIsNone(self._partial(raw))

    def test_non_svg_prefixed_root_never_raises(self):
        # A start tag that matches `<svg` by \b but is not an SVG-namespace root.
        for raw in ['<svg:rect xmlns:svg="urn:x" viewBox="0 0 1 1"><svg:g>', '<svg-extra viewBox="0 0 1 1">']:
            with self.subTest(raw=raw):
                out = self._partial(raw)
                self.assertTrue(out is None or isinstance(out, str))

    def test_wellformedness_failures_in_the_partial_never_raise(self):
        # Verbatim passthrough means e.g. duplicate attributes survive close_partial_svg
        # and only fail at parse time; partial_svg must swallow that as None.
        for raw in [
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><rect width="1" width="2"/>',
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><text>a & b</text>',
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><g></x><rect/>' ,
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 1024 1024"><undefined:rect/>',
        ]:
            with self.subTest(raw=raw):
                out = self._partial(raw)
                self.assertTrue(out is None or isinstance(out, str))

    def test_every_prefix_of_a_realistic_document_is_none_or_a_safe_cropped_preview(self):
        svg = _doc(
            REALISTIC_BODY + '<script>alert(1)</script><rect onclick="x()" width="1" height="1"/>',
            'viewBox="0 0 1024 1024"',
        )
        raw = "Here:\n" + svg
        previous = 0  # largest preview seen (sanitising may drop elements, so no monotonicity here)
        for n in range(len(raw) + 1):
            with self.subTest(prefix_len=n):
                out = self._partial(raw[:n])
                if out is None:
                    count = 0
                else:
                    root = ET.fromstring(out)
                    self.assertEqual((root.get("width"), root.get("height")), ("1000", "600"))
                    self.assertEqual(_find_by_local(root, "script"), [])
                    self.assertNotIn("alert", out)
                    for _e, name, _v in _all_attrs(root):
                        self.assertFalse(_local(name).lower().startswith("on"), name)
                    count = _element_count(out)
                previous = max(previous, count)
        self.assertGreater(previous, 10)

    def test_never_raises_on_random_garbage(self):
        import random

        rng = random.Random(99)
        alphabet = list("<>/!-?[]\"'&=;: \n#") + ["<svg ", "viewBox=\"0 0 9 9\"", "<g>", "</g>", "<script>", "&amp;"]
        for _ in range(300):
            raw = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 50)))
            if rng.random() < 0.7:
                raw = "<svg " + raw
            with self.subTest(raw=raw):
                out = self._partial(raw)
                self.assertTrue(out is None or isinstance(out, str))


if __name__ == "__main__":
    unittest.main()

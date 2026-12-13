"""POST /images/vectorizations: the HTTP surface of the image->SVG vectorizer kind.

Backends are fakes registered in the server's backend cache (or a patched
`get_backend`), so no model is ever loaded and the GPU is never touched. The
SVG preview is rendered for real with resvg through `svgtools.render_preview`.
What the real `unlimitedsvg` backend does with a GPU is covered (and left
unverified) elsewhere; here only the route, schemas and capability plumbing
are specified.
"""

import base64
import os
import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image, ImageOps
from pydantic import ValidationError

import app.main as main
from app.backends.MediaBackend import GenerationCancelled
from app.backends.vector import VectorizationFailed, svgtools
from app import models  # new schemas are looked up lazily so each test fails on its own
from app.models import ImageRef

RED_SVG = svgtools.sanitize_svg(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024">'
    '<rect width="1024" height="1024" fill="red"/></svg>'
)
WIDE_SVG = svgtools.sanitize_svg(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 1024" width="2048" height="1024">'
    '<rect width="2048" height="1024" fill="blue"/></svg>'
)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _data_url(size=(64, 48)) -> str:
    buffer = BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _exif_rotated_data_url() -> str:
    """A 200x100 JPEG whose EXIF orientation (6) makes it display as 100x200."""
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = BytesIO()
    Image.new("RGB", (200, 100), (200, 30, 30)).save(buffer, format="JPEG", exif=exif)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


class FakeVectorizer:
    """Stands in for `unlimitedsvg`: records the call, writes a small SVG."""

    def __init__(self, svg=RED_SVG, error=None, hook=None):
        self.svg = svg
        self.error = error
        self.hook = hook
        self.calls = []
        self.disposed = False

    def dispose(self):
        self.disposed = True

    def execute(self, prompt="", config=None, batch_id=None, media=None):
        config = config if config is not None else {}
        media = list(media or [])
        call = {
            "prompt": prompt,
            "config": dict(config),
            "media": media,
            "in_use_during_call": main._backend_in_use.get("unlimitedsvg"),
        }
        self.calls.append(call)
        # The copy of the input must be readable while the backend runs.
        with Image.open(media[0]) as source:
            call["input_size"] = source.size
        call["input_dir"] = Path(media[0]).parent
        if self.hook is not None:
            self.hook(config, call)
        output = Path(config["output_file"])
        output.parent.mkdir(parents=True, exist_ok=True)
        if self.error is not None:
            output.write_text("partial", encoding="utf-8")  # leftovers must still be cleaned up
            raise self.error
        output.write_text(self.svg, encoding="utf-8")
        return str(output)


CONFIG = {
    "backends": {
        "unlimitedsvg": {},
        "qwenimage21": {},
        "kandinskyimagesr": {},
        "pockettts": {},
    }
}


def _listing(path: Path) -> set:
    return set(os.listdir(path)) if path.is_dir() else set()


class VectorSchemaTests(unittest.TestCase):
    def test_request_defaults(self):
        req = models.ImageVectorizeRequest(image=ImageRef(image_url=_data_url()))
        self.assertIsNone(req.request_id)
        self.assertIsNone(req.model)
        self.assertIsNone(req.temperature)
        self.assertIsNone(req.user)
        self.assertIs(req.verbose, False)

    def test_image_is_required(self):
        with self.assertRaises(ValidationError):
            models.ImageVectorizeRequest()

    def test_temperature_must_be_within_zero_and_one(self):
        image = {"image_url": _data_url()}
        for ok in (0, 0.0, 0.5, 1, 1.0):
            with self.subTest(ok=ok):
                self.assertEqual(models.ImageVectorizeRequest(image=image, temperature=ok).temperature, ok)
        for bad in (-0.01, 1.01, 5):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                models.ImageVectorizeRequest(image=image, temperature=bad)

    def test_unknown_fields_are_ignored_like_the_other_requests(self):
        req = models.ImageVectorizeRequest(image={"image_url": _data_url()}, bogus=1)
        self.assertNotIn("bogus", req.model_dump())

    def test_response_shape(self):
        response = models.VectorizationsResponse(
            created=7,
            data=[models.VectorizedImage(svg="<svg/>", b64_json="AA==", width=3, height=4)],
        )
        self.assertEqual(
            response.model_dump(),
            {"created": 7, "data": [{"svg": "<svg/>", "b64_json": "AA==", "width": 3, "height": 4}]},
        )


class VectorCapabilityTests(unittest.TestCase):
    def _client(self, config=CONFIG):
        patcher = patch.object(main, "CONFIG", config)
        patcher.start()
        self.addCleanup(patcher.stop)
        client = TestClient(main.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def test_unlimitedsvg_is_a_seedless_stepless_vector_backend(self):
        caps = main.BACKEND_CAPABILITIES["unlimitedsvg"]
        self.assertEqual(caps["media"], "vector")
        self.assertFalse(caps.get("seed", False))
        self.assertIs(caps.get("steps", True), False)
        self.assertEqual(main.MEDIA_ROUTES["vector"], "/images/vectorizations")
        self.assertEqual(main._backend_media("unlimitedsvg"), "vector")

    def test_vector_backend_is_not_cpu_only(self):
        self.assertFalse(main._is_cpu_backend("unlimitedsvg"))

    def test_default_listing_hides_vector_backends(self):
        listing = self._client().get("/backends").json()
        self.assertNotIn("unlimitedsvg", listing["backends"])
        self.assertNotIn("unlimitedsvg", listing["capabilities"])
        self.assertIn("qwenimage21", listing["backends"])

    def test_media_vector_lists_only_vector_backends(self):
        listing = self._client().get("/backends", params={"media": "vector"}).json()
        self.assertEqual(listing["backends"], ["unlimitedsvg"])
        self.assertEqual(list(listing["capabilities"]), ["unlimitedsvg"])

    def test_other_media_filters_do_not_list_vector_backends(self):
        client = self._client()
        for media in ("image", "video", "audio", "upscale"):
            with self.subTest(media=media):
                listing = client.get("/backends", params={"media": media}).json()
                self.assertNotIn("unlimitedsvg", listing["backends"])

    def test_media_all_lists_vector_backends_with_the_rest(self):
        listing = self._client().get("/backends", params={"media": "all"}).json()
        self.assertEqual(
            listing["backends"],
            sorted(["unlimitedsvg", "qwenimage21", "kandinskyimagesr", "pockettts"]),
        )

    def test_invalid_media_is_still_422(self):
        self.assertEqual(self._client().get("/backends", params={"media": "bogus"}).status_code, 422)

    def test_vector_capabilities_with_default_deployment_values(self):
        caps = self._client().get("/backends", params={"media": "vector"}).json()[
            "capabilities"
        ]["unlimitedsvg"]
        self.assertEqual(caps["media"], "vector")
        self.assertEqual(
            caps["vector"],
            {
                "temperature": [0, 1],
                "default_temperature": 0.0,
                "max_new_tokens": 30000,
                "max_seconds": 600,
            },
        )
        self.assertFalse(caps["seed"])
        self.assertFalse(caps["steps"])

    def test_vector_capabilities_reflect_the_configured_backend_entry(self):
        config = {
            "backends": {
                "unlimitedsvg": {"temperature": 0.4, "max_new_tokens": 12000, "max_seconds": 90}
            }
        }
        caps = self._client(config).get("/backends", params={"media": "vector"}).json()[
            "capabilities"
        ]["unlimitedsvg"]
        self.assertEqual(
            caps["vector"],
            {
                "temperature": [0, 1],
                "default_temperature": 0.4,
                "max_new_tokens": 12000,
                "max_seconds": 90,
            },
        )

    def test_only_vector_backends_get_a_vector_block(self):
        capabilities = self._client().get("/backends", params={"media": "all"}).json()["capabilities"]
        for backend_id, caps in capabilities.items():
            with self.subTest(backend=backend_id):
                if backend_id == "unlimitedsvg":
                    self.assertIn("vector", caps)
                else:
                    self.assertNotIn("vector", caps)


class VectorizationsApiTests(unittest.TestCase):
    def _client(self, backend=None, *, config=CONFIG, loader=None):
        """TestClient with `backend` in the backend cache, or `get_backend` replaced
        by `loader` (a Mock) when given. Records every temp dir the server makes."""
        self.backend = backend if backend is not None else FakeVectorizer()
        self.loader = loader
        real_mkdtemp = tempfile.mkdtemp
        self.made_dirs = []

        def recording_mkdtemp(*args, **kwargs):
            path = real_mkdtemp(*args, **kwargs)
            self.made_dirs.append(Path(path))
            return path

        patches = [
            patch.object(main, "CONFIG", config),
            patch.object(tempfile, "mkdtemp", side_effect=recording_mkdtemp),
        ]
        if loader is None:
            patches.append(
                patch.dict(main._backend_cache, {"unlimitedsvg": self.backend}, clear=True)
            )
        else:
            patches.append(patch.object(main, "get_backend", loader))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        client = TestClient(main.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.temp_before = _listing(main._TEMP_DIR)
        return client

    def _post(self, client, **body):
        payload = {"image": {"image_url": _data_url()}, "model": "unlimitedsvg", **body}
        return client.post("/images/vectorizations", json=payload)

    def _forbidden_loader(self):
        return Mock(side_effect=AssertionError("the model must not be loaded for this request"))

    def _assert_released_and_cleaned(self, request_id=None):
        self.assertNotIn("unlimitedsvg", main._backend_in_use, "backend not released")
        if request_id is not None:
            self.assertNotIn(request_id, main._active_cancellations)
            self.assertNotIn(request_id, main._active_progress)
        for directory in self.made_dirs:
            self.assertFalse(directory.exists(), f"temp dir {directory} not cleaned up")
        for call in getattr(self.backend, "calls", []):
            self.assertFalse(Path(call["config"]["output_file"]).exists(), "output not cleaned up")
            self.assertFalse(Path(call["media"][0]).exists(), "input copy not cleaned up")
            if call["input_dir"] != main._TEMP_DIR:
                self.assertFalse(call["input_dir"].exists(), "input dir not cleaned up")
        self.assertEqual(_listing(main._TEMP_DIR), self.temp_before, "stray files in the temp dir")

    # -- success -------------------------------------------------------------

    def test_success_returns_svg_png_preview_and_source_size(self):
        client = self._client()
        response = self._post(client)

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIsInstance(body["created"], int)
        (item,) = body["data"]
        self.assertEqual(set(item), {"svg", "b64_json", "width", "height"})
        self.assertEqual(item["svg"], RED_SVG)
        self.assertEqual((item["width"], item["height"]), (64, 48))

        png = base64.b64decode(item["b64_json"])
        self.assertTrue(png.startswith(PNG_MAGIC))
        with Image.open(BytesIO(png)) as preview:
            self.assertEqual(preview.format, "PNG")
            self.assertEqual(preview.size, (1024, 1024))
            self.assertEqual(preview.convert("RGB").getpixel((512, 512)), (255, 0, 0))
        self._assert_released_and_cleaned()

    def test_preview_is_rendered_from_the_svg_with_a_1024_longest_edge(self):
        client = self._client(FakeVectorizer(svg=WIDE_SVG))
        (item,) = self._post(client).json()["data"]
        with Image.open(BytesIO(base64.b64decode(item["b64_json"]))) as preview:
            self.assertEqual(preview.size, (1024, 512))
        self.assertEqual(base64.b64decode(item["b64_json"]), svgtools.render_preview(WIDE_SVG))
        # the reported size is the source's, not the SVG's
        self.assertEqual((item["width"], item["height"]), (64, 48))

    def test_route_sanitizes_what_the_backend_left_behind(self):
        # Defence in depth: the HTTP layer ships these bytes to browsers, so it must not
        # trust whatever file a backend wrote (the real backend already sanitizes; this
        # guards against a future backend or a regression that does not).
        hostile = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="48" viewBox="0 0 64 48" '
            'onload="alert(1)"><script>alert(2)</script>'
            '<rect width="64" height="48" fill="#f00"/>'
            '<use href="https://evil.example/x.svg#a"/></svg>'
        )
        client = self._client(FakeVectorizer(svg=hostile))
        response = self._post(client)

        self.assertEqual(response.status_code, 200, response.text)
        (item,) = response.json()["data"]
        for needle in ("script", "alert", "onload", "evil.example"):
            self.assertNotIn(needle, item["svg"])
        self.assertIn("<rect", item["svg"])
        with Image.open(BytesIO(base64.b64decode(item["b64_json"]))) as preview:
            self.assertEqual(preview.convert("RGB").getpixel((100, 100)), (255, 0, 0))
        self._assert_released_and_cleaned()

    def test_unusable_backend_output_is_422_not_500(self):
        for label, output in [("not svg", "just some prose"), ("malformed", "<svg><g></svg>"), ("empty", "")]:
            with self.subTest(output=label):
                client = self._client(FakeVectorizer(svg=output))
                response = self._post(client)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertTrue(response.json()["detail"])
                self._assert_released_and_cleaned()

    def test_backend_receives_one_readable_input_no_prompt_and_run_plumbing(self):
        client = self._client()
        self.assertEqual(self._post(client, request_id="vec-plumbing").status_code, 200)

        (call,) = self.backend.calls
        self.assertEqual(call["prompt"], "")
        self.assertEqual(len(call["media"]), 1)
        self.assertEqual(call["input_size"], (64, 48))
        config = call["config"]
        self.assertTrue(config["output_file"].endswith(".svg"))
        self.assertIn("cancellation_event", config)
        self.assertIn("progress_state", config)
        self.assertIsInstance(config["cancellation_event"], threading.Event)
        self.assertIsInstance(config["progress_state"], dict)
        self.assertEqual(call["in_use_during_call"], 1, "backend not marked in use while running")
        self._assert_released_and_cleaned("vec-plumbing")

    def test_temperature_is_forwarded_only_when_supplied(self):
        client = self._client()
        self.assertEqual(self._post(client).status_code, 200)
        self.assertNotIn("temperature", self.backend.calls[-1]["config"])

        self.assertEqual(self._post(client, temperature=0.3).status_code, 200)
        self.assertEqual(self.backend.calls[-1]["config"]["temperature"], 0.3)

        # 0 is a real choice (greedy decoding), not "unset"
        self.assertEqual(self._post(client, temperature=0).status_code, 200)
        self.assertEqual(self.backend.calls[-1]["config"]["temperature"], 0)

        self.assertEqual(self._post(client, temperature=1).status_code, 200)
        self.assertEqual(self.backend.calls[-1]["config"]["temperature"], 1)

    def test_temperature_outside_zero_to_one_is_422(self):
        client = self._client()
        for bad in (-0.1, 1.5):
            with self.subTest(temperature=bad):
                self.assertEqual(self._post(client, temperature=bad).status_code, 422)
        self.assertEqual(self.backend.calls, [])

    def test_width_and_height_follow_exif_orientation(self):
        client = self._client()
        response = self._post(client, image={"image_url": _exif_rotated_data_url()})
        self.assertEqual(response.status_code, 200, response.text)
        (item,) = response.json()["data"]
        self.assertEqual((item["width"], item["height"]), (100, 200))
        self._assert_released_and_cleaned()

    def test_exif_fixture_really_is_rotated(self):
        # Guards the fixture: a plain 200x100 read must differ from the oriented size.
        raw = base64.b64decode(_exif_rotated_data_url().split(",", 1)[1])
        with Image.open(BytesIO(raw)) as image:
            self.assertEqual(image.size, (200, 100))
            self.assertEqual(ImageOps.exif_transpose(image).size, (100, 200))

    def test_verbose_and_request_id_are_optional(self):
        client = self._client()
        registered = set(main._active_cancellations)
        response = client.post(
            "/images/vectorizations", json={"image": {"image_url": _data_url()}, "model": "unlimitedsvg"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["data"]), 1)
        self.assertEqual(set(main._active_cancellations), registered)
        self._assert_released_and_cleaned()

        verbose = self._post(client, verbose=True, user="someone", request_id="vec-verbose")
        self.assertEqual(verbose.status_code, 200, verbose.text)
        self._assert_released_and_cleaned("vec-verbose")

    def test_unknown_request_fields_are_ignored(self):
        client = self._client()
        self.assertEqual(self._post(client, bogus="x").status_code, 200)

    # -- model selection -----------------------------------------------------

    def test_model_defaults_to_the_only_configured_vector_backend(self):
        client = self._client()
        response = client.post("/images/vectorizations", json={"image": {"image_url": _data_url()}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.backend.calls), 1)

    def test_no_configured_vector_backend_and_no_model_is_400(self):
        client = self._client(
            loader=self._forbidden_loader(), config={"backends": {"qwenimage21": {}}}
        )
        response = client.post("/images/vectorizations", json={"image": {"image_url": _data_url()}})
        self.assertEqual(response.status_code, 400)
        self.assertIn("'model' is required", response.json()["detail"])
        self.assertIn("no vector backend is configured", response.json()["detail"])
        self.loader.assert_not_called()

    def test_several_configured_vector_backends_and_no_model_is_400(self):
        patcher = patch.dict(
            main.BACKEND_CAPABILITIES,
            {"othervector": {"seed": False, "steps": False, "media": "vector"}},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        config = {"backends": {"unlimitedsvg": {}, "othervector": {}, "qwenimage21": {}}}
        client = self._client(config=config)

        response = client.post("/images/vectorizations", json={"image": {"image_url": _data_url()}})
        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        self.assertIn("'model' is required", detail)
        self.assertIn("unlimitedsvg", detail)
        self.assertIn("othervector", detail)
        self.assertEqual(self.backend.calls, [])

        # an explicit model resolves the ambiguity
        self.assertEqual(self._post(client).status_code, 200)

    def test_model_of_another_media_kind_points_at_that_kinds_route(self):
        client = self._client(loader=self._forbidden_loader())
        expected = {
            "qwenimage21": "/images/generations",
            "kandinskyimagesr": "/images/upscales",
            "pockettts": "/audio/speech",
        }
        for model, route in expected.items():
            with self.subTest(model=model):
                response = self._post(client, model=model)
                self.assertEqual(response.status_code, 400)
                self.assertIn(route, response.json()["detail"])
        self.loader.assert_not_called()

    # -- input validation (all before the model is touched) -------------------

    def test_bad_inputs_are_400_and_never_load_the_model(self):
        client = self._client(loader=self._forbidden_loader())
        not_an_image = "data:image/png;base64," + base64.b64encode(b"definitely not an image").decode()
        cases = {
            "empty image_url": {"image_url": ""},
            "missing image_url": {},
            "bad base64 padding": {"image_url": "data:image/png;base64,A"},
            "data url without payload": {"image_url": "data:image/png;base64"},
            "garbage base64": {"image_url": "data:image/png;base64,!!!!%%%%"},
            "not an image": {"image_url": not_an_image},
            "zero bytes": {"image_url": "data:image/png;base64,"},
            "external url": {"image_url": "https://example.com/cat.png"},
        }
        for name, image in cases.items():
            with self.subTest(case=name):
                response = self._post(client, image=image)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIsInstance(response.json()["detail"], str)
        self.loader.assert_not_called()
        self._assert_released_and_cleaned()

    def test_image_is_required_by_the_schema(self):
        client = self._client(loader=self._forbidden_loader())
        response = client.post("/images/vectorizations", json={"model": "unlimitedsvg"})
        self.assertEqual(response.status_code, 422)

    def test_other_routes_reject_a_vector_backend_and_name_the_right_route(self):
        client = self._client(loader=self._forbidden_loader())
        image = {"image_url": _data_url()}
        requests = {
            "/images/generations": {"prompt": "a cat", "model": "unlimitedsvg"},
            "/images/edits": {"prompt": "a cat", "model": "unlimitedsvg", "images": [image]},
            "/images/upscales": {"image": image, "model": "unlimitedsvg"},
        }
        for path, body in requests.items():
            with self.subTest(path=path):
                response = client.post(path, json=body)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("/images/vectorizations", response.json()["detail"])

    def test_video_and_audio_routes_still_reject_a_vector_backend(self):
        client = self._client(loader=self._forbidden_loader())
        for path, body in {
            "/videos/generations": {"prompt": "a cat", "model": "unlimitedsvg"},
            "/audio/speech": {"input": "hello", "model": "unlimitedsvg"},
        }.items():
            with self.subTest(path=path):
                self.assertEqual(client.post(path, json=body).status_code, 400)
        self.loader.assert_not_called()

    # -- error mapping, release and cleanup ----------------------------------

    def test_vectorization_failed_is_422_with_the_message(self):
        client = self._client(FakeVectorizer(error=VectorizationFailed("no complete <svg> block")))
        response = self._post(client, request_id="vec-422")
        self.assertEqual(response.status_code, 422)
        self.assertIn("no complete <svg> block", response.json()["detail"])
        self._assert_released_and_cleaned("vec-422")

    def test_cancellation_is_409(self):
        client = self._client(FakeVectorizer(error=GenerationCancelled()))
        response = self._post(client, request_id="vec-409")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "Generation cancelled")
        self._assert_released_and_cleaned("vec-409")

    def test_any_other_exception_is_500(self):
        client = self._client(FakeVectorizer(error=RuntimeError("boom")))
        response = self._post(client, request_id="vec-500")
        self.assertEqual(response.status_code, 500)
        self.assertIn("boom", response.json()["detail"])
        self._assert_released_and_cleaned("vec-500")

    def test_backend_load_failure_is_500(self):
        client = self._client(loader=Mock(side_effect=RuntimeError("no gpu memory")))
        response = self._post(client, request_id="vec-load")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Backend load failed: no gpu memory")
        self.loader.assert_called_once_with("unlimitedsvg")
        self.backend = None  # nothing ran
        self._assert_released_and_cleaned("vec-load")

    def test_http_exception_from_get_backend_passes_through(self):
        busy = HTTPException(status_code=409, detail="backend 'qwenimage21' is busy generating")
        client = self._client(loader=Mock(side_effect=busy))
        response = self._post(client, request_id="vec-busy")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "backend 'qwenimage21' is busy generating")
        self.backend = None
        self._assert_released_and_cleaned("vec-busy")

    def test_backend_is_released_after_every_outcome(self):
        outcomes = [
            FakeVectorizer(),
            FakeVectorizer(error=VectorizationFailed("bad reply")),
            FakeVectorizer(error=GenerationCancelled()),
            FakeVectorizer(error=RuntimeError("boom")),
        ]
        for backend in outcomes:
            with self.subTest(error=repr(backend.error)):
                client = self._client(backend)
                self._post(client, request_id="vec-loop")
                self.assertEqual(len(backend.calls), 1)
                self._assert_released_and_cleaned("vec-loop")

    # -- progress and cancellation --------------------------------------------

    def test_progress_is_observable_and_cancel_sets_the_event_while_in_flight(self):
        started = threading.Event()
        seen = {}

        def hook(config, call):
            state = config["progress_state"]
            state["step"] = 3
            state["total_steps"] = 10
            started.set()
            seen["cancelled"] = config["cancellation_event"].wait(timeout=10)
            if seen["cancelled"]:
                raise GenerationCancelled()

        client = self._client(FakeVectorizer(hook=hook))
        outcome = {}

        def run():
            try:
                outcome["response"] = self._post(client, request_id="vec-live")
            except BaseException as exc:  # surfaced by the assertions below
                outcome["error"] = exc
                started.set()

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        deadline = 10.0
        while not started.is_set() and worker.is_alive() and deadline > 0:
            started.wait(0.05)
            deadline -= 0.05
        try:
            self.assertTrue(started.is_set(), f"backend never ran: {outcome}")

            progress = client.get("/images/progress/vec-live")
            self.assertEqual(progress.status_code, 200)
            self.assertEqual(progress.json()["request_id"], "vec-live")
            self.assertEqual(progress.json()["step"], 3)
            self.assertEqual(progress.json()["total_steps"], 10)
            self.assertIn("unlimitedsvg", main._backend_in_use)

            cancel = client.post("/images/cancellations/vec-live")
            self.assertEqual(cancel.status_code, 202)
            self.assertEqual(cancel.json(), {"request_id": "vec-live", "status": "cancelling"})
        finally:
            # unblock the fake whatever happened above
            event = main._active_cancellations.get("vec-live")
            if event is not None:
                event.set()
            worker.join(15)

        self.assertFalse(worker.is_alive())
        self.assertNotIn("error", outcome, outcome.get("error"))
        self.assertTrue(seen.get("cancelled"), "the backend's cancellation_event was never set")
        self.assertEqual(outcome["response"].status_code, 409)
        self.assertEqual(client.get("/images/progress/vec-live").status_code, 404)
        self.assertEqual(client.post("/images/cancellations/vec-live").status_code, 404)
        self._assert_released_and_cleaned("vec-live")

    def test_progress_endpoint_returns_the_live_partial_svg_verbatim(self):
        """Regression guard (expected to pass already): the progress route spreads the whole
        registered state, so a backend-published `partial_svg` reaches the client untouched."""
        client = self._client()
        partial = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="5" height="5"/></svg>'
        state = main._register_progress("vec-partial", 1)
        self.addCleanup(main._unregister_progress, "vec-partial")
        state.update(step=48, total_steps=30000, partial_svg=partial)

        response = client.get("/images/progress/vec-partial")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["request_id"], "vec-partial")
        self.assertEqual(body["step"], 48)
        self.assertEqual(body["total_steps"], 30000)
        self.assertEqual(body["partial_svg"], partial)


if __name__ == "__main__":
    unittest.main()

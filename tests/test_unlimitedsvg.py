"""unlimitedsvg vectorizer backend: config contract, request flow, progress and time limits.

The 6.7 GB model is never loaded here: `_load` is patched to install a fake model whose
`infer()` records its arguments and returns canned text. Real GPU inference (and whether
the generated SVG looks like the picture) is verified by hand, not by this file.
"""

import copy
import importlib
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import torch
from PIL import Image
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from app.backends.MediaBackend import GenerationCancelled, MediaBackend
from app.backends.vector import VectorizationFailed, svgtools

REPO = Path(__file__).resolve().parent.parent
MODULE = "app.backends.vector.unlimitedsvg"
SVG_NS = "http://www.w3.org/2000/svg"
GRAY = (127, 127, 127)
RED = (200, 40, 40)

# What the model really says: prose around a 1024-canvas SVG (it draws on 1024, not 2048).
CANNED = (
    "Sure, here is the vector version:\n```svg\n"
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024">'
    '<rect width="1024" height="1024" fill="#c82828"/>'
    "<title>café ☕</title></svg>\n```<｜end▁of▁sentence｜>"
)


def _module():
    return importlib.import_module(MODULE)


def _backend_class():
    return _module().unlimitedsvg


def _make_bundle(root: Path, *, config=True, tokenizer=True, weights=True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if config:
        (root / "config.json").write_text("{}")
    if tokenizer:
        (root / "tokenizer.json").write_text("{}")
    if weights:
        (root / "model-00001-of-000001.safetensors").write_bytes(b"\0")
    return root


def _save(path: Path, size, color=RED, fmt="PNG", exif_orientation=None) -> str:
    image = Image.new("RGB", size, color)
    kwargs = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kwargs["exif"] = exif.tobytes()
    image.save(path, format=fmt, **kwargs)
    return str(path)


class FakeModel:
    """Stands in for UnlimitedSVGForCausalLM: records infer() calls, returns canned text."""

    def __init__(self, reply=CANNED, hook=None):
        self.reply = reply
        self.hook = hook
        self.calls = []
        self.generate = MagicMock(name="generate")  # must never be swapped out by the backend
        self._generate_at_start = self.generate

    def infer(self, tokenizer, **kwargs):
        record = {
            "tokenizer": tokenizer,
            "kwargs": kwargs,
            "inference_mode": torch.is_inference_mode_enabled(),
            "generate_untouched": self.generate is self._generate_at_start,
        }
        image_file = kwargs.get("image_file")
        if image_file is not None and Path(image_file).is_file():
            with Image.open(image_file) as image:
                record["image_format"] = image.format
                image.load()
                record["image"] = image.copy()
        output_path = kwargs.get("output_path")
        record["output_path_is_dir"] = output_path is not None and Path(output_path).is_dir()
        self.calls.append(record)
        if self.hook is not None:
            self.hook(kwargs)
        return self.reply


class BackendTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.bundle = _make_bundle(self.tmp / "bundle")
        self.tokenizer = object()

    def _backend(self, reply=CANNED, hook=None, **cfg):
        """Build a backend over the dummy bundle with a fake model installed by `_load`."""
        self.fake = FakeModel(reply, hook)
        fake, tokenizer = self.fake, self.tokenizer

        def fake_load(this):
            this.model = fake
            this.tokenizer = tokenizer

        with patch.object(_backend_class(), "_load", fake_load):
            return _backend_class()({"model": str(self.bundle), **cfg})

    def _run(self, backend, size=(1000, 600), **config):
        source = _save(self.tmp / "in.png", size)
        out = self.tmp / "out" / "result.svg"
        config.setdefault("output_file", str(out))
        result = backend.execute("", config, media=[source])
        return result, Path(config["output_file"])

    def _generation_kwargs(self, backend, **config):
        self._run(backend, size=(40, 30), **config)
        return self.fake.calls[-1]["kwargs"]["generation_kwargs"]


class ConfigTests(BackendTestCase):
    def test_valid_config_is_accepted_and_loaded_once(self):
        calls = []

        def fake_load(this):
            calls.append(this.model_dir)
            this.model, this.tokenizer = FakeModel(), self.tokenizer

        with patch.object(_backend_class(), "_load", fake_load):
            backend = _backend_class()(
                {"model": str(self.bundle), "max_new_tokens": 256, "temperature": 1, "max_seconds": 0.5}
            )
        self.assertEqual(calls, [self.bundle.resolve()])
        self.assertIsInstance(backend, MediaBackend)
        for value in (256, 30000):
            with self.subTest(max_new_tokens=value):
                self._backend(max_new_tokens=value)
        for value in (0, 0.25, 1, 1.0):
            with self.subTest(temperature=value):
                self._backend(temperature=value)
        for value in (0.001, 1, 600):
            with self.subTest(max_seconds=value):
                self._backend(max_seconds=value)

    def test_invalid_values_raise_value_error_naming_the_key_before_loading(self):
        bad = [
            ("max_new_tokens", 255),
            ("max_new_tokens", 30001),
            ("max_new_tokens", True),
            ("max_new_tokens", 1000.5),
            ("max_new_tokens", "1000"),
            ("temperature", -0.1),
            ("temperature", 1.1),
            ("temperature", True),
            ("temperature", "0.5"),
            ("temperature", float("nan")),
            ("max_seconds", 0),
            ("max_seconds", -5),
            ("max_seconds", True),
            ("max_seconds", "600"),
        ]
        for key, value in bad:
            with self.subTest(key=key, value=value):
                loader = MagicMock()
                with patch.object(_backend_class(), "_load", loader):
                    with self.assertRaisesRegex(ValueError, key):
                        _backend_class()({"model": str(self.bundle), key: value})
                loader.assert_not_called()

    def test_urls_are_rejected_as_model(self):
        loader = MagicMock()
        with patch.object(_backend_class(), "_load", loader):
            for url in ("https://huggingface.co/baidu/Unlimited-SVG", "hf://baidu/Unlimited-SVG"):
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "model"):
                    _backend_class()({"model": url})
        loader.assert_not_called()

    def test_missing_pieces_are_named_before_loading(self):
        loader = MagicMock()
        cases = {
            "no_weights": (dict(weights=False), ["safetensors"], ["config.json", "tokenizer.json"]),
            "no_tokenizer": (dict(tokenizer=False), ["tokenizer.json"], ["config.json", "safetensors"]),
            "no_config": (dict(config=False), ["config.json"], ["tokenizer.json", "safetensors"]),
            "only_weights": (dict(config=False, tokenizer=False), ["config.json", "tokenizer.json"], ["safetensors"]),
        }
        with patch.object(_backend_class(), "_load", loader):
            for name, (flags, present_in_message, absent_from_message) in cases.items():
                with self.subTest(case=name):
                    directory = _make_bundle(self.tmp / name, **flags)
                    with self.assertRaises(FileNotFoundError) as ctx:
                        _backend_class()({"model": str(directory)})
                    for piece in present_in_message:
                        self.assertIn(piece, str(ctx.exception))
                    for piece in absent_from_message:
                        self.assertNotIn(piece, str(ctx.exception))
            with self.subTest(case="no_such_directory"), self.assertRaises(FileNotFoundError):
                _backend_class()({"model": str(self.tmp / "nope")})
        loader.assert_not_called()

    def test_relative_model_path_resolves_against_the_working_directory(self):
        _make_bundle(self.tmp / "rel" / "bundle")
        previous = os.getcwd()
        os.chdir(self.tmp / "rel")
        self.addCleanup(os.chdir, previous)
        backend = self._backend_with_model("bundle")
        self.assertEqual(Path(backend.model_dir).resolve(), (self.tmp / "rel" / "bundle").resolve())

    def _backend_with_model(self, model):
        def fake_load(this):
            this.model, this.tokenizer = FakeModel(), self.tokenizer

        with patch.object(_backend_class(), "_load", fake_load):
            return _backend_class()({"model": model})

    def test_callers_config_is_never_mutated(self):
        config = {"model": str(self.bundle), "temperature": 0.2, "max_seconds": 30}
        snapshot = copy.deepcopy(config)

        def fake_load(this):
            this.model, this.tokenizer = FakeModel(), self.tokenizer

        with patch.object(_backend_class(), "_load", fake_load):
            first = _backend_class()(config)
            second = _backend_class()(config)
        self.assertEqual(config, snapshot)
        self.assertIsNot(first.backend_config, config)
        first.backend_config["temperature"] = 0.9
        self.assertEqual(config, snapshot)
        self.assertEqual(second.backend_config["temperature"], 0.2)

    @unittest.skipUnless(
        (REPO / "models" / "unlimited-svg" / "model-00001-of-000001.safetensors").is_file(),
        "local model bundle not downloaded",
    )
    def test_default_model_dir_is_models_unlimited_svg_in_the_project(self):
        self.assertEqual(_module().PROJECT_ROOT, REPO)

        def fake_load(this):
            this.model, this.tokenizer = FakeModel(), self.tokenizer

        with patch.object(_backend_class(), "_load", fake_load):
            backend = _backend_class()()
        self.assertEqual(Path(backend.model_dir), REPO / "models" / "unlimited-svg")

    def test_load_hands_the_model_dir_to_the_vendored_runtime(self):
        runtime = importlib.import_module("app.backends.vector.unlimited_svg.runtime")
        fake_model, fake_tokenizer = FakeModel(), object()
        with patch.object(_backend_class(), "_load", lambda this: None):
            backend = _backend_class()({"model": str(self.bundle)})
        with patch.object(runtime, "load", return_value=(fake_model, fake_tokenizer)) as load:
            backend._load()
        load.assert_called_once()
        self.assertEqual(Path(load.call_args.args[0]), self.bundle.resolve())
        self.assertIs(backend.model, fake_model)
        self.assertIs(backend.tokenizer, fake_tokenizer)


class InferContractTests(BackendTestCase):
    def test_model_is_called_exactly_as_the_runtime_expects(self):
        backend = self._backend()
        result, out = self._run(backend, size=(1000, 600))

        (call,) = self.fake.calls
        self.assertIs(call["tokenizer"], self.tokenizer)
        kwargs = dict(call["kwargs"])
        self.assertNotIn("save_results", kwargs)
        self.assertNotIn("test_compress", kwargs)
        self.assertEqual(kwargs.pop("prompt"), "<image> SVG:")
        self.assertEqual(kwargs.pop("base_size"), 2048)
        self.assertEqual(kwargs.pop("image_size"), 2048)
        self.assertIs(kwargs.pop("crop_mode"), False)
        self.assertIs(kwargs.pop("eval_mode"), True)
        image_file = kwargs.pop("image_file")
        output_path = kwargs.pop("output_path")
        generation_kwargs = kwargs.pop("generation_kwargs")
        self.assertEqual(kwargs, {}, "unexpected extra infer() arguments")

        self.assertTrue(call["output_path_is_dir"])
        self.assertTrue(call["inference_mode"], "infer() must run inside torch.inference_mode()")
        self.assertTrue(call["generate_untouched"], "model.generate must never be replaced")
        self.assertFalse(Path(image_file).exists(), "temporary model input was not cleaned up")
        self.assertFalse(Path(output_path).exists(), "temporary directory was not cleaned up")

        self.assertEqual(generation_kwargs["max_new_tokens"], 30000)
        self.assertIsInstance(generation_kwargs["logits_processor"], LogitsProcessorList)
        self.assertIsInstance(generation_kwargs["stopping_criteria"], StoppingCriteriaList)
        mod = _module()
        self.assertTrue(any(isinstance(p, mod.ProgressTracker) for p in generation_kwargs["logits_processor"]))
        self.assertTrue(any(isinstance(c, mod.TimeLimit) for c in generation_kwargs["stopping_criteria"]))
        self.assertEqual(result, str(out))
        self.assertIs(self.fake.generate, self.fake._generate_at_start)

    def test_model_input_is_the_source_letterboxed_on_a_gray_2048_square(self):
        backend = self._backend()
        self._run(backend, size=(1000, 600))

        call = self.fake.calls[0]
        self.assertEqual(call["image_format"], "PNG")
        image = call["image"]
        self.assertEqual((image.mode, image.size), ("RGB", (2048, 2048)))
        x, y, w, h = svgtools.pad_geometry(1000, 600)
        self.assertEqual(image.getpixel((1024, y // 2)), GRAY)
        self.assertEqual(image.getpixel((1024, 2047 - y // 2)), GRAY)
        self.assertEqual(image.getpixel((x + w // 2, y + h // 2)), RED)
        self.assertEqual(image.getpixel((5, y + 5)), RED)

    def test_exif_rotation_is_applied_before_padding_and_sizing(self):
        backend = self._backend()
        source = _save(self.tmp / "rot.jpg", (200, 100), fmt="JPEG", exif_orientation=6)
        out = self.tmp / "rot.svg"
        backend.execute("", {"output_file": str(out)}, media=[source])

        image = self.fake.calls[0]["image"]
        self.assertEqual(image.getpixel((5, 1024)), GRAY, "portrait source must leave gray bars left and right")
        self.assertEqual(image.getpixel((2042, 1024)), GRAY)
        self.assertLess(
            max(abs(a - b) for a, b in zip(image.getpixel((1024, 1024)), RED)), 12, "JPEG-tolerance colour check"
        )
        root = ET.fromstring(out.read_text(encoding="utf-8"))
        self.assertEqual((root.get("width"), root.get("height")), ("100", "200"))
        self._assert_view_box(root, 100, 200)

    def _assert_view_box(self, root, source_w, source_h, canvas=1024):
        x, y, w, h = svgtools.pad_geometry(source_w, source_h)
        scale = canvas / svgtools.PAD_SIZE
        expected = [x * scale, y * scale, w * scale, h * scale]
        actual = [float(v) for v in root.get("viewBox").replace(",", " ").split()]
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(got, want, delta=0.01)

    def test_svg_is_cropped_to_the_source_aspect_and_written_as_utf8(self):
        backend = self._backend()
        result, out = self._run(backend, size=(1000, 600))

        self.assertEqual(result, str(out))
        self.assertTrue(out.parent.is_dir())
        text = out.read_bytes().decode("utf-8")
        self.assertIn("café ☕", text)
        self.assertNotIn("```", text)
        self.assertNotIn("sentence", text)
        root = ET.fromstring(text)
        self.assertEqual(root.tag, f"{{{SVG_NS}}}svg")
        self.assertEqual((root.get("width"), root.get("height")), ("1000", "600"))
        self._assert_view_box(root, 1000, 600)
        self.assertEqual(root.get("viewBox"), "0 205 1024 614.5")

    def test_default_output_file_lives_under_the_project_tmp_dir(self):
        backend = self._backend()
        with patch.object(_module(), "PROJECT_ROOT", self.tmp / "root"):
            result = backend.execute("", {}, media=[_save(self.tmp / "in.png", (30, 30))])
        self.assertEqual(Path(result), self.tmp / "root" / "tmp" / "unlimitedsvg_output.svg")
        self.assertTrue(Path(result).is_file())
        self.assertIsInstance(result, str)

    def test_model_output_is_sanitized_before_it_is_written(self):
        hostile = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" onload="alert(1)">'
            "<script>alert(2)</script>"
            '<rect width="10" height="10" onclick="alert(3)" fill="red"/>'
            "</svg>"
        )
        backend = self._backend(reply=hostile)
        _, out = self._run(backend, size=(50, 50))

        text = out.read_text(encoding="utf-8")
        for forbidden in ("<script", "alert", "onload", "onclick"):
            self.assertNotIn(forbidden, text)
        self.assertIn("<rect", text)

    def test_prompt_is_ignored_and_stale_prompt_state_is_cleared(self):
        backend = self._backend()
        backend.last_imagegen_prompt = "stale"
        out = self.tmp / "o.svg"
        backend.execute("draw a cat", {"output_file": str(out)}, media=[_save(self.tmp / "in.png", (20, 20))])
        self.assertEqual(self.fake.calls[0]["kwargs"]["prompt"], "<image> SVG:")
        self.assertIsNone(backend.last_imagegen_prompt)

    def test_exactly_one_input_image_is_required(self):
        backend = self._backend()
        one = _save(self.tmp / "a.png", (10, 10))
        for media in ([], [one, one]):
            with self.subTest(count=len(media)), self.assertRaisesRegex(ValueError, "takes exactly one input image"):
                backend.execute("", {"output_file": str(self.tmp / "x.svg")}, media=media)
        self.assertEqual(self.fake.calls, [])

    def test_dispose_releases_the_model(self):
        backend = self._backend()
        self.assertIsNotNone(backend.model)
        backend.dispose()
        self.assertIsNone(backend.model)


class SamplingPrecedenceTests(BackendTestCase):
    def test_defaults_are_greedy_with_the_documented_token_budget(self):
        kwargs = self._generation_kwargs(self._backend())
        self.assertEqual(kwargs["max_new_tokens"], 30000)
        self.assertIs(kwargs["do_sample"], False)
        self.assertNotIn("temperature", kwargs)

    def test_backend_config_overrides_the_defaults(self):
        kwargs = self._generation_kwargs(self._backend(max_new_tokens=1000, temperature=0.4))
        self.assertEqual(kwargs["max_new_tokens"], 1000)
        self.assertIs(kwargs["do_sample"], True)
        self.assertEqual(kwargs["temperature"], 0.4)

    def test_request_overrides_backend_config(self):
        backend = self._backend(max_new_tokens=1000, temperature=0.4)
        kwargs = self._generation_kwargs(backend, max_new_tokens=500, temperature=0.7)
        self.assertEqual(kwargs["max_new_tokens"], 500)
        self.assertIs(kwargs["do_sample"], True)
        self.assertEqual(kwargs["temperature"], 0.7)

    def test_a_request_temperature_of_zero_beats_a_sampling_backend_config(self):
        kwargs = self._generation_kwargs(self._backend(temperature=0.4), temperature=0)
        self.assertIs(kwargs["do_sample"], False)
        self.assertNotIn("temperature", kwargs)

    def test_max_seconds_comes_from_the_backend_config(self):
        mod = _module()
        with patch.object(mod, "TimeLimit", wraps=mod.TimeLimit) as limit:
            self._generation_kwargs(self._backend(max_seconds=42))
        (call,) = limit.call_args_list
        self.assertEqual(call.args[0] if call.args else call.kwargs["max_seconds"], 42)

    def test_requests_do_not_leak_into_each_other(self):
        backend = self._backend(temperature=0.0)
        first = self._generation_kwargs(backend, temperature=0.9, max_new_tokens=300)
        second = self._generation_kwargs(backend)
        self.assertIsNot(first, second)
        self.assertIsNot(first["logits_processor"], second["logits_processor"])
        self.assertIsNot(first["stopping_criteria"], second["stopping_criteria"])
        self.assertEqual((first["max_new_tokens"], first["temperature"]), (300, 0.9))
        self.assertEqual(second["max_new_tokens"], 30000)
        self.assertNotIn("temperature", second)
        self.assertIs(second["do_sample"], False)
        self.assertEqual(backend.backend_config.get("temperature", 0.0), 0.0)
        self.assertIs(self.fake.generate, self.fake._generate_at_start)


class FailureTests(BackendTestCase):
    def test_truncated_output_names_both_knobs_and_writes_nothing(self):
        truncated = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><path d="M0 0L10 10'
        backend = self._backend(reply=truncated)
        with self.assertRaises(VectorizationFailed) as ctx:
            _, out = self._run(backend, size=(50, 50))
        self.assertIn("max_new_tokens", str(ctx.exception))
        self.assertIn("max_seconds", str(ctx.exception))
        self.assertFalse((self.tmp / "out" / "result.svg").exists())

    def test_unusable_replies_fail_without_writing_a_file(self):
        for name, reply in {
            "prose only": "I am sorry, I cannot do that.",
            "malformed xml": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><g></svg>',
        }.items():
            with self.subTest(reply=name):
                backend = self._backend(reply=reply)
                with self.assertRaises(VectorizationFailed):
                    self._run(backend, size=(50, 50))
                self.assertFalse((self.tmp / "out" / "result.svg").exists())

    def test_cancellation_before_the_run_aborts_and_writes_nothing(self):
        backend = self._backend()
        event = Event()
        event.set()
        out = self.tmp / "o.svg"
        with self.assertRaises(GenerationCancelled):
            backend.execute(
                "",
                {"output_file": str(out), "cancellation_event": event},
                media=[_save(self.tmp / "in.png", (20, 20))],
            )
        self.assertFalse(out.exists())

    def test_cancellation_during_generation_propagates_untouched(self):
        event = Event()

        def drive(kwargs):
            event.set()
            ids, scores = torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 10)
            for processor in kwargs["generation_kwargs"]["logits_processor"]:
                processor(ids, scores)

        backend = self._backend(hook=drive)
        out = self.tmp / "o.svg"
        with self.assertRaises(GenerationCancelled) as ctx:
            backend.execute(
                "",
                {"output_file": str(out), "cancellation_event": event},
                media=[_save(self.tmp / "in.png", (20, 20))],
            )
        self.assertIs(type(ctx.exception), GenerationCancelled)
        self.assertFalse(out.exists())

    def test_progress_is_reported_in_tokens_against_the_effective_budget(self):
        state = {}

        def drive(kwargs):
            ids, scores = torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 10)
            for _ in range(20):
                for processor in kwargs["generation_kwargs"]["logits_processor"]:
                    processor(ids, scores)

        backend = self._backend(hook=drive)
        self._run(backend, size=(20, 20), progress_state=state, max_new_tokens=777)
        self.assertEqual(state["total_steps"], 777)
        self.assertGreaterEqual(state["step"], 16)

    def test_a_missing_progress_state_is_tolerated(self):
        def drive(kwargs):
            ids, scores = torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 10)
            for processor in kwargs["generation_kwargs"]["logits_processor"]:
                processor(ids, scores)

        backend = self._backend(hook=drive)
        _, out = self._run(backend, size=(20, 20))
        self.assertTrue(out.is_file())


class ProgressTrackerTests(unittest.TestCase):
    IDS = torch.zeros(1, 4, dtype=torch.long)

    def _scores(self):
        return torch.arange(10, dtype=torch.float32).unsqueeze(0)

    def test_is_a_logits_processor_that_returns_the_scores_unchanged(self):
        tracker = _module().ProgressTracker(MagicMock(), {}, 1000)
        self.assertIsInstance(tracker, LogitsProcessor)
        scores = self._scores()
        before = scores.clone()
        self.assertIs(tracker(self.IDS, scores), scores)
        self.assertTrue(torch.equal(scores, before))

    def test_counts_tokens_and_checks_cancellation_every_call(self):
        backend, config = MagicMock(), {}
        tracker = _module().ProgressTracker(backend, config, 1000)
        for expected in range(1, 6):
            tracker(self.IDS, self._scores())
            self.assertEqual(tracker.count, expected)
        self.assertEqual(backend.raise_if_cancelled.call_count, 5)
        backend.raise_if_cancelled.assert_called_with(config)

    def test_reports_progress_on_the_first_token_and_every_sixteenth(self):
        state = {}
        tracker = _module().ProgressTracker(MagicMock(), {"progress_state": state}, 4096)
        seen = {}
        for n in range(1, 40):
            tracker(self.IDS, self._scores())
            seen[n] = dict(state)
        self.assertEqual(seen[1], {"step": 1, "total_steps": 4096})
        self.assertEqual(seen[15]["step"], 1)
        self.assertEqual(seen[16], {"step": 16, "total_steps": 4096})
        self.assertEqual(seen[31]["step"], 16)
        self.assertEqual(seen[32]["step"], 32)
        self.assertEqual(seen[39]["step"], 32)

    def test_missing_progress_state_is_fine(self):
        tracker = _module().ProgressTracker(MagicMock(), {}, 1000)
        for _ in range(20):
            tracker(self.IDS, self._scores())
        self.assertEqual(tracker.count, 20)

    def test_cancellation_raises_from_the_real_base_class_check(self):
        event = Event()
        tracker = _module().ProgressTracker(MediaBackend(), {"cancellation_event": event}, 1000)
        tracker(self.IDS, self._scores())
        event.set()
        with self.assertRaises(GenerationCancelled):
            tracker(self.IDS, self._scores())


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class TimeLimitTests(unittest.TestCase):
    def _ids(self, batch=3):
        return torch.zeros(batch, 5, dtype=torch.long)

    def test_is_a_stopping_criterion_returning_one_flag_per_sequence(self):
        limit = _module().TimeLimit(10, clock=FakeClock())
        self.assertIsInstance(limit, StoppingCriteria)
        result = limit(self._ids(3), torch.zeros(3, 8))
        self.assertEqual(result.dtype, torch.bool)
        self.assertEqual(tuple(result.shape), (3,))

    def test_does_not_stop_before_the_deadline_and_stops_after_it(self):
        clock = FakeClock(1000.0)  # time already on the clock at construction does not count
        limit = _module().TimeLimit(10, clock=clock)
        self.assertFalse(limit.timed_out)
        clock.now = 1009.9
        self.assertFalse(limit(self._ids(), torch.zeros(3, 8)).any())
        self.assertFalse(limit.timed_out)
        clock.now = 1010.1
        result = limit(self._ids(), torch.zeros(3, 8), extra="ignored")
        self.assertTrue(result.all())
        self.assertTrue(limit.timed_out)

    def test_none_never_stops(self):
        clock = FakeClock()
        limit = _module().TimeLimit(None, clock=clock)
        clock.now += 10**9
        self.assertFalse(limit(self._ids(), torch.zeros(3, 8)).any())
        self.assertFalse(limit.timed_out)

    def test_works_inside_a_stopping_criteria_list(self):
        clock = FakeClock()
        criteria = StoppingCriteriaList([_module().TimeLimit(5, clock=clock)])
        self.assertFalse(criteria(self._ids(2), torch.zeros(2, 8)).any())
        clock.now += 6
        self.assertTrue(criteria(self._ids(2), torch.zeros(2, 8)).all())

    def test_default_clock_is_monotonic_time(self):
        limit = _module().TimeLimit(3600)
        self.assertFalse(limit(self._ids(), torch.zeros(3, 8)).any())


if __name__ == "__main__":
    unittest.main()

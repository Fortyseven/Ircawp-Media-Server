"""GPU-free contract tests for the SenseNova-U1.6 Q4_0 GGUF backend.

The upstream runtime is replaced by a fake whose model calls the step predictors
once per step, as the real denoise loop does. These prove wiring (loading args,
sizing, sampling arguments, hooks, metadata), not GPU inference or image quality.
"""

import contextlib
import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from app.backends.MediaBackend import GenerationCancelled, MediaBackend

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GGUF_NAME = "SenseNova-U1.6-8B-MoT-Q4_0.gguf"


class FakeModel:
    def __init__(self):
        self.calls = []
        self.predictor_calls = 0
        self.after_first_step = None

    def _t2i_predict_cfg(self, *args, **kwargs):
        # Like upstream, the guided predictor calls the plain one (twice here,
        # as in the un-batched path), so naive wrapping would count 3 per step.
        self.predictor_calls += 1
        self._t2i_predict_v()
        self._t2i_predict_v()

    def _t2i_predict_v(self, *args, **kwargs):
        self.predictor_calls += 1

    def t2i_generate(self, tokenizer, prompt, **kwargs):
        self.calls.append((tokenizer, prompt, kwargs))
        for step in range(kwargs["num_steps"]):
            self._t2i_predict_cfg()
            if step == 0 and self.after_first_step is not None:
                self.after_first_step()
        width, height = kwargs["image_size"]
        return torch.zeros(1, 3, height, width)


class Sensenovau16Tests(unittest.TestCase):
    def setUp(self):
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)
        self.model_dir = self.directory / "model"
        self.model_dir.mkdir()
        for name in ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            (self.model_dir / name).write_text("{}")
        self.gguf = self.model_dir / GGUF_NAME
        self.gguf.write_bytes(b"mocked gguf")
        self.output = self.directory / "result.png"

        self.model = FakeModel()
        self.tokenizer = object()
        self.loader = Mock(return_value=(self.model, self.tokenizer))
        self.offload = Mock(side_effect=lambda model, *a, **k: contextlib.nullcontext(model))
        self.utils = SimpleNamespace(
            load_model_and_tokenizer_for_format=self.loader,
            make_offload_ctx=self.offload,
            vram_mode_to_prefetch_count=lambda mode: {
                "full": 0, "fast": 2, "balanced": 2, "low": 1
            }[mode],
            vram_mode_keeps_generation_resident=lambda mode: mode == "fast",
        )
        self.runtime = SimpleNamespace(set_attn_backend=Mock())
        self.enterContext(
            patch(
                "app.backends.image.sensenovau16._import_runtime",
                return_value=(self.runtime, self.utils),
            )
        )

    def module(self):
        return importlib.import_module("app.backends.image.sensenovau16")

    def backend(self, **overrides):
        return self.module().sensenovau16({"model_dir": str(self.model_dir), **overrides})

    def request(self, **overrides):
        return {"output_file": str(self.output), "width": 96, "height": 64, "seed": 7, **overrides}

    def test_is_media_backend_without_scheduler_family(self):
        cls = self.module().sensenovau16
        self.assertTrue(issubclass(cls, MediaBackend))
        self.assertIsNone(cls.scheduler_family)

    def test_capabilities_entry(self):
        from app.main import BACKEND_CAPABILITIES

        caps = BACKEND_CAPABILITIES["sensenovau16"]
        self.assertEqual(caps["cfg"], "cfg_scale")
        self.assertTrue(caps["seed"])
        self.assertNotIn("scheduler_family", caps)
        self.assertNotIn("negative_prompt", caps)

    def test_defaults_are_absolute_project_paths(self):
        module = self.module()
        self.assertEqual(Path(module.DEFAULT_MODEL_DIR), PROJECT_ROOT / "models" / "sensenova-u1.6")
        self.assertTrue(Path(module.VENDOR_SRC).is_absolute())

    def test_bad_paths_stop_before_loading(self):
        cls = self.module().sensenovau16
        for bad in ("https://huggingface.co/x/y.gguf", "hf.co/x/y.gguf"):
            with self.assertRaises(ValueError):
                cls({"model_dir": str(self.model_dir), "gguf": bad})
        with self.assertRaises(FileNotFoundError):
            cls({"model_dir": str(self.model_dir), "gguf": str(self.directory / "no.gguf")})
        (self.model_dir / "vocab.json").unlink()
        with self.assertRaises(FileNotFoundError):
            cls({"model_dir": str(self.model_dir)})
        self.loader.assert_not_called()

    def test_invalid_vram_mode_stops_before_loading(self):
        with self.assertRaises(KeyError):
            self.backend(vram_mode="turbo")
        self.loader.assert_not_called()

    def test_loads_local_gguf_through_runtime(self):
        self.backend()
        args, kwargs = self.loader.call_args
        self.assertEqual(args[0], str(self.model_dir))
        self.assertEqual(kwargs["model_format"], "gguf")
        self.assertEqual(kwargs["gguf_checkpoint"], str(self.gguf))
        self.assertIs(kwargs["dtype"], torch.bfloat16)
        self.assertTrue(kwargs["for_offload"])  # default mode is balanced
        self.runtime.set_attn_backend.assert_called_once_with("sdpa")

    def test_full_mode_does_not_load_for_offload(self):
        self.backend(vram_mode="full")
        self.assertFalse(self.loader.call_args.kwargs["for_offload"])

    def test_does_not_mutate_caller_config(self):
        config = {"model_dir": str(self.model_dir)}
        self.module().sensenovau16(config)
        self.assertEqual(config, {"model_dir": str(self.model_dir)})

    def test_execute_passes_sampling_args_and_saves_metadata(self):
        backend = self.backend()
        path, prompt = backend.execute("  a fox  ", self.request())
        tokenizer, sent_prompt, kwargs = self.model.calls[0]
        self.assertIs(tokenizer, self.tokenizer)
        self.assertEqual(sent_prompt, "a fox")
        self.assertEqual(prompt, "a fox")
        self.assertEqual(kwargs["num_steps"], 50)
        self.assertEqual(kwargs["cfg_scale"], 4.0)
        self.assertEqual(kwargs["timestep_shift"], 3.0)
        self.assertEqual(kwargs["seed"], 7)
        self.assertEqual(kwargs["image_size"], (96, 64))
        self.assertFalse(kwargs["think_mode"])
        self.assertEqual(kwargs["batch_size"], 1)
        with Image.open(path) as image:
            self.assertEqual(image.size, (96, 64))
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.text["seed"], "7")
            self.assertEqual(image.text["inference_steps"], "50")
            self.assertEqual(image.text["guidance_scale"], "4.0")
            self.assertEqual(image.text["model"], "sensenovau16")
        self.assertEqual(backend.last_imagegen_prompt, "a fox")

    def test_steps_and_cfg_from_config_then_request(self):
        self.backend(steps=20, cfg_scale=2.5).execute("x", self.request())
        kwargs = self.model.calls[-1][2]
        self.assertEqual((kwargs["num_steps"], kwargs["cfg_scale"]), (20, 2.5))
        self.backend(steps=20, cfg_scale=2.5).execute("x", self.request(steps=8, cfg_scale=1.0))
        kwargs = self.model.calls[-1][2]
        self.assertEqual((kwargs["num_steps"], kwargs["cfg_scale"]), (8, 1.0))

    def test_sizes_snap_to_multiples_of_32_and_metadata_reports_actual(self):
        backend = self.backend()
        path, _ = backend.execute("x", self.request(width=1008, height=1000))
        self.assertEqual(self.model.calls[-1][2]["image_size"], (1024, 992))
        with Image.open(path) as image:
            self.assertEqual(image.size, (1024, 992))
            self.assertEqual(image.text["width"], "1024")
        backend.execute("x", self.request(width=8, height=8))
        self.assertEqual(self.model.calls[-1][2]["image_size"], (32, 32))

    def test_dimensions_from_aspect_and_max_output_size(self):
        backend = self.backend()
        config = {"output_file": str(self.output), "aspect": "16:9", "seed": 1}
        backend.execute("x", {**config, "max_output_size": 1024})
        self.assertEqual(self.model.calls[-1][2]["image_size"], (1024, 576))
        backend.execute("x", {**config, "max_output_size": 512, "aspect": "1:2"})
        self.assertEqual(self.model.calls[-1][2]["image_size"], (256, 512))

    def test_input_images_are_rejected(self):
        with self.assertRaises(ValueError):
            self.backend().execute("x", self.request(), media=["a.png"])
        self.assertEqual(self.model.calls, [])

    def test_progress_is_reported_per_step(self):
        state = {}
        self.backend().execute("x", self.request(steps=5, progress_state=state))
        self.assertEqual(state, {"step": 5, "total_steps": 5})

    def test_plain_predictor_without_guidance_counts_one_step_each(self):
        state = {}
        original = self.model.t2i_generate

        def unguided(tokenizer, prompt, **kwargs):
            self.model.calls.append((tokenizer, prompt, kwargs))
            for _ in range(kwargs["num_steps"]):
                self.model._t2i_predict_v()
            width, height = kwargs["image_size"]
            return torch.zeros(1, 3, height, width)

        self.model.t2i_generate = unguided
        self.backend().execute("x", self.request(steps=4, cfg_scale=1.0, progress_state=state))
        self.assertEqual(state, {"step": 4, "total_steps": 4})
        self.model.t2i_generate = original

    def test_hook_is_per_request_and_not_left_installed(self):
        backend = self.backend()
        state = {}
        backend.execute("x", self.request(steps=3, progress_state=state))
        # A later call without a progress state must not touch the old one.
        backend.execute("x", self.request(steps=3))
        self.assertEqual(state["step"], 3)
        self.assertEqual(self.model.predictor_calls, 3 * 6)

    def test_cancellation_stops_mid_generation_and_writes_nothing(self):
        cancel = Event()
        backend = self.backend()
        self.model.after_first_step = cancel.set
        with self.assertRaises(GenerationCancelled):
            backend.execute("x", self.request(steps=10, cancellation_event=cancel))
        # One guided step ran (1 cfg + 2 inner calls); the next raised before any work.
        self.assertEqual(self.model.predictor_calls, 3)
        self.assertFalse(self.output.exists())
        # The per-request hook was reset: a fresh request runs normally.
        self.model.after_first_step = None
        backend.execute("x", self.request(steps=2))
        self.assertTrue(self.output.exists())

    def test_batch_id_changes_default_filename(self):
        backend = self.backend()
        with patch.object(backend, "_save_image_with_metadata") as save:
            path, _ = backend.execute("x", {"width": 32, "height": 32, "seed": 1}, batch_id="b1")
        self.assertTrue(path.endswith("sensenovau16.b1.png"))
        self.assertEqual(save.call_args.args[1], path)


if __name__ == "__main__":
    unittest.main()

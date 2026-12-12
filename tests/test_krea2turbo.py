"""GPU-free contract tests for the local GGUF Krea-2-Turbo backend.

These use a mocked pipeline; they prove wiring, not GPU inference or image quality.
"""

import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from app.backends.MediaBackend import GenerationCancelled, MediaBackend


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF = PROJECT_ROOT / "models" / "krea2_turbo_Q4_K_S.gguf"


class Krea2TurboTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)
        self.gguf = self.directory / "transformer.gguf"
        self.gguf.write_bytes(b"mocked krea2 transformer")
        self.output = self.directory / "result.png"
        self.transformer_loader = self.enterContext(
            patch("diffusers.Krea2Transformer2DModel.from_single_file")
        )
        self.real_state_loader = self.module()._load_gguf_state_dict
        self.state_loader = self.enterContext(
            patch("app.backends.image.krea2turbo._load_gguf_state_dict")
        )
        self.pipe = Mock(side_effect=self.render)
        self.pipeline_loader = self.enterContext(
            patch("diffusers.Krea2Pipeline.from_pretrained", return_value=self.pipe)
        )
        self.fast_offload = self.enterContext(
            patch("app.backends.image.krea2turbo.install_fast_offload")
        )

    def render(self, **kwargs):
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]), "teal")
        return Mock(images=[image])

    def module(self):
        return importlib.import_module("app.backends.image.krea2turbo")

    def backend(self, **overrides):
        return self.module().krea2turbo({"gguf": str(self.gguf), **overrides})

    def request(self, **overrides):
        return {
            "output_file": str(self.output),
            "width": 96,
            "height": 64,
            "seed": 123456,
            **overrides,
        }

    def test_is_media_backend_without_scheduler_family(self):
        cls = self.module().krea2turbo
        self.assertTrue(issubclass(cls, MediaBackend))
        self.assertIsNone(cls.scheduler_family)

    def test_capabilities_entry_matches_backend(self):
        from app.main import BACKEND_CAPABILITIES

        caps = BACKEND_CAPABILITIES["krea2turbo"]
        self.assertTrue(caps["seed"])
        self.assertIs(caps["steps"], False)
        self.assertNotIn("cfg", caps)
        self.assertNotIn("scheduler_family", caps)

    def test_gguf_state_dict_restores_flattened_projector_shape(self):
        import torch

        raw = {"text_fusion.projector.weight": torch.zeros(12), "x": torch.zeros(3)}
        with patch(
            "diffusers.models.model_loading_utils.load_gguf_checkpoint",
            return_value=raw,
        ):
            out = self.real_state_loader("ignored.gguf")
        self.assertEqual(tuple(out["text_fusion.projector.weight"].shape), (1, 12))
        self.assertEqual(tuple(out["x"].shape), (3,))

    def test_default_gguf_is_absolute_project_path(self):
        self.assertEqual(Path(self.module().DEFAULT_GGUF), DEFAULT_GGUF)
        self.assertTrue(DEFAULT_GGUF.is_absolute())

    def test_remote_or_missing_gguf_stops_before_loading(self):
        cls = self.module().krea2turbo
        for bad in ("https://huggingface.co/x/y/resolve/main/m.gguf", "hf.co/x/m.gguf"):
            with self.assertRaises(ValueError):
                cls({"gguf": bad})
        with self.assertRaises(FileNotFoundError):
            cls({"gguf": str(self.directory / "missing.gguf")})
        self.transformer_loader.assert_not_called()
        self.pipeline_loader.assert_not_called()

    def test_loads_local_gguf_with_base_model_config_and_4bit_encoder(self):
        self.backend()
        args, kwargs = self.transformer_loader.call_args
        self.state_loader.assert_called_once_with(str(self.gguf))
        self.assertIs(args[0], self.state_loader.return_value)
        self.assertEqual(kwargs["config"], "krea/Krea-2-Turbo")
        self.assertEqual(kwargs["subfolder"], "transformer")
        self.assertIn("quantization_config", kwargs)
        pipe_args, pipe_kwargs = self.pipeline_loader.call_args
        self.assertEqual(pipe_args[0], "krea/Krea-2-Turbo")
        self.assertIs(pipe_kwargs["transformer"], self.transformer_loader.return_value)
        mapping = pipe_kwargs["quantization_config"].quant_mapping
        self.assertTrue(mapping["text_encoder"].load_in_4bit)
        self.pipe.enable_model_cpu_offload.assert_called_once()
        self.fast_offload.assert_called_once_with(self.pipe)

    def test_fast_offload_and_text_encoder_quant_can_be_disabled(self):
        self.backend(fast_offload=False, text_encoder_4bit=False)
        self.fast_offload.assert_not_called()
        self.assertNotIn("quantization_config", self.pipeline_loader.call_args.kwargs)

    def test_does_not_mutate_caller_config(self):
        config = {"gguf": str(self.gguf)}
        self.module().krea2turbo(config)
        self.assertEqual(config, {"gguf": str(self.gguf)})

    def test_execute_is_cfg_free_eight_step_with_seeded_generator_and_metadata(self):
        backend = self.backend()
        path, prompt = backend.execute("  a fox in snow  ", self.request())
        kwargs = self.pipe.call_args.kwargs
        self.assertEqual(prompt, "a fox in snow")
        self.assertEqual(kwargs["num_inference_steps"], 8)
        self.assertEqual(kwargs["guidance_scale"], 0.0)
        self.assertNotIn("negative_prompt", kwargs)
        self.assertEqual((kwargs["width"], kwargs["height"]), (96, 64))
        with Image.open(path) as image:
            self.assertEqual(image.size, (96, 64))
            self.assertEqual(image.text["seed"], "123456")
            self.assertEqual(image.text["inference_steps"], "8")
            self.assertEqual(image.text["model"], "krea2turbo")
        self.assertEqual(backend.last_imagegen_prompt, "a fox in snow")

    def test_same_seed_reaches_generator_state(self):
        backend = self.backend()
        backend.execute("x", self.request(seed=7))
        first = self.pipe.call_args.kwargs["generator"].initial_seed()
        self.assertEqual(first, 7)

    def test_steps_override_and_config_default(self):
        self.backend(steps=6).execute("x", self.request())
        self.assertEqual(self.pipe.call_args.kwargs["num_inference_steps"], 6)
        self.backend().execute("x", self.request(steps=4))
        self.assertEqual(self.pipe.call_args.kwargs["num_inference_steps"], 4)

    def test_dimensions_from_aspect_and_max_output_size(self):
        backend = self.backend()
        config = {"output_file": str(self.output), "aspect": "16:9", "seed": 1}
        backend.execute("x", config)
        kwargs = self.pipe.call_args.kwargs
        self.assertEqual((kwargs["width"], kwargs["height"]), (1024, 576))
        backend.execute("x", {**config, "max_output_size": 512, "aspect": "1:2"})
        kwargs = self.pipe.call_args.kwargs
        self.assertEqual((kwargs["width"], kwargs["height"]), (256, 512))

    def test_non_multiple_of_16_size_is_rejected(self):
        with self.assertRaises(ValueError):
            self.backend().execute("x", self.request(width=100, height=64))
        self.pipe.assert_not_called()

    def test_input_images_are_rejected(self):
        with self.assertRaises(ValueError):
            self.backend().execute("x", self.request(), media=["a.png"])
        self.pipe.assert_not_called()

    def test_cancellation_callback_is_installed_and_propagates(self):
        cancel = Event()
        cancel.set()
        backend = self.backend()

        def run(**kwargs):
            kwargs["callback_on_step_end"](self.pipe, 0, 0, {"latents": None})
            return self.render(**kwargs)

        self.pipe.side_effect = run
        with self.assertRaises(GenerationCancelled):
            backend.execute("x", self.request(cancellation_event=cancel))
        self.assertFalse(self.output.exists())

    def test_batch_id_changes_default_filename(self):
        backend = self.backend()
        with patch.object(backend, "_save_image_with_metadata") as save:
            path, _ = backend.execute(
                "x", {"width": 32, "height": 32, "seed": 1}, batch_id="b1"
            )
        self.assertTrue(path.endswith("krea2turbo.b1.png"))
        self.assertEqual(save.call_args.args[1], path)


if __name__ == "__main__":
    unittest.main()

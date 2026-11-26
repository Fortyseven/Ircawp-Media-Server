"""Tests for the minimaxh3flashvideo backend (distilled HyperFlow H3 Flash), GPU-free.

The backend is a thin subclass of minimaxh3video: same stable-diffusion.cpp
sd-server, but the checkpoint is few-step distilled, so the schedule is a fixed
sigma preset (4, 6 or 8 steps) sent as `custom_sigmas` with the euler sampler.
"""

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import fake_sd_server
import app.main as main
from app.backends.video.minimaxh3video import DEFAULT_FILES, minimaxh3video

# Copied from sd.cpp examples/common/common.cpp (flow shift 12 already applied).
PRESETS = {
    4: [1.0, 0.962575853, 0.755781889, 0.312497854, 0.0],
    6: [1.0, 0.982655942, 0.914642572, 0.674755692, 0.385223746, 0.159055337, 0.0],
    8: [
        1.0, 0.993909776, 0.9842875, 0.966063678,
        0.923076928, 0.834942341, 0.696852028, 0.468753338, 0.0,
    ],
}
FLASH_DIFFUSION_MODEL = (
    "models/minimax-h3-video/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
)
COMMON_CPP = (
    Path(__file__).resolve().parent.parent
    / "vendor/stable-diffusion.cpp/examples/common/common.cpp"
)


def flash_class():
    """Imported lazily so a missing module fails the tests, not collection."""
    from app.backends.video.minimaxh3flashvideo import minimaxh3flashvideo

    return minimaxh3flashvideo


class PresetFidelityTests(unittest.TestCase):
    @unittest.skipUnless(
        COMMON_CPP.is_file(),
        f"sd.cpp checkout not present ({COMMON_CPP}); cannot cross-check presets",
    )
    def test_presets_match_the_stable_diffusion_cpp_source(self):
        source = COMMON_CPP.read_text()

        for steps, expected in PRESETS.items():
            with self.subTest(steps=steps):
                match = re.search(
                    rf'"hyperflow-h3-flash-{steps}"\)\s*\{{\s*'
                    rf'sigmas_str\s*=\s*"([^"]+)"',
                    source,
                )
                self.assertIsNotNone(match, f"hyperflow-h3-flash-{steps} not found")
                parsed = [float(v) for v in match.group(1).split(",")]
                self.assertEqual(parsed, expected)


@unittest.skipUnless(fake_sd_server.ffmpeg_available(), "ffmpeg/ffprobe not installed")
class FlashBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(os.path.realpath(self._tmp.name))
        self.wrapper = fake_sd_server.make_wrapper(self.dir)
        self.video = fake_sd_server.make_webm(self.dir / "clip.webm")
        self.models = {}
        for key in ("diffusion_model", "llm", "vae", "audio_vae"):
            path = self.dir / f"{key}.bin"
            path.write_bytes(b"x")
            self.models[key] = str(path)
        env = patch.dict(
            os.environ,
            {"FAKE_SD_DIR": str(self.dir), "FAKE_SD_VIDEO": str(self.video)},
        )
        env.start()
        self.addCleanup(env.stop)
        self.out = self.dir / "out"
        self.out.mkdir()

    def _config(self, **overrides):
        config = {"sd_server": str(self.wrapper), **self.models, "startup_timeout": 15}
        config.update(overrides)
        return config

    def _backend(self, **overrides):
        backend = flash_class()(self._config(**overrides))
        backend._server.poll_interval = 0.01
        self.addCleanup(backend.dispose)
        return backend

    def _request(self, **overrides):
        config = {"output_file": str(self.out / "clip.mp4")}
        config.update(overrides)
        return config

    def _events(self):
        path = self.dir / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def _vid_gen_bodies(self):
        return [e["body"] for e in self._events() if e["event"] == "vid_gen"]

    @staticmethod
    def _probe(path):
        raw = subprocess.check_output(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
             "-show_format", str(path)]
        )
        return json.loads(raw)

    # -- identity -------------------------------------------------------------

    def test_model_id_is_minimaxh3flashvideo(self):
        self.assertEqual(flash_class().model_id, "minimaxh3flashvideo")

    def test_it_is_a_variant_of_the_minimaxh3video_backend(self):
        self.assertTrue(issubclass(flash_class(), minimaxh3video))

    def test_default_output_file_is_named_after_the_model_id(self):
        backend = self._backend()
        target = Path("/tmp/ircawp_generated/minimaxh3flashvideo.mp4")
        self.addCleanup(target.unlink, missing_ok=True)

        path, _ = backend.execute("a cat", {"seed": 1})

        self.assertEqual(path, str(target))
        self.assertTrue(target.exists())

    def test_batch_output_file_is_named_after_the_model_id(self):
        backend = self._backend()
        target = Path("/tmp/ircawp_generated/minimaxh3flashvideo.flashtest.mp4")
        self.addCleanup(target.unlink, missing_ok=True)

        path, _ = backend.execute("a cat", {"seed": 1}, batch_id="flashtest")

        self.assertEqual(path, str(target))
        self.assertTrue(target.exists())

    # -- sigma schedule ---------------------------------------------------------

    def test_body_carries_euler_cfg_free_params_and_the_default_six_step_preset(self):
        backend = self._backend()

        backend.execute("a cat", self._request(seed=3))

        (body,) = self._vid_gen_bodies()
        params = body["sample_params"]
        self.assertEqual(params["sample_method"], "euler")
        self.assertEqual(params["guidance"], {"txt_cfg": 1.0})
        self.assertEqual(params["custom_sigmas"], PRESETS[6])

    def test_each_configured_step_count_selects_its_exact_preset(self):
        for steps, sigmas in PRESETS.items():
            with self.subTest(steps=steps):
                self._reset_events()
                backend = self._backend(steps=steps)

                backend.execute("a cat", self._request(seed=3))

                (body,) = self._vid_gen_bodies()
                params = body["sample_params"]
                self.assertEqual(params["custom_sigmas"], sigmas)
                self.assertEqual(params["sample_method"], "euler")
                self.assertEqual(params["guidance"], {"txt_cfg": 1.0})

    def test_numeric_string_steps_are_accepted(self):
        backend = self._backend(steps="4")

        backend.execute("a cat", self._request(seed=3))

        (body,) = self._vid_gen_bodies()
        self.assertEqual(body["sample_params"]["custom_sigmas"], PRESETS[4])

    def test_sample_steps_when_sent_matches_the_number_of_steps_in_the_schedule(self):
        for steps in PRESETS:
            with self.subTest(steps=steps):
                self._reset_events()
                backend = self._backend(steps=steps)

                backend.execute("a cat", self._request(seed=3))

                (body,) = self._vid_gen_bodies()
                params = body["sample_params"]
                if "sample_steps" in params:
                    self.assertEqual(
                        params["sample_steps"], len(params["custom_sigmas"]) - 1
                    )
                    self.assertEqual(params["sample_steps"], steps)

    def test_a_none_steps_value_means_the_default_of_six(self):
        backend = self._backend(steps=None)

        backend.execute("a cat", self._request(seed=3))

        (body,) = self._vid_gen_bodies()
        self.assertEqual(body["sample_params"]["custom_sigmas"], PRESETS[6])

    def test_unsupported_step_counts_fail_before_the_server_is_started(self):
        for bad in (5, 0, 12, 7, -4, "abc", ""):
            with self.subTest(steps=bad):
                with self.assertRaises(ValueError):
                    flash_class()(self._config(steps=bad))

                self.assertFalse((self.dir / "argv.json").exists())
                self.assertEqual(self._events(), [])

    def test_a_per_request_steps_value_is_ignored(self):
        backend = self._backend(steps=4)

        backend.execute("a cat", self._request(seed=3, steps=8))
        backend.execute("a cat", self._request(seed=3, steps=2))

        first, second = self._vid_gen_bodies()
        self.assertEqual(first["sample_params"]["custom_sigmas"], PRESETS[4])
        self.assertEqual(second["sample_params"]["custom_sigmas"], PRESETS[4])

    def test_a_per_request_steps_value_is_ignored_under_the_default_preset(self):
        backend = self._backend()

        backend.execute("a cat", self._request(seed=3, steps=8))

        (body,) = self._vid_gen_bodies()
        self.assertEqual(body["sample_params"]["custom_sigmas"], PRESETS[6])

    def _reset_events(self):
        (self.dir / "events.jsonl").unlink(missing_ok=True)

    # -- generation record ------------------------------------------------------

    def test_embedded_record_names_the_model_and_counts_steps_not_sigmas(self):
        backend = self._backend()

        path, _ = backend.execute("a cat", self._request(seed=7, frames=25))

        record = json.loads(self._probe(path)["format"]["tags"]["comment"])
        self.assertEqual(record["model"], "minimaxh3flashvideo")
        self.assertEqual(record["steps"], 6)
        self.assertEqual(record["seed"], 7)
        self.assertEqual(record["frames"], 39)

    def test_embedded_record_steps_follow_the_configured_preset_not_the_request(self):
        backend = self._backend(steps=8)

        path, _ = backend.execute("a cat", self._request(seed=7, steps=2))

        record = json.loads(self._probe(path)["format"]["tags"]["comment"])
        self.assertEqual(record["steps"], 8)

    # -- model files --------------------------------------------------------------

    def _in_models_cwd(self):
        """A working directory holding every default (relative) model file."""
        cwd = self.dir / "cwd"
        for relative in (FLASH_DIFFUSION_MODEL, *DEFAULT_FILES.values()):
            path = cwd / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        previous = os.getcwd()
        os.chdir(cwd)
        self.addCleanup(os.chdir, previous)
        return cwd

    def _launch_argv(self):
        return json.loads((self.dir / "argv.json").read_text())

    def test_default_diffusion_model_is_the_hyperflow_flash_gguf(self):
        cwd = self._in_models_cwd()
        backend = flash_class()({"sd_server": str(self.wrapper), "startup_timeout": 15})
        backend._server.poll_interval = 0.01
        self.addCleanup(backend.dispose)

        argv = self._launch_argv()

        self.assertEqual(
            argv[argv.index("--diffusion-model") + 1],
            str(cwd / FLASH_DIFFUSION_MODEL),
        )

    def test_other_model_files_keep_the_parents_defaults(self):
        cwd = self._in_models_cwd()
        backend = flash_class()({"sd_server": str(self.wrapper), "startup_timeout": 15})
        backend._server.poll_interval = 0.01
        self.addCleanup(backend.dispose)

        argv = self._launch_argv()

        for flag, key in (
            ("--llm", "llm"),
            ("--vae", "vae"),
            ("--audio-vae", "audio_vae"),
        ):
            self.assertEqual(
                argv[argv.index(flag) + 1], str(cwd / DEFAULT_FILES[key])
            )

    def test_explicit_diffusion_model_overrides_the_default(self):
        self._in_models_cwd()
        backend = flash_class()(
            {
                "sd_server": str(self.wrapper),
                "startup_timeout": 15,
                "diffusion_model": self.models["diffusion_model"],
            }
        )
        backend._server.poll_interval = 0.01
        self.addCleanup(backend.dispose)

        argv = self._launch_argv()

        self.assertEqual(
            argv[argv.index("--diffusion-model") + 1], self.models["diffusion_model"]
        )

    def test_server_is_still_started_cfg_free_with_all_four_components(self):
        self._backend()

        argv = self._launch_argv()
        for flag, key in (
            ("--diffusion-model", "diffusion_model"),
            ("--llm", "llm"),
            ("--vae", "vae"),
            ("--audio-vae", "audio_vae"),
        ):
            self.assertEqual(argv[argv.index(flag) + 1], self.models[key])
        self.assertEqual(argv[argv.index("--cfg-scale") + 1], "1.0")


@unittest.skipUnless(fake_sd_server.ffmpeg_available(), "ffmpeg/ffprobe not installed")
class ParentRegressionTests(unittest.TestCase):
    """The plain minimaxh3video keeps its stepped schedule (no sigma preset)."""

    def test_parent_still_sends_sample_steps_and_no_custom_sigmas_or_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(os.path.realpath(tmp))
            wrapper = fake_sd_server.make_wrapper(directory)
            video = fake_sd_server.make_webm(directory / "clip.webm")
            models = {}
            for key in ("diffusion_model", "llm", "vae", "audio_vae"):
                path = directory / f"{key}.bin"
                path.write_bytes(b"x")
                models[key] = str(path)
            out = directory / "out"
            out.mkdir()
            env = {"FAKE_SD_DIR": str(directory), "FAKE_SD_VIDEO": str(video)}
            with patch.dict(os.environ, env):
                backend = minimaxh3video(
                    {"sd_server": str(wrapper), **models, "startup_timeout": 15}
                )
                backend._server.poll_interval = 0.01
                try:
                    backend.execute(
                        "a cat", {"output_file": str(out / "clip.mp4"), "steps": 3, "seed": 1}
                    )
                finally:
                    backend.dispose()

            events = [
                json.loads(line)
                for line in (directory / "events.jsonl").read_text().splitlines()
            ]
            (body,) = [e["body"] for e in events if e["event"] == "vid_gen"]
            params = body["sample_params"]
            self.assertEqual(params["sample_steps"], 3)
            self.assertNotIn("custom_sigmas", params)
            self.assertNotIn("sample_method", params)


class FlashCapabilityTests(unittest.TestCase):
    CONFIG = {"backends": {"minimaxh3flashvideo": {}, "qwenimage21": {}}}

    def _client(self):
        patches = [
            patch.object(main, "CONFIG", self.CONFIG),
            patch.object(main, "get_backend", return_value=object()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        client = TestClient(main.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def test_capabilities_declare_a_seeded_video_backend_without_steps(self):
        caps = main.BACKEND_CAPABILITIES["minimaxh3flashvideo"]

        self.assertIs(caps["seed"], True)
        self.assertIs(caps["steps"], False)
        self.assertEqual(caps["media"], "video")

    def test_it_is_listed_under_media_video_with_steps_disabled(self):
        client = self._client()

        body = client.get("/backends", params={"media": "video"}).json()

        self.assertEqual(body["backends"], ["minimaxh3flashvideo"])
        caps = body["capabilities"]["minimaxh3flashvideo"]
        self.assertEqual(caps["media"], "video")
        self.assertTrue(caps["seed"])
        self.assertFalse(caps["steps"])

    def test_it_is_not_in_the_default_image_listing(self):
        client = self._client()

        body = client.get("/backends").json()

        self.assertEqual(body["backends"], ["qwenimage21"])
        self.assertNotIn("minimaxh3flashvideo", body["capabilities"])


if __name__ == "__main__":
    unittest.main()

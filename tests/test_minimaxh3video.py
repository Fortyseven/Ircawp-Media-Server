"""Tests for the minimaxh3video backend (sd.cpp server client), GPU-free."""

import base64
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from PIL import Image

import fake_sd_server
from app.backends.MediaBackend import GenerationCancelled
from app.backends.video.minimaxh3video import minimaxh3video, snap_frames, snap_size


class SnapTests(unittest.TestCase):
    def test_frames_snap_up_to_the_17k_plus_5_grid_with_a_minimum_of_5(self):
        cases = {1: 5, 5: 5, 6: 22, 22: 22, 25: 39, 56: 56, 120: 124, 124: 124}
        for requested, expected in cases.items():
            with self.subTest(requested=requested):
                self.assertEqual(snap_frames(requested), expected)

    def test_size_snaps_up_to_multiples_of_32(self):
        self.assertEqual(snap_size(850, 470), (864, 480))
        self.assertEqual(snap_size(864, 480), (864, 480))
        self.assertEqual(snap_size(1, 33), (32, 64))


@unittest.skipUnless(fake_sd_server.ffmpeg_available(), "ffmpeg/ffprobe not installed")
class BackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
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
        backend = minimaxh3video(self._config(**overrides))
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

    # -- construction ---------------------------------------------------------

    def test_missing_model_file_fails_before_any_process_is_started(self):
        os.remove(self.models["llm"])

        with self.assertRaises(FileNotFoundError):
            minimaxh3video(self._config())

        self.assertFalse((self.dir / "argv.json").exists())

    def test_remote_model_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            minimaxh3video(self._config(llm="https://example.com/te.gguf"))

    def test_missing_server_binary_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            minimaxh3video(self._config(sd_server=str(self.dir / "nope")))

    def test_server_is_started_with_all_four_components_and_cfg_free_flags(self):
        self._backend()

        argv = json.loads((self.dir / "argv.json").read_text())
        for flag, key in (
            ("--diffusion-model", "diffusion_model"),
            ("--llm", "llm"),
            ("--vae", "vae"),
            ("--audio-vae", "audio_vae"),
        ):
            self.assertEqual(argv[argv.index(flag) + 1], self.models[key])
        self.assertEqual(argv[argv.index("--backend") + 1], "te=cpu")
        self.assertEqual(argv[argv.index("--cfg-scale") + 1], "1.0")
        self.assertEqual(argv[argv.index("--rng") + 1], "cpu")

    # -- generation -----------------------------------------------------------

    def test_execute_returns_an_mp4_with_h264_video_and_aac_audio(self):
        backend = self._backend()

        path, final_prompt = backend.execute(
            "  a cat surfing  ", self._request(seed=7, steps=2)
        )

        self.assertEqual(path, str(self.out / "clip.mp4"))
        self.assertEqual(final_prompt, "a cat surfing")
        codecs = {s["codec_type"]: s["codec_name"] for s in self._probe(path)["streams"]}
        self.assertEqual(codecs, {"video": "h264", "audio": "aac"})

    def test_mp4_embeds_the_generation_record(self):
        backend = self._backend()

        path, _ = backend.execute("a cat", self._request(seed=7, steps=2, frames=25))

        comment = self._probe(path)["format"]["tags"]["comment"]
        record = json.loads(comment)
        self.assertEqual(record["prompt"], "a cat")
        self.assertEqual(record["seed"], 7)
        self.assertEqual(record["model"], "minimaxh3video")
        self.assertEqual(record["steps"], 2)
        self.assertEqual(record["frames"], 39)
        self.assertNotIn("keyframes", record)

    def test_mp4_record_counts_keyframes_when_given(self):
        backend = self._backend()

        path, _ = backend.execute(
            "a cat", self._request(seed=7, steps=1), media=[self._image("a.png")]
        )

        record = json.loads(self._probe(path)["format"]["tags"]["comment"])
        self.assertEqual(record["keyframes"], 1)

    def test_request_body_uses_snapped_size_frames_cfg_one_and_requested_seed(self):
        backend = self._backend()

        backend.execute(
            "a cat",
            self._request(width=850, height=470, frames=25, seed=11, steps=3),
        )

        (body,) = self._vid_gen_bodies()
        self.assertEqual((body["width"], body["height"]), (864, 480))
        self.assertEqual(body["video_frames"], 39)
        self.assertEqual(body["fps"], 24)
        self.assertEqual(body["seed"], 11)
        self.assertEqual(body["sample_params"]["sample_steps"], 3)
        self.assertEqual(body["sample_params"]["guidance"]["txt_cfg"], 1.0)
        self.assertEqual(body["output_format"], "webm")

    def test_seconds_convert_to_frames_and_explicit_frames_win(self):
        backend = self._backend()

        backend.execute("a cat", self._request(seconds=5, steps=1))
        backend.execute("a cat", self._request(seconds=5, frames=6, steps=1))

        first, second = self._vid_gen_bodies()
        self.assertEqual(first["video_frames"], 124)
        self.assertEqual(second["video_frames"], 22)

    def test_defaults_apply_when_the_request_gives_no_size_frames_or_steps(self):
        backend = self._backend()

        backend.execute("a cat", self._request())

        (body,) = self._vid_gen_bodies()
        self.assertEqual((body["width"], body["height"]), (864, 480))
        self.assertEqual(body["video_frames"], 56)
        self.assertEqual(body["sample_params"]["sample_steps"], 8)

    def test_backend_config_overrides_the_defaults(self):
        backend = self._backend(width=640, height=384, frames=22, steps=4)

        backend.execute("a cat", self._request())

        (body,) = self._vid_gen_bodies()
        self.assertEqual((body["width"], body["height"]), (640, 384))
        self.assertEqual(body["video_frames"], 22)
        self.assertEqual(body["sample_params"]["sample_steps"], 4)

    def test_oversized_canvases_are_shrunk_to_the_pixel_cap_keeping_their_shape(self):
        backend = self._backend()

        path, _ = backend.execute(
            "a cat", self._request(width=1920, height=1080, steps=1)
        )

        (body,) = self._vid_gen_bodies()
        self.assertLessEqual(body["width"] * body["height"], 960 * 544)
        self.assertEqual((body["width"] % 32, body["height"] % 32), (0, 0))
        self.assertAlmostEqual(body["width"] / body["height"], 16 / 9, delta=0.1)
        # The record reports what was really rendered, not what was asked for.
        record = json.loads(self._probe(path)["format"]["tags"]["comment"])
        self.assertEqual((record["width"], record["height"]), (body["width"], body["height"]))

    def test_the_pixel_cap_is_configurable_and_can_be_disabled(self):
        tight = self._backend(max_pixels=640 * 384)
        tight.execute("a cat", self._request(width=864, height=480, steps=1))
        off = self._backend(max_pixels=0)
        off.execute("a cat", self._request(width=1920, height=1088, steps=1))

        capped, uncapped = self._vid_gen_bodies()
        self.assertLessEqual(capped["width"] * capped["height"], 640 * 384)
        self.assertEqual((uncapped["width"], uncapped["height"]), (1920, 1088))

    def test_the_documented_presets_fit_under_the_default_cap(self):
        backend = self._backend()
        sizes = [(864, 480), (640, 384), (960, 544), (480, 864), (384, 640), (512, 512)]

        for width, height in sizes:
            backend.execute("a cat", self._request(width=width, height=height, steps=1))

        sent = [(b["width"], b["height"]) for b in self._vid_gen_bodies()]
        self.assertEqual(sent, sizes)

    def test_a_random_seed_is_chosen_and_recorded_when_none_is_given(self):
        backend = self._backend()

        path, _ = backend.execute("a cat", self._request(steps=1))

        (body,) = self._vid_gen_bodies()
        self.assertIsInstance(body["seed"], int)
        self.assertGreaterEqual(body["seed"], 0)
        record = json.loads(self._probe(path)["format"]["tags"]["comment"])
        self.assertEqual(record["seed"], body["seed"])

    def test_empty_prompt_is_rejected_before_contacting_the_server(self):
        backend = self._backend()

        with self.assertRaises(ValueError):
            backend.execute("   ", self._request())

        self.assertEqual(self._vid_gen_bodies(), [])

    # -- keyframes ------------------------------------------------------------

    def _image(self, name, size=(64, 48)):
        path = self.dir / name
        Image.new("RGB", size, (200, 30, 30)).save(path)
        return str(path)

    def test_one_keyframe_is_sent_as_init_image(self):
        backend = self._backend()
        first = self._image("a.png")

        backend.execute("a cat", self._request(steps=1), media=[first])

        (body,) = self._vid_gen_bodies()
        self.assertEqual(
            base64.b64decode(body["init_image"]), Path(first).read_bytes()
        )
        self.assertNotIn("end_image", body)

    def test_two_keyframes_are_sent_as_init_and_end_images(self):
        backend = self._backend()
        first, last = self._image("a.png"), self._image("b.png", (32, 32))

        backend.execute("a cat", self._request(steps=1), media=[first, last])

        (body,) = self._vid_gen_bodies()
        self.assertEqual(base64.b64decode(body["init_image"]), Path(first).read_bytes())
        self.assertEqual(base64.b64decode(body["end_image"]), Path(last).read_bytes())

    def test_more_than_two_keyframes_are_rejected(self):
        backend = self._backend()
        images = [self._image(f"{i}.png") for i in range(3)]

        with self.assertRaises(ValueError):
            backend.execute("a cat", self._request(), media=images)

        self.assertEqual(self._vid_gen_bodies(), [])

    def test_an_unreadable_keyframe_is_rejected(self):
        backend = self._backend()
        broken = self.dir / "broken.png"
        broken.write_bytes(b"not an image")

        with self.assertRaises(ValueError):
            backend.execute("a cat", self._request(), media=[str(broken)])

    # -- progress, cancellation, failure -----------------------------------------

    def test_progress_state_reports_phases_and_steps_then_clears_the_phase(self):
        backend = self._backend()
        state = {"n": 1, "image_index": 0, "step": 0, "total_steps": 0}
        phases = []

        class Recording(dict):
            def __setitem__(self, key, value):
                if key == "phase":
                    phases.append(value)
                super().__setitem__(key, value)

        state = Recording(state)
        backend.execute(
            "a cat", self._request(steps=3, seed=1, progress_state=state)
        )

        deduped = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
        self.assertEqual(
            deduped,
            ["queued", "encoding prompt", "denoising", "decoding", "encoding video"],
        )
        self.assertEqual(state["step"], 3)
        self.assertEqual(state["total_steps"], 3)
        self.assertNotIn("phase", state)

    def test_cancellation_aborts_the_server_job_and_leaves_no_output(self):
        backend = self._backend()
        event = Event()
        state = {"n": 1, "image_index": 0, "step": 0, "total_steps": 0}

        class Trigger(dict):
            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                if key == "step" and value >= 1:
                    event.set()

        with self.assertRaises(GenerationCancelled):
            backend.execute(
                "HOLD this",
                self._request(steps=4, cancellation_event=event, progress_state=Trigger(state)),
            )

        self.assertFalse((self.out / "clip.mp4").exists())
        self.assertEqual(len([e for e in self._events() if e["event"] == "cancel"]), 1)

    def test_a_cancelled_request_is_not_sent_to_the_server_at_all(self):
        backend = self._backend()
        event = Event()
        event.set()

        with self.assertRaises(GenerationCancelled):
            backend.execute("a cat", self._request(cancellation_event=event))

        self.assertEqual(self._vid_gen_bodies(), [])

    def test_server_failure_surfaces_the_error_and_leaves_no_output(self):
        backend = self._backend()

        with self.assertRaises(RuntimeError) as raised:
            backend.execute("FAIL now", self._request(steps=2))

        self.assertIn("boom: out of memory", str(raised.exception))
        self.assertFalse((self.out / "clip.mp4").exists())

    # -- lifecycle ----------------------------------------------------------------

    def test_dispose_stops_the_server_and_is_idempotent(self):
        backend = self._backend()
        process = backend._server._process

        backend.dispose()
        backend.dispose()

        self.assertIsNotNone(process.poll())

    def test_execute_restarts_a_server_that_died_between_requests(self):
        backend = self._backend()
        backend.execute("a cat", self._request(steps=1))
        backend._server._process.kill()
        backend._server._process.wait(timeout=5)

        path, _ = backend.execute("a cat again", self._request(steps=1))

        self.assertTrue(Path(path).exists())
        self.assertTrue(backend._server.alive)


if __name__ == "__main__":
    unittest.main()

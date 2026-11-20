"""Tests for the stable-diffusion.cpp server process/client wrapper."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fake_sd_server
from app.backends.MediaBackend import GenerationCancelled
from app.backends.video.sdserver import SdServer


class SdServerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.wrapper = fake_sd_server.make_wrapper(self.dir)
        self.video = self.dir / "clip.bin"
        self.video.write_bytes(b"not-a-real-video")
        env = patch.dict(
            os.environ,
            {"FAKE_SD_DIR": str(self.dir), "FAKE_SD_VIDEO": str(self.video)},
        )
        env.start()
        self.addCleanup(env.stop)

    def _server(self, args=None, **kwargs):
        server = SdServer(
            str(self.wrapper),
            args or ["--llm", "x.gguf"],
            startup_timeout=15,
            poll_interval=0.01,
            **kwargs,
        )
        self.addCleanup(server.close)
        return server

    def _events(self):
        path = self.dir / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_start_launches_process_on_loopback_with_the_given_args(self):
        server = self._server(["--llm", "x.gguf", "--backend", "te=cpu"])
        server.start()

        self.assertTrue(server.alive)
        argv = json.loads((self.dir / "argv.json").read_text())
        self.assertEqual(argv[argv.index("--listen-ip") + 1], "127.0.0.1")
        self.assertIn("--listen-port", argv)
        self.assertEqual(argv[argv.index("--llm") + 1], "x.gguf")
        self.assertEqual(argv[argv.index("--backend") + 1], "te=cpu")

    def test_start_reports_the_log_when_the_process_dies_during_startup(self):
        with patch.dict(os.environ, {"FAKE_SD_FAIL_START": "1"}):
            server = self._server()
            with self.assertRaises(RuntimeError) as raised:
                server.start()

        self.assertIn("cannot load model", str(raised.exception))
        self.assertFalse(server.alive)

    def test_close_terminates_the_process_and_is_idempotent(self):
        server = self._server()
        server.start()

        server.close()
        server.close()

        self.assertFalse(server.alive)

    def test_run_job_streams_progress_stages_and_returns_the_result(self):
        server = self._server()
        server.start()
        seen = []

        result = server.run_job(
            {"prompt": "a cat", "sample_params": {"sample_steps": 3}},
            on_progress=seen.append,
        )

        stages = []
        for progress in seen:
            if not stages or stages[-1] != progress["stage"]:
                stages.append(progress["stage"])
        self.assertEqual(
            stages,
            [
                "waiting",
                "conditioning",
                "sampling",
                "audio_decode",
                "vae_decode",
                "encoding",
            ],
        )
        sampling = [p for p in seen if p["stage"] == "sampling"]
        self.assertEqual([p["completed"] for p in sampling], [0, 1, 2, 3])
        self.assertTrue(all(p["total"] == 3 for p in sampling))
        self.assertEqual(result["mime_type"], "video/webm")
        self.assertEqual(result["frame_count"], fake_sd_server.FRAME_COUNT)
        self.assertEqual(result["fps"], 24)

    def test_run_job_cancels_the_server_job_and_raises_cancelled(self):
        server = self._server()
        server.start()
        seen = []

        def cancel_once_sampling(progress):
            seen.append(progress)

        def is_cancelled():
            return any(p["stage"] == "sampling" for p in seen)

        with self.assertRaises(GenerationCancelled):
            server.run_job(
                {"prompt": "HOLD forever", "sample_params": {"sample_steps": 4}},
                on_progress=cancel_once_sampling,
                is_cancelled=is_cancelled,
            )

        cancels = [e for e in self._events() if e["event"] == "cancel"]
        self.assertEqual(len(cancels), 1)

    def test_run_job_raises_with_the_servers_error_message_on_failure(self):
        server = self._server()
        server.start()

        with self.assertRaises(RuntimeError) as raised:
            server.run_job({"prompt": "FAIL please", "sample_params": {"sample_steps": 2}})

        self.assertIn("boom: out of memory", str(raised.exception))

    def test_alive_turns_false_when_the_process_is_killed_externally(self):
        server = self._server()
        server.start()

        server._process.kill()
        server._process.wait(timeout=5)

        self.assertFalse(server.alive)


if __name__ == "__main__":
    unittest.main()

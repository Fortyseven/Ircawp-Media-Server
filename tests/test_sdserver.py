"""Tests for the stable-diffusion.cpp server process/client wrapper."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import fake_sd_server
from app.backends.MediaBackend import GenerationCancelled
from app.backends.video.sdserver import SdServer


class FakeServerCase(unittest.TestCase):
    """Fixture: a fake sd-server wrapper plus helpers to start servers against it."""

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


class SdServerTests(FakeServerCase):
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



def _pid_dead(pid: int) -> bool:
    """True once the process is gone (a zombie counts: it has already exited)."""
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


@unittest.skipUnless(sys.platform == "linux", "parent-death signal is Linux-only")
class ParentDeathTests(FakeServerCase):
    """The sd-server holds ~17 GiB of VRAM, so it must not outlive the app, however
    the app dies (SIGKILL, SIGHUP when the terminal closes, a native crash...)."""

    CHILD = (
        "import os, signal, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from app.backends.video.sdserver import SdServer\n"
        "server = SdServer(sys.argv[2], ['--llm', 'x.gguf'], startup_timeout=15)\n"
        "server.start()\n"
        "print(server._process.pid, flush=True)\n"
        "os.kill(os.getpid(), getattr(signal, sys.argv[3]))\n"
        "import time; time.sleep(30)\n"
    )

    def _die_by(self, signal_name: str) -> int:
        repo = str(Path(__file__).resolve().parents[1])
        child = subprocess.Popen(
            [sys.executable, "-c", self.CHILD, repo, str(self.wrapper), signal_name],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(child.kill)
        pid = int(child.stdout.readline())

        def reap():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

        self.addCleanup(reap)  # never leave the fake server behind, pass or fail
        child.wait(timeout=20)
        return pid

    def _gone_within(self, pid: int, seconds: float = 5.0) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if _pid_dead(pid):
                return True
            time.sleep(0.05)
        return False

    def test_server_dies_when_the_app_is_killed(self):
        pid = self._die_by("SIGKILL")
        self.assertTrue(self._gone_within(pid), "sd-server outlived a SIGKILLed app")

    def test_server_dies_when_the_terminal_hangs_up(self):
        pid = self._die_by("SIGHUP")
        self.assertTrue(self._gone_within(pid), "sd-server outlived a SIGHUPed app")

    def test_server_survives_the_thread_that_started_it(self):
        # Request handlers run in short-lived pool threads; the parent-death signal
        # must follow the process, not the thread that happened to call start().
        server = self._server()
        starter = threading.Thread(target=server.start)
        starter.start()
        starter.join()
        time.sleep(0.5)

        self.assertTrue(server.alive)


if __name__ == "__main__":
    unittest.main()

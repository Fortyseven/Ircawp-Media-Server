"""Process and job client for stable-diffusion.cpp's `sd-server`.

The server is spawned on a loopback port as a child process and talked to over
its native async job API (`/sdcpp/v1/vid_gen`, `/sdcpp/v1/jobs/{id}`). Killing
the child (`close()`) releases every byte of VRAM and RAM it holds, which is
what a backend's `dispose()` needs.

The child also holds ~17 GiB of VRAM, so it must not outlive the app however the
app dies. `atexit` and the app's shutdown hook cover a graceful exit; for deaths
that skip them (SIGKILL, SIGHUP when the terminal closes, SIGQUIT, an OOM kill, a
crash in native code) the kernel is asked to kill the child with its parent.
"""

import atexit
import ctypes
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import httpx

from ..MediaBackend import GenerationCancelled

LOOPBACK = "127.0.0.1"
LOG_TAIL_CHARS = 2000


# PR_SET_PDEATHSIG fires when the parent *thread* that forked the child exits, not
# the process. Request handlers run in short-lived pool threads, so every spawn is
# made from this one long-lived thread, which only ends when the process does.
_SPAWNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sd-spawner")
_PR_SET_PDEATHSIG = 1


def _die_with_parent():
    """A `preexec_fn` that makes the child SIGKILL itself when the app dies.

    None where unsupported (not Linux); the atexit/shutdown paths still apply.
    """
    if sys.platform != "linux":
        return None
    try:
        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None
    parent = os.getpid()
    kill = int(signal.SIGKILL)

    def preexec() -> None:
        prctl(_PR_SET_PDEATHSIG, kill)
        # The parent may have died before the request took effect.
        if os.getppid() != parent:
            os._exit(1)

    return preexec


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((LOOPBACK, 0))
        return sock.getsockname()[1]


class SdServer:
    def __init__(
        self,
        binary: str,
        args: list[str],
        *,
        startup_timeout: float = 120.0,
        poll_interval: float = 0.5,
        request_timeout: float = 30.0,
    ):
        self.binary = binary
        self.args = list(args)
        self.startup_timeout = startup_timeout
        self.poll_interval = poll_interval
        self.request_timeout = request_timeout
        self._process: subprocess.Popen | None = None
        self._client: httpx.Client | None = None
        self._log_path: str | None = None

    # -- lifecycle ---------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        """Spawn the server and wait until it answers; no-op if already running."""
        if self.alive:
            return
        self.close()

        port = _free_port()
        log = tempfile.NamedTemporaryFile(
            prefix="sd-server-", suffix=".log", delete=False
        )
        self._log_path = log.name
        command = [
            self.binary, "--listen-ip", LOOPBACK, "--listen-port", str(port), *self.args
        ]
        preexec = _die_with_parent()
        self._process = _SPAWNER.submit(
            lambda: subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=preexec,
            )
        ).result()
        log.close()
        # Backstop for exits that skip the app's shutdown hook; close() undoes it.
        atexit.register(self.close)
        self._client = httpx.Client(
            base_url=f"http://{LOOPBACK}:{port}", timeout=self.request_timeout
        )
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while True:
            code = self._process.poll()
            if code is not None:
                raise RuntimeError(
                    f"sd-server exited with code {code} during startup{self._log_hint()}"
                )
            try:
                response = self._client.get("/sdcpp/v1/models/status")
                if response.status_code == 200:
                    status = response.json()
                    if status.get("error"):
                        raise RuntimeError(
                            f"sd-server failed to load its models: {status['error']}"
                        )
                    if status.get("state") in (None, "ready"):
                        return
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"sd-server did not become ready within {self.startup_timeout:.0f}s"
                    f"{self._log_hint()}"
                )
            time.sleep(0.1)

    def close(self) -> None:
        """Stop the server and free everything it holds. Safe to call repeatedly."""
        atexit.unregister(self.close)
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        client, self._client = self._client, None
        if client is not None:
            client.close()
        log_path, self._log_path = self._log_path, None
        if log_path is not None:
            try:
                os.unlink(log_path)
            except OSError:
                pass

    def _log_hint(self) -> str:
        if not self._log_path:
            return ""
        try:
            with open(self._log_path, errors="replace") as handle:
                tail = handle.read()[-LOG_TAIL_CHARS:].strip()
        except OSError:
            return ""
        return f"\n--- sd-server log (tail) ---\n{tail}" if tail else ""

    # -- jobs --------------------------------------------------------------

    def _call(self, method: str, path: str, **kwargs) -> dict:
        if self._client is None:
            raise RuntimeError("sd-server is not running")
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise RuntimeError(
                f"sd-server request {method} {path} failed: {error}{self._log_hint()}"
            ) from error
        if response.status_code >= 400:
            raise RuntimeError(
                f"sd-server {method} {path} returned {response.status_code}: "
                f"{response.text[:500]}"
            )
        return response.json() if response.content else {}

    def run_job(
        self,
        body: dict,
        *,
        on_progress: Callable[[dict], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> dict:
        """Submit a `vid_gen` job and block until it finishes; returns its result.

        Raises GenerationCancelled if the job ends cancelled, RuntimeError if it
        fails or the server dies.
        """
        job_id = self._call("POST", "/sdcpp/v1/vid_gen", json=body)["id"]
        cancel_sent = False
        while True:
            if is_cancelled is not None and not cancel_sent and is_cancelled():
                self._call("POST", f"/sdcpp/v1/jobs/{job_id}/cancel", json={})
                cancel_sent = True

            job = self._call("GET", f"/sdcpp/v1/jobs/{job_id}")
            progress = job.get("progress")
            if progress and on_progress is not None:
                on_progress(progress)

            status = job.get("status")
            if status == "completed":
                return job["result"]
            if status == "cancelled":
                raise GenerationCancelled()
            if status == "failed":
                error = job.get("error") or {}
                raise RuntimeError(
                    f"sd-server job failed: {error.get('message') or error or 'unknown error'}"
                )
            if not self.alive:
                raise RuntimeError(
                    f"sd-server exited while generating{self._log_hint()}"
                )
            time.sleep(self.poll_interval)

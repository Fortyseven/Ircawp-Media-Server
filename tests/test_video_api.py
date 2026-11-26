"""HTTP tests for POST /videos/generations and the video file route."""

import base64
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.backends.MediaBackend import GenerationCancelled

VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42-fake-video-bytes"


class StubVideoBackend:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def execute(self, *, prompt, config, media):
        self.calls.append(
            {"prompt": prompt, "config": dict(config), "media": list(media)}
        )
        Path(config["output_file"]).parent.mkdir(parents=True, exist_ok=True)
        Path(config["output_file"]).write_bytes(VIDEO_BYTES)
        if self.error is not None:
            # A real failure can leave a partial file behind; the route must clean it up.
            raise self.error
        return config["output_file"], prompt


CONFIG = {
    "backends": {
        "minimaxh3video": {"frames": 56},
        "qwenimage21": {},
    }
}


def _data_url(size=(64, 48)):
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class VideoApiTests(unittest.TestCase):
    def _client(self, backend=None, config=CONFIG):
        backend = backend or StubVideoBackend()
        self.backend = backend
        patches = [
            patch.object(main, "CONFIG", config),
            patch.object(main, "get_backend", return_value=backend),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        client = TestClient(main.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def _post(self, client, **body):
        payload = {"prompt": "a cat surfing", "model": "minimaxh3video", **body}
        return client.post("/videos/generations", json=payload)

    # -- happy path ----------------------------------------------------------

    def test_generation_returns_a_url_that_serves_the_mp4(self):
        client = self._client()

        response = self._post(client, seed=5)

        self.assertEqual(response.status_code, 200)
        (video,) = response.json()["data"]
        self.assertTrue(video["url"].startswith("/videos/files/"))
        self.assertEqual(video["mime_type"], "video/mp4")
        self.assertEqual(video["revised_prompt"], "a cat surfing")
        fetched = client.get(video["url"])
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.headers["content-type"], "video/mp4")
        self.assertEqual(fetched.content, VIDEO_BYTES)

    def test_request_fields_reach_the_backend_config(self):
        client = self._client()

        self._post(client, size="850x470", frames=25, seed=11, steps=6)

        config = self.backend.calls[0]["config"]
        # The shared size helper rounds to 16; the backend snaps up to 32 itself.
        self.assertEqual((config["width"], config["height"]), (848, 464))
        self.assertEqual(config["frames"], 25)
        self.assertEqual(config["seed"], 11)
        self.assertEqual(config["steps"], 6)
        self.assertTrue(config["output_file"].endswith(".mp4"))

    # -- match source --------------------------------------------------------

    def test_a_keyframe_without_a_size_matches_the_keyframes_shape_at_640(self):
        client = self._client()

        self._post(client, images=[{"image_url": _data_url((64, 48))}])

        config = self.backend.calls[0]["config"]
        self.assertEqual((config["width"], config["height"]), (640, 480))

    def test_output_size_sets_the_longest_edge_of_a_match_source_canvas(self):
        client = self._client()

        self._post(
            client, output_size=512, images=[{"image_url": _data_url((48, 64))}]
        )

        config = self.backend.calls[0]["config"]
        self.assertEqual((config["width"], config["height"]), (384, 512))

    def test_the_first_keyframe_decides_the_shape(self):
        client = self._client()

        self._post(
            client,
            images=[
                {"image_url": _data_url((160, 90))},
                {"image_url": _data_url((50, 100))},
            ],
        )

        config = self.backend.calls[0]["config"]
        self.assertEqual((config["width"], config["height"]), (640, 352))

    def test_an_explicit_size_beats_match_source(self):
        client = self._client()

        self._post(
            client,
            size="640x384",
            output_size=512,
            images=[{"image_url": _data_url((48, 64))}],
        )

        config = self.backend.calls[0]["config"]
        self.assertEqual((config["width"], config["height"]), (640, 384))

    def test_without_keyframes_the_backends_own_default_size_applies(self):
        client = self._client()

        self._post(client, output_size=512)

        config = self.backend.calls[0]["config"]
        self.assertNotIn("width", config)
        self.assertNotIn("height", config)

    def test_the_backends_configured_edge_is_the_match_source_default(self):
        config = {"backends": {"minimaxh3video": {"max_output_size": 480}}}
        client = self._client(config=config)

        self._post(client, images=[{"image_url": _data_url((64, 48))}])

        sent = self.backend.calls[0]["config"]
        self.assertEqual((sent["width"], sent["height"]), (480, 352))

    def test_an_unreadable_keyframe_falls_back_to_the_backends_defaults(self):
        client = self._client()
        junk = "data:image/png;base64," + base64.b64encode(b"not an image").decode()

        self._post(client, images=[{"image_url": junk}])

        config = self.backend.calls[0]["config"]
        self.assertNotIn("width", config)

    def test_output_size_limits_are_enforced(self):
        client = self._client()

        for bad in (100, 5000):
            with self.subTest(output_size=bad):
                self.assertEqual(self._post(client, output_size=bad).status_code, 422)

    def test_seconds_replace_the_backends_default_frames(self):
        client = self._client()

        self._post(client, seconds=5)

        config = self.backend.calls[0]["config"]
        self.assertEqual(config["seconds"], 5)
        # The configured default (frames: 56) must not outrank the request.
        self.assertNotIn("frames", config)

    def test_backend_default_frames_apply_when_the_request_gives_neither(self):
        client = self._client()

        self._post(client)

        config = self.backend.calls[0]["config"]
        self.assertEqual(config["frames"], 56)
        self.assertNotIn("seconds", config)

    def test_one_or_two_keyframes_become_media_files(self):
        client = self._client()

        self._post(client, images=[{"image_url": _data_url()}, {"image_url": _data_url()}])

        media = self.backend.calls[0]["media"]
        self.assertEqual(len(media), 2)

    def test_the_response_reports_the_models_fixed_frame_rate(self):
        client = self._client()

        (video,) = self._post(client, seed=5).json()["data"]

        self.assertEqual(video["fps"], 24)

    # -- validation ------------------------------------------------------------

    def test_frames_and_seconds_together_are_rejected(self):
        client = self._client()

        self.assertEqual(self._post(client, frames=25, seconds=2).status_code, 422)

    def test_more_than_two_keyframes_are_rejected(self):
        client = self._client()

        response = self._post(client, images=[{"image_url": _data_url()}] * 3)

        self.assertEqual(response.status_code, 422)

    def test_frame_and_second_limits_are_enforced(self):
        client = self._client()

        self.assertEqual(self._post(client, frames=4).status_code, 422)
        self.assertEqual(self._post(client, frames=363).status_code, 422)
        self.assertEqual(self._post(client, seconds=16).status_code, 422)

    def test_model_may_be_omitted_when_exactly_one_video_backend_is_configured(self):
        client = self._client()

        response = client.post("/videos/generations", json={"prompt": "a cat"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.backend.calls), 1)

    def test_model_is_required_when_no_video_backend_is_configured(self):
        client = self._client(config={"backends": {"qwenimage21": {}}})

        response = client.post("/videos/generations", json={"prompt": "a cat"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("no video backend", response.json()["detail"])

    def test_an_image_backend_is_refused_on_the_video_route(self):
        client = self._client()

        response = self._post(client, model="qwenimage21")

        self.assertEqual(response.status_code, 400)
        self.assertIn("not a video backend", response.json()["detail"])
        self.assertEqual(self.backend.calls, [])

    def test_a_video_backend_is_refused_on_the_image_routes(self):
        client = self._client()

        generations = client.post(
            "/images/generations", json={"prompt": "x", "model": "minimaxh3video"}
        )
        edits = client.post(
            "/images/edits",
            json={
                "prompt": "x",
                "model": "minimaxh3video",
                "images": [{"image_url": _data_url()}],
            },
        )

        for response in (generations, edits):
            self.assertEqual(response.status_code, 400)
            self.assertIn("/videos/generations", response.json()["detail"])
        self.assertEqual(self.backend.calls, [])

    # -- errors ----------------------------------------------------------------

    def test_cancellation_maps_to_409_and_removes_the_partial_output(self):
        client = self._client(StubVideoBackend(error=GenerationCancelled()))

        response = self._post(client)

        self.assertEqual(response.status_code, 409)
        output = Path(self.backend.calls[0]["config"]["output_file"])
        self.assertFalse(output.exists())

    def test_backend_failure_maps_to_500_with_the_message(self):
        client = self._client(StubVideoBackend(error=RuntimeError("boom: out of memory")))

        response = self._post(client)

        self.assertEqual(response.status_code, 500)
        self.assertIn("boom: out of memory", response.json()["detail"])

    # -- files and retention -----------------------------------------------------

    def test_unknown_and_malformed_file_names_are_404(self):
        client = self._client()

        for name in ("vid_1.mp4", "../config.yml", "passwd", "vid_x.mp4", "vid_1.mp4.bak"):
            with self.subTest(name=name):
                self.assertEqual(client.get(f"/videos/files/{name}").status_code, 404)

    def test_only_the_newest_videos_are_kept(self):
        client = self._client()

        with patch.object(main, "MAX_STORED_VIDEOS", 2):
            urls = [self._post(client).json()["data"][0]["url"] for _ in range(3)]

        self.assertEqual(client.get(urls[0]).status_code, 404)
        self.assertEqual(client.get(urls[1]).status_code, 200)
        self.assertEqual(client.get(urls[2]).status_code, 200)

    # -- progress / cancel aliases ---------------------------------------------

    def test_video_progress_and_cancel_routes_exist_and_404_for_unknown_ids(self):
        client = self._client()

        progress = client.get("/videos/progress/nope")
        cancel = client.post("/videos/cancellations/nope")

        self.assertEqual(progress.status_code, 404)
        self.assertEqual(progress.json()["detail"], "Request not found")
        self.assertEqual(cancel.status_code, 404)
        self.assertEqual(cancel.json()["detail"], "Request not found")

    # -- discovery ---------------------------------------------------------------

    def test_backends_lists_only_image_backends_by_default(self):
        client = self._client()

        body = client.get("/backends").json()

        self.assertEqual(body["backends"], ["qwenimage21"])
        self.assertNotIn("minimaxh3video", body["capabilities"])

    def test_backends_media_video_lists_video_backends_with_their_capabilities(self):
        client = self._client()

        body = client.get("/backends", params={"media": "video"}).json()

        self.assertEqual(body["backends"], ["minimaxh3video"])
        caps = body["capabilities"]["minimaxh3video"]
        self.assertEqual(caps["media"], "video")
        self.assertTrue(caps["seed"])
        self.assertTrue(caps["steps"])
        self.assertFalse(caps["cfg"])
        self.assertFalse(caps["negative_prompt"])

    def test_backends_media_all_lists_both_kinds(self):
        client = self._client()

        body = client.get("/backends", params={"media": "all"}).json()

        self.assertEqual(body["backends"], ["minimaxh3video", "qwenimage21"])
        self.assertEqual(body["capabilities"]["qwenimage21"]["media"], "image")


class ShutdownTests(unittest.TestCase):
    def test_shutdown_disposes_every_loaded_backend(self):
        """A backend that owns a child process (sd-server) must not outlive the API."""
        disposed = []

        class Loaded:
            def dispose(self):
                disposed.append(True)

        with patch.dict(main._backend_cache, {"minimaxh3video": Loaded()}, clear=True):
            with TestClient(main.app):
                self.assertEqual(disposed, [])

        self.assertEqual(disposed, [True])


if __name__ == "__main__":
    unittest.main()

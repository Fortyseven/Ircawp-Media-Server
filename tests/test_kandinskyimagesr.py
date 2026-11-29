"""Kandinsky ImageSR upscaler: timestep/tiling logic, backend contract, HTTP route.

The 7.9 GB model is never loaded here; GPU behaviour is checked by hand (see
docs/KANDINSKY-IMAGESR.md).
"""

import base64
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.backends.MediaBackend import GenerationCancelled
from app.backends.upscale import validate_output_size
from app.backends.upscale.kandinsky_sr import pipeline as sr_pipeline
from app.backends.upscale.kandinsky_sr.pipeline import (
    CREATIVITY_TIMESTEPS,
    KandinskyImageSRPipeline,
    resolve_timestep,
)

REPO = Path(__file__).resolve().parent.parent
BAKED = json.loads(
    (REPO / "models/kandinsky-imagesr-2.0/transformer/config.json").read_text()
)["baked_timesteps"] if (REPO / "models/kandinsky-imagesr-2.0/transformer/config.json").is_file() else None


def _png(path, size):
    Image.new("RGB", size, (10, 120, 200)).save(path)
    return str(path)


def _data_url(size=(64, 48)):
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class TimestepTests(unittest.TestCase):
    def test_default_creativity_matches_published_defaults(self):
        self.assertEqual(resolve_timestep(1, 4), 0.05)
        self.assertEqual(resolve_timestep(2, 4), 0.15)
        self.assertEqual(resolve_timestep(4, 4), 0.244)

    def test_range_ends_match_published_ranges(self):
        self.assertEqual((resolve_timestep(1, 0), resolve_timestep(1, 8)), (0.005, 0.118))
        self.assertEqual((resolve_timestep(2, 0), resolve_timestep(2, 8)), (0.07, 0.30))
        self.assertEqual((resolve_timestep(4, 0), resolve_timestep(4, 8)), (0.17, 0.38))

    def test_invalid_inputs_are_rejected(self):
        for factor, creativity in [(3, 4), (2, 9), (2, -1), (2, 1.5), (2, True)]:
            with self.subTest(factor=factor, creativity=creativity):
                with self.assertRaises(ValueError):
                    resolve_timestep(factor, creativity)

    @unittest.skipIf(BAKED is None, "local bundle not downloaded")
    def test_every_preset_exists_in_the_baked_model(self):
        for factor, values in CREATIVITY_TIMESTEPS.items():
            for creativity in range(9):
                resolve_timestep(factor, creativity, BAKED)
                self.assertIn(values[creativity], BAKED)


class FakeTransformer:
    class config:
        baked_timesteps = [0.05, 0.15, 0.244]
        baked_latent_size = 128
        patch_size = (1, 2, 2)


class TilingPlanTests(unittest.TestCase):
    def _pipe(self):
        pipe = KandinskyImageSRPipeline.__new__(KandinskyImageSRPipeline)
        pipe.tile_size, pipe.overlap = 1024, 0.25
        return pipe

    def test_small_image_is_one_tile(self):
        # x4 tiles are 256 px of source; x1 tiles are 1024 px.
        self.assertEqual(self._pipe().plan(256, 256, 4), (1, 1))
        self.assertEqual(self._pipe().plan(100, 80, 4), (1, 1))
        self.assertEqual(self._pipe().plan(1024, 1024, 1), (1, 1))

    def test_x4_512px_source_needs_a_3x3_grid(self):
        self.assertEqual(self._pipe().plan(512, 512, 4), (3, 3))

    def test_x1_large_image_tiles_with_overlap(self):
        # 2048 wide, 1024 tile, stride 768: 0, 768, 1024 -> 3 columns
        self.assertEqual(self._pipe().plan(2048, 1024, 1), (1, 3))

    def test_x4_uses_256px_source_tiles(self):
        # lq tile 256, stride 192 over 1024 -> 0,192,384,576,768
        self.assertEqual(self._pipe().plan(1024, 256, 4), (1, 5))


class OutputSizeTests(unittest.TestCase):
    def test_limit_is_on_longest_output_edge(self):
        validate_output_size(2048, 1024, 4, 8192)  # exactly at the limit
        with self.assertRaisesRegex(ValueError, "8192"):
            validate_output_size(2049, 10, 4, 8192)


class DefaultsTests(unittest.TestCase):
    def test_server_and_vendored_default_creativity_agree(self):
        from app.backends.upscale import DEFAULT_CREATIVITY
        from app.backends.upscale.kandinsky_sr import DEFAULT_CREATIVITY as VENDORED

        self.assertEqual(DEFAULT_CREATIVITY, VENDORED)


class StubPipe:
    def __init__(self, tiles=3):
        self.tiles = tiles
        self.calls = []

    def __call__(self, image, *, upscale_factor, creativity, on_tile):
        self.calls.append((image, upscale_factor, creativity))
        for done in range(self.tiles):
            on_tile(done, self.tiles)
        with Image.open(image) as source:
            size = (source.width * upscale_factor, source.height * upscale_factor)
        return Image.new("RGB", size, (1, 2, 3))


def _make_bundle(root: Path) -> Path:
    for name in (
        "model_index.json",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"{}")
    return root


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.bundle = _make_bundle(self.tmp / "bundle")
        self.stub = StubPipe()

    def _backend(self, **cfg):
        from app.backends.upscale.kandinskyimagesr import kandinskyimagesr

        with patch.object(
            KandinskyImageSRPipeline, "from_local", return_value=self.stub
        ) as loader:
            backend = kandinskyimagesr({"model": str(self.bundle), **cfg})
        self.loader = loader
        return backend

    def test_loads_the_configured_local_bundle_on_cuda(self):
        self._backend()
        self.loader.assert_called_once_with(self.bundle.resolve(), device="cuda")

    def test_rejects_urls_and_missing_bundles_before_loading(self):
        from app.backends.upscale.kandinskyimagesr import kandinskyimagesr

        with patch.object(KandinskyImageSRPipeline, "from_local") as loader:
            with self.assertRaisesRegex(ValueError, "URL"):
                kandinskyimagesr({"model": "https://example.com/model"})
            with self.assertRaises(FileNotFoundError):
                kandinskyimagesr({"model": str(self.tmp / "nope")})
            loader.assert_not_called()

    def test_rejects_bad_config_values(self):
        for cfg in ({"upscale_factor": 3}, {"creativity": 9}, {"max_output_edge": 0}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                self._backend(**cfg)

    def test_execute_saves_png_with_metadata_and_defaults(self):
        backend = self._backend(upscale_factor=2, creativity=5)
        source = _png(self.tmp / "in.png", (40, 30))
        out = str(self.tmp / "out.png")

        result = backend.execute("", {"output_file": out}, media=[source])

        self.assertEqual(result, out)
        self.assertEqual(self.stub.calls, [(source, 2, 5)])
        with Image.open(out) as image:
            self.assertEqual(image.size, (80, 60))
            self.assertEqual(image.text["backend"], "kandinskyimagesr")
            self.assertEqual(image.text["upscale_factor"], "2")
            self.assertEqual(image.text["creativity"], "5")
            self.assertEqual(image.text["timestep"], "0.18")
            self.assertEqual(image.text["source_size"], "40x30")
            self.assertEqual(image.text["width"], "80")

    def test_request_values_override_backend_defaults(self):
        backend = self._backend()
        source = _png(self.tmp / "in.png", (10, 10))
        backend.execute(
            "",
            {"output_file": str(self.tmp / "o.png"), "upscale_factor": 4, "creativity": 0},
            media=[source],
        )
        self.assertEqual(self.stub.calls[0][1:], (4, 0))

    def test_requires_exactly_one_input_image(self):
        backend = self._backend()
        for media in ([], ["a.png", "b.png"]):
            with self.subTest(media=media), self.assertRaisesRegex(ValueError, "exactly one"):
                backend.execute("", {}, media=media)

    def test_oversized_output_is_rejected_without_running_the_model(self):
        backend = self._backend(max_output_edge=100)
        source = _png(self.tmp / "in.png", (60, 10))
        with self.assertRaisesRegex(ValueError, "limit"):
            backend.execute("", {"output_file": str(self.tmp / "o.png")}, media=[source])
        self.assertEqual(self.stub.calls, [])

    def test_progress_is_reported_per_tile(self):
        backend = self._backend()
        state = {}
        backend.execute(
            "",
            {"output_file": str(self.tmp / "o.png"), "progress_state": state},
            media=[_png(self.tmp / "in.png", (8, 8))],
        )
        self.assertEqual(state, {"step": 2, "total_steps": 3})

    def test_cancellation_aborts_and_writes_nothing(self):
        backend = self._backend()
        event = Event()
        event.set()
        out = self.tmp / "o.png"
        with self.assertRaises(GenerationCancelled):
            backend.execute(
                "",
                {"output_file": str(out), "cancellation_event": event},
                media=[_png(self.tmp / "in.png", (8, 8))],
            )
        self.assertFalse(out.exists())
        self.assertEqual(self.stub.calls, [])


class RecordingUpscaler:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def execute(self, *, prompt, config, media):
        self.calls.append({"prompt": prompt, "config": dict(config), "media": list(media)})
        with Image.open(media[0]) as source:
            factor = config.get("upscale_factor", 2)
            size = (source.width * factor, source.height * factor)
        if self.error:
            raise self.error
        Path(config["output_file"]).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size).save(config["output_file"])
        return config["output_file"]


CONFIG = {
    "backends": {
        "kandinskyimagesr": {"max_output_edge": 400, "upscale_factor": 2},
        "qwenimage21": {},
    }
}


class UpscaleApiTests(unittest.TestCase):
    def _client(self, backend=None, config=CONFIG):
        self.backend = backend or RecordingUpscaler()
        for p in (
            patch.object(main, "CONFIG", config),
            patch.object(main, "get_backend", return_value=self.backend),
        ):
            p.start()
            self.addCleanup(p.stop)
        client = TestClient(main.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def _post(self, client, **body):
        payload = {"image": {"image_url": _data_url()}, "model": "kandinskyimagesr", **body}
        return client.post("/images/upscales", json=payload)

    def test_upscale_returns_a_png_of_the_scaled_size(self):
        client = self._client()
        response = self._post(client, upscale_factor=4, creativity=6)

        self.assertEqual(response.status_code, 200)
        (item,) = response.json()["data"]
        with Image.open(BytesIO(base64.b64decode(item["b64_json"]))) as image:
            self.assertEqual(image.size, (256, 192))
        (call,) = self.backend.calls
        self.assertEqual(call["prompt"], "")
        self.assertEqual(call["config"]["upscale_factor"], 4)
        self.assertEqual(call["config"]["creativity"], 6)
        self.assertEqual(len(call["media"]), 1)
        self.assertFalse(Path(call["config"]["output_file"]).exists(), "temp output not cleaned up")

    def test_omitted_knobs_fall_back_to_backend_config(self):
        client = self._client()
        self.assertEqual(self._post(client).status_code, 200)
        config = self.backend.calls[0]["config"]
        self.assertNotIn("creativity", config)
        self.assertEqual(config["upscale_factor"], 2)

    def test_model_defaults_to_the_only_configured_upscaler(self):
        client = self._client()
        response = client.post("/images/upscales", json={"image": {"image_url": _data_url()}})
        self.assertEqual(response.status_code, 200)

    def test_output_over_the_limit_is_400_before_the_model_loads(self):
        client = self._client()
        with patch.object(main, "get_backend") as loader:
            response = self._post(client, image={"image_url": _data_url((101, 10))}, upscale_factor=4)
        self.assertEqual(response.status_code, 400)
        self.assertIn("400", response.json()["detail"])
        loader.assert_not_called()

    def test_invalid_factor_creativity_and_image_are_rejected(self):
        client = self._client()
        self.assertEqual(self._post(client, upscale_factor=3).status_code, 422)
        self.assertEqual(self._post(client, creativity=9).status_code, 422)
        bad = self._post(client, image={"image_url": "data:image/png;base64,AAAA"})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self._post(client, image={}).status_code, 400)

    def test_image_backend_is_not_an_upscaler(self):
        client = self._client()
        response = self._post(client, model="qwenimage21")
        self.assertEqual(response.status_code, 400)
        self.assertIn("/images/generations", response.json()["detail"])

    def test_image_routes_reject_the_upscaler(self):
        client = self._client()
        response = client.post(
            "/images/generations", json={"prompt": "x", "model": "kandinskyimagesr"}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("/images/upscales", response.json()["detail"])

    def test_cancellation_is_409_and_failure_is_500(self):
        client = self._client(RecordingUpscaler(error=GenerationCancelled()))
        self.assertEqual(self._post(client).status_code, 409)
        client = self._client(RecordingUpscaler(error=RuntimeError("boom")))
        response = self._post(client)
        self.assertEqual(response.status_code, 500)
        self.assertIn("boom", response.json()["detail"])

    def test_backends_lists_upscalers_only_when_asked(self):
        client = self._client()
        self.assertNotIn("kandinskyimagesr", client.get("/backends").json()["backends"])
        listing = client.get("/backends", params={"media": "upscale"}).json()
        self.assertEqual(listing["backends"], ["kandinskyimagesr"])
        caps = listing["capabilities"]["kandinskyimagesr"]
        self.assertEqual(caps["media"], "upscale")
        self.assertEqual(
            caps["upscale"],
            {
                "factors": [1, 2, 4],
                "creativity": [0, 8],
                "default_factor": 2,
                "default_creativity": 4,  # not in the test config: falls back
                "max_output_edge": 400,
            },
        )
        self.assertFalse(caps["seed"])
        self.assertFalse(caps["steps"])


if __name__ == "__main__":
    unittest.main()

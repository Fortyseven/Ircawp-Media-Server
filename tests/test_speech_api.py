"""HTTP tests for POST /audio/speech (OpenAI createSpeech) and GET /audio/voices."""

import io
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as main
from app.backends.MediaBackend import GenerationCancelled

RATE = 24000


def _write_wav(path: str, seconds: float = 0.5) -> None:
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(b"\x10\x00" * int(RATE * seconds))


class StubSpeechBackend:
    default_voice = "alba"

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.added = []

    def voices(self):
        return ["alba", "marius"]

    def custom_voices(self):
        return [{"id": v["id"], "name": v["name"]} for v in self.added]

    def has_voice(self, voice):
        return voice in self.voices() or voice in [v["id"] for v in self.added]

    def add_voice(self, audio, name=None):
        if audio == b"bad":
            raise ValueError("could not read the audio sample")
        voice = {"id": f"voice_{len(self.added)}", "name": name or "custom voice", "bytes": audio}
        self.added.append(voice)
        return {"id": voice["id"], "name": voice["name"]}

    def execute(self, *, prompt, config, media):
        self.calls.append({"prompt": prompt, "config": dict(config), "media": media})
        if self.error is not None:
            raise self.error
        _write_wav(config["output_file"])
        return config["output_file"]


CONFIG = {"backends": {"pockettts": {"voice": "alba"}, "qwenimage21": {}}}


class SpeechApiTests(unittest.TestCase):
    def _client(self, backend=None, config=CONFIG):
        self.backend = backend or StubSpeechBackend()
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
        return client.post("/audio/speech", json={"input": "Hello there.", **body})

    # -- happy path ----------------------------------------------------------

    def test_returns_the_audio_itself_not_a_json_envelope(self):
        response = self._post(self._client(), response_format="wav")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        with wave.open(io.BytesIO(response.content)) as wav:
            self.assertEqual((wav.getnchannels(), wav.getframerate()), (1, RATE))

    def test_the_v1_prefixed_path_serves_openai_sdk_clients(self):
        client = self._client()

        response = client.post(
            "/v1/audio/speech", json={"input": "hi", "response_format": "wav"}
        )

        self.assertEqual(response.status_code, 200)

    def test_the_only_audio_backend_is_the_default_model(self):
        client = self._client()

        self._post(client)

        self.assertEqual(self.backend.calls[0]["prompt"], "Hello there.")

    def test_mp3_is_the_default_format(self):
        response = self._post(self._client())

        self.assertEqual(response.headers["content-type"], "audio/mpeg")
        # ID3 tag or an MPEG frame sync.
        self.assertTrue(response.content[:3] == b"ID3" or response.content[0] == 0xFF)

    def test_each_format_has_its_media_type(self):
        client = self._client()
        expected = {
            "mp3": "audio/mpeg",
            "opus": "audio/opus",
            "aac": "audio/aac",
            "flac": "audio/flac",
            "wav": "audio/wav",
            "pcm": "audio/pcm",
        }
        for fmt, media_type in expected.items():
            with self.subTest(fmt=fmt):
                response = self._post(client, response_format=fmt)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"], media_type)
                self.assertGreater(len(response.content), 0)

    def test_pcm_is_raw_16_bit_samples(self):
        response = self._post(self._client(), response_format="pcm")

        self.assertEqual(len(response.content), int(RATE * 0.5) * 2)

    def test_speed_changes_the_duration_not_just_the_label(self):
        client = self._client()

        normal = self._post(client, response_format="pcm").content
        double = self._post(client, response_format="pcm", speed=2.0).content

        self.assertAlmostEqual(len(double) / len(normal), 0.5, delta=0.05)

    # -- request mapping -----------------------------------------------------

    def test_voice_seed_and_text_reach_the_backend(self):
        client = self._client()

        self._post(client, input="  Say this.  ", voice="marius", seed=9)

        call = self.backend.calls[0]
        self.assertEqual(call["prompt"], "Say this.")
        self.assertEqual(call["config"]["voice"], "marius")
        self.assertEqual(call["config"]["seed"], 9)

    def test_voice_may_be_an_object_with_an_id(self):
        client = self._client()

        self._post(client, voice={"id": "marius"})

        self.assertEqual(self.backend.calls[0]["config"]["voice"], "marius")

    def test_configured_voice_applies_when_the_request_names_none(self):
        client = self._client()

        self._post(client)

        self.assertEqual(self.backend.calls[0]["config"]["voice"], "alba")

    def test_openai_only_fields_are_ignored(self):
        response = self._post(
            self._client(), instructions="speak warmly", stream_format="audio", user="u"
        )

        self.assertEqual(response.status_code, 200)

    # -- validation ----------------------------------------------------------

    def test_unknown_voice_is_a_400_listing_the_choices(self):
        response = self._post(self._client(), voice="nobody")

        self.assertEqual(response.status_code, 400)
        self.assertIn("alba", response.json()["detail"])

    def test_a_voice_cannot_be_a_path_or_url(self):
        client = self._client()

        for voice in ("/etc/passwd", "hf://kyutai/tts-voices/x.wav"):
            with self.subTest(voice=voice):
                self.assertEqual(self._post(client, voice=voice).status_code, 400)
        self.assertEqual(self.backend.calls, [])

    def test_blank_input_is_rejected(self):
        self.assertEqual(self._post(self._client(), input="   ").status_code, 400)

    def test_input_over_4096_characters_is_rejected(self):
        response = self._post(self._client(), input="a" * 4097)

        self.assertEqual(response.status_code, 422)

    def test_speed_outside_the_spec_range_is_rejected(self):
        client = self._client()

        self.assertEqual(self._post(client, speed=0.2).status_code, 422)
        self.assertEqual(self._post(client, speed=4.1).status_code, 422)

    def test_unknown_format_is_rejected(self):
        self.assertEqual(self._post(self._client(), response_format="ogg").status_code, 422)

    def test_sse_streaming_is_refused_rather_than_ignored(self):
        response = self._post(self._client(), stream_format="sse")

        self.assertEqual(response.status_code, 400)

    def test_a_non_audio_model_is_rejected(self):
        response = self._post(self._client(), model="qwenimage21")

        self.assertEqual(response.status_code, 400)
        self.assertIn("not an audio backend", response.json()["detail"])

    def test_model_is_required_when_no_audio_backend_is_configured(self):
        client = self._client(config={"backends": {"qwenimage21": {}}})

        response = self._post(client)

        self.assertEqual(response.status_code, 400)
        self.assertIn("no audio backend", response.json()["detail"])

    def test_image_routes_refuse_an_audio_backend(self):
        client = self._client()

        response = client.post(
            "/images/generations", json={"prompt": "a cat", "model": "pockettts"}
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("/audio/speech", response.json()["detail"])

    # -- failures ------------------------------------------------------------

    def test_cancellation_is_a_409(self):
        client = self._client(StubSpeechBackend(error=GenerationCancelled()))

        self.assertEqual(self._post(client).status_code, 409)

    def test_backend_failure_is_a_500_with_the_reason(self):
        client = self._client(StubSpeechBackend(error=RuntimeError("model exploded")))

        response = self._post(client)

        self.assertEqual(response.status_code, 500)
        self.assertIn("model exploded", response.json()["detail"])

    def test_temp_files_are_removed_after_the_response(self):
        client = self._client()

        self._post(client, response_format="mp3", speed=1.5)

        out_dir = Path(self.backend.calls[0]["config"]["output_file"]).parent
        self.assertFalse(out_dir.exists())

    def test_the_request_is_unregistered_when_it_finishes(self):
        client = self._client()

        self._post(client, request_id="abc")

        self.assertEqual(client.get("/audio/progress/abc").status_code, 404)
        self.assertEqual(client.post("/audio/cancellations/abc").status_code, 404)

    # -- voices & listing ----------------------------------------------------

    def test_voices_lists_the_backends_voices(self):
        response = self._client().get("/audio/voices")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual([v["id"] for v in body["data"]], ["alba", "marius"])
        self.assertEqual(body["default"], "alba")

    def test_backends_hides_audio_unless_asked(self):
        client = self._client()

        self.assertNotIn("pockettts", client.get("/backends").json()["backends"])
        audio = client.get("/backends", params={"media": "audio"}).json()
        self.assertEqual(audio["backends"], ["pockettts"])
        self.assertEqual(audio["capabilities"]["pockettts"]["media"], "audio")


class VoiceCloneApiTests(unittest.TestCase):
    """POST /audio/voices: register a sample, then speak with its id."""

    _client = SpeechApiTests._client

    def _create(self, client, audio=b"RIFFsample", **body):
        import base64

        url = "data:audio/wav;base64," + base64.b64encode(audio).decode()
        return client.post("/audio/voices", json={"audio": url, **body})

    def test_the_sample_is_registered_and_its_id_returned(self):
        client = self._client()

        response = self._create(client, name="me")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["object"], body["name"]), ("voice", "me"))
        self.assertEqual(self.backend.added[0]["bytes"], b"RIFFsample")

    def test_the_new_voice_can_be_spoken_with_in_both_voice_forms(self):
        client = self._client()
        voice_id = self._create(client).json()["id"]

        for voice in (voice_id, {"id": voice_id}):
            with self.subTest(voice=voice):
                response = client.post(
                    "/audio/speech",
                    json={"input": "hi", "voice": voice, "response_format": "wav"},
                )
                self.assertEqual(response.status_code, 200)
        self.assertEqual(self.backend.calls[0]["config"]["voice"], voice_id)

    def test_cloned_voices_are_listed_as_custom(self):
        client = self._client()
        voice_id = self._create(client, name="me").json()["id"]

        data = client.get("/audio/voices").json()["data"]

        self.assertIn(
            {"id": voice_id, "object": "voice", "name": "me", "custom": True}, data
        )
        self.assertEqual(data[0], {"id": "alba", "object": "voice"})

    def test_an_unreadable_sample_is_the_clients_error(self):
        response = self._create(self._client(), audio=b"bad")

        self.assertEqual(response.status_code, 400)
        self.assertIn("could not read", response.json()["detail"])

    def test_the_audio_must_be_base64_not_a_url(self):
        client = self._client()

        for audio in ("https://example.com/a.wav", "data:audio/wav;base64,@@@", "!!"):
            with self.subTest(audio=audio):
                response = client.post("/audio/voices", json={"audio": audio})
                self.assertEqual(response.status_code, 400)

    def test_an_oversized_sample_is_refused_before_the_backend_sees_it(self):
        client = self._client()

        with patch.object(main, "MAX_VOICE_SAMPLE_BYTES", 4):
            response = self._create(client, audio=b"too long")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.backend.added, [])

    def test_a_non_audio_model_is_rejected(self):
        response = self._create(self._client(), model="qwenimage21")

        self.assertEqual(response.status_code, 400)


class CpuBackendResidencyTests(unittest.TestCase):
    """A CPU-only TTS model must not evict a GPU model, nor be evicted by one."""

    class Fake:
        def __init__(self, config=None):
            self.disposed = False

        def dispose(self):
            self.disposed = True

    def setUp(self):
        self.cache = {}
        self.in_use = {}
        for p in (
            patch.object(main, "_backend_cache", self.cache),
            patch.object(main, "_backend_in_use", self.in_use),
            patch.object(main, "SINGLE_MODEL", True),
            patch.object(main, "CONFIG", {"backends": {}}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _load(self, backend_id):
        module = type("M", (), {backend_id: self.Fake})
        with patch("importlib.import_module", return_value=module):
            return main.get_backend(backend_id)

    def test_loading_tts_keeps_the_gpu_model(self):
        gpu = self._load("qwenimage21")

        self._load("pockettts")

        self.assertFalse(gpu.disposed)
        self.assertEqual(set(self.cache), {"qwenimage21", "pockettts"})

    def test_loading_a_gpu_model_keeps_tts(self):
        self._load("qwenimage21")
        tts = self._load("pockettts")

        self._load("sd15")

        self.assertFalse(tts.disposed)
        self.assertEqual(set(self.cache), {"pockettts", "sd15"})

    def test_a_busy_tts_request_does_not_block_a_gpu_switch(self):
        self._load("qwenimage21")
        self._load("pockettts")
        self.in_use["pockettts"] = 1

        self._load("sd15")

        self.assertEqual(set(self.cache), {"pockettts", "sd15"})


if __name__ == "__main__":
    unittest.main()

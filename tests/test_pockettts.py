"""pockettts backend against a fake pocket_tts module (the real model is ~0.5 GB)."""

import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import torch

from app.backends.MediaBackend import GenerationCancelled

RATE = 24000


class FakeModel:
    sample_rate = RATE

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.prompts = []
        self.streams = []

    @classmethod
    def load_model(cls, **kwargs):
        cls.last = cls(**kwargs)
        return cls.last

    def get_state_for_audio_prompt(self, source):
        self.prompts.append(source)
        return {"voice": str(source)}

    def generate_audio_stream(self, state, text):
        self.streams.append((state, text))
        for value in (0.25, -0.25):
            yield torch.full((RATE // 10,), value)


def fake_pocket_tts():
    package = types.ModuleType("pocket_tts")
    package.TTSModel = FakeModel
    utils = types.ModuleType("pocket_tts.utils")
    inner = types.ModuleType("pocket_tts.utils.utils")
    inner.PREDEFINED_VOICES = {"alba": "x", "marius": "y"}
    return {
        "pocket_tts": package,
        "pocket_tts.utils": utils,
        "pocket_tts.utils.utils": inner,
    }


class FakeModelCase(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(sys.modules, fake_pocket_tts())
        patcher.start()
        self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def backend(self, **config):
        from app.backends.audio.pockettts import pockettts

        return pockettts(config)

    def config(self, **extra):
        return {"output_file": str(self.tmp / "out.wav"), **extra}


class PocketTtsTests(FakeModelCase):
    def test_writes_a_mono_16_bit_wav_at_the_model_rate(self):
        backend = self.backend()

        path = backend.execute("Hello", self.config())

        with wave.open(path) as wav:
            self.assertEqual(
                (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()),
                (1, 2, RATE),
            )
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        self.assertEqual(len(samples), RATE // 5)
        self.assertEqual(samples[0], int(0.25 * 32767))
        self.assertEqual(samples[-1], int(-0.25 * 32767))

    def test_voices_are_predefined_plus_configured_sorted(self):
        clone = self.tmp / "me.wav"
        clone.write_bytes(b"")

        backend = self.backend(voices={"me": str(clone)})

        self.assertEqual(backend.voices(), ["alba", "marius", "me"])

    def test_a_configured_voice_is_encoded_from_its_file_once(self):
        clone = self.tmp / "me.wav"
        clone.write_bytes(b"")
        backend = self.backend(voices={"me": str(clone)})

        backend.execute("one", self.config(voice="me"))
        backend.execute("two", self.config(voice="me"))

        self.assertEqual(backend.model.prompts, [clone])

    def test_the_configured_default_voice_is_used(self):
        backend = self.backend(voice="marius")

        backend.execute("hi", self.config())

        self.assertEqual(backend.model.streams[0][0], {"voice": "marius"})

    def test_unknown_voice_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown voice"):
            self.backend().execute("hi", self.config(voice="/etc/passwd"))

    def test_a_missing_voice_file_fails_at_load(self):
        with self.assertRaises(FileNotFoundError):
            self.backend(voices={"ghost": str(self.tmp / "nope.wav")})

    def test_a_bad_default_voice_fails_at_load(self):
        with self.assertRaises(ValueError):
            self.backend(voice="nobody")

    def test_temperature_is_passed_to_the_model_as_temp(self):
        backend = self.backend(temperature=0.5, lsd_decode_steps=2)

        self.assertEqual(backend.model.kwargs, {"temp": 0.5, "lsd_decode_steps": 2})

    def test_seed_makes_the_sampling_reproducible(self):
        backend = self.backend()
        seen = []
        original = backend.model.generate_audio_stream

        def spy(state, text):
            seen.append(torch.rand(1).item())
            return original(state, text)

        backend.model.generate_audio_stream = spy
        backend.execute("a", self.config(seed=3))
        backend.execute("a", self.config(seed=3))

        self.assertEqual(seen[0], seen[1])

    def test_cancellation_before_start_raises(self):
        event = Event()
        event.set()

        with self.assertRaises(GenerationCancelled):
            self.backend().execute("hi", self.config(cancellation_event=event))

    def test_cancellation_between_chunks_raises(self):
        backend = self.backend()
        event = Event()
        original = backend.model.generate_audio_stream

        def stream(state, text):
            for chunk in original(state, text):
                event.set()
                yield chunk

        backend.model.generate_audio_stream = stream

        with self.assertRaises(GenerationCancelled):
            backend.execute("hi", self.config(cancellation_event=event))

    def test_progress_counts_chunks(self):
        progress = {"step": 0, "total_steps": 0}

        self.backend().execute("hi", self.config(progress_state=progress))

        self.assertEqual(progress["step"], 2)

    def test_dispose_drops_the_model_and_cached_voices(self):
        backend = self.backend()
        backend.execute("hi", self.config())

        backend.dispose()

        self.assertIsNone(backend.model)
        self.assertEqual(backend._voice_states, {})


if __name__ == "__main__":
    unittest.main()


class CustomVoiceTests(FakeModelCase):
    """Uploaded voice samples (real ffmpeg decode, fake model)."""

    def sample(self, seconds=2.0, rate=44100):
        path = self.tmp / "sample.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"\x20\x00\x20\x00" * int(rate * seconds))
        return path.read_bytes()

    def test_a_sample_becomes_a_voice_the_model_can_speak_with(self):
        backend = self.backend()

        voice = backend.add_voice(self.sample(), "me")
        backend.execute("hi", self.config(voice=voice["id"]))

        self.assertEqual(voice["name"], "me")
        self.assertTrue(backend.has_voice(voice["id"]))
        self.assertEqual(backend.custom_voices(), [voice])

    def test_the_same_sample_is_not_encoded_twice(self):
        backend = self.backend()
        sample = self.sample()

        first = backend.add_voice(sample, "a")
        second = backend.add_voice(sample, "b")

        self.assertEqual(first["id"], second["id"])
        self.assertEqual(second["name"], "a")
        self.assertEqual(len(backend.model.prompts), 1)

    def test_a_sample_is_decoded_to_the_model_rate_in_mono(self):
        backend = self.backend()
        seen = {}

        def capture(path):
            with wave.open(str(path)) as wav:
                seen["shape"] = (wav.getnchannels(), wav.getframerate())
            return {}

        backend.model.get_state_for_audio_prompt = capture
        backend.add_voice(self.sample(rate=44100))

        self.assertEqual(seen["shape"], (1, RATE))

    def test_garbage_is_rejected_as_a_value_error(self):
        with self.assertRaises(ValueError):
            self.backend().add_voice(b"this is not audio at all")

    def test_a_clip_under_a_second_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            self.backend().add_voice(self.sample(seconds=0.3))

    def test_long_samples_are_capped_at_thirty_seconds(self):
        backend = self.backend()
        seen = {}

        def capture(path):
            with wave.open(str(path)) as wav:
                seen["seconds"] = wav.getnframes() / wav.getframerate()
            return {}

        backend.model.get_state_for_audio_prompt = capture
        backend.add_voice(self.sample(seconds=40, rate=8000))

        self.assertAlmostEqual(seen["seconds"], 30, delta=0.1)

    def test_only_the_newest_voices_are_kept(self):
        backend = self.backend()
        with patch("app.backends.audio.pockettts.MAX_CUSTOM_VOICES", 2):
            ids = [
                backend.add_voice(self.sample(seconds=1.5 + i / 10))["id"]
                for i in range(3)
            ]

        self.assertEqual([v["id"] for v in backend.custom_voices()], ids[1:])

    def test_dispose_forgets_uploaded_voices(self):
        backend = self.backend()
        voice = backend.add_voice(self.sample())

        backend.dispose()

        self.assertEqual(backend._custom, {})

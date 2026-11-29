"""Kyutai Pocket TTS text-to-speech (100M parameters, CPU-only).

Runs entirely on the CPU, so it never competes with an image or video model for
VRAM (see the `cpu` capability in app/main.py). Output is a 16-bit mono 24 kHz
WAV; the server converts it to the format/speed the client asked for.

Voices are the eight predefined Kyutai embeddings, any `voices:` entries in
config (name -> wav/safetensors path), and samples uploaded at runtime through
`add_voice` (kept in memory, newest few). Requests can only name a voice, never
a path or URL, so a client cannot make the server read arbitrary files or fetch
arbitrary hosts; an upload is decoded from bytes the client sent, nothing more.
"""

import hashlib
import tempfile
import threading
import wave
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..MediaBackend import MediaBackend
from .encoding import decode_sample

DEFAULT_VOICE = "alba"
# Uploaded samples held at once; each keeps a model state (a few MB) resident.
MAX_CUSTOM_VOICES = 16
# Pocket TTS reads at most 30 s of a prompt; under a second is not a voice.
MAX_SAMPLE_SECONDS = 30
MIN_SAMPLE_SECONDS = 1.0


class pockettts(MediaBackend):
    def __init__(self, backend_config: dict = {}):
        super().__init__(backend_config)
        from pocket_tts import TTSModel
        from pocket_tts.utils.utils import PREDEFINED_VOICES

        kwargs = {
            key: backend_config[key]
            for key in ("temperature", "lsd_decode_steps", "eos_threshold")
            if backend_config.get(key) is not None
        }
        if "temperature" in kwargs:
            kwargs["temp"] = kwargs.pop("temperature")
        self.model = TTSModel.load_model(**kwargs)
        self.sample_rate = int(self.model.sample_rate)

        self._custom_voices = {
            str(name): Path(str(path)).expanduser()
            for name, path in (backend_config.get("voices") or {}).items()
        }
        for name, path in self._custom_voices.items():
            if not path.is_file():
                raise FileNotFoundError(f"voice '{name}': {path} does not exist")
        self._voice_names = sorted(set(PREDEFINED_VOICES) | set(self._custom_voices))
        self.default_voice = backend_config.get("voice") or DEFAULT_VOICE
        if self.default_voice not in self._voice_names:
            raise ValueError(
                f"default voice '{self.default_voice}' is not one of {self._voice_names}"
            )
        self._voice_states: dict[str, dict] = {}
        # Uploaded samples: id -> {"name", "state"}, oldest first.
        self._custom: OrderedDict[str, dict] = OrderedDict()
        # The model keeps per-generation state and is not thread-safe.
        self._lock = threading.Lock()

    def voices(self) -> list[str]:
        return list(self._voice_names)

    def custom_voices(self) -> list[dict]:
        return [{"id": id_, "name": v["name"]} for id_, v in self._custom.items()]

    def has_voice(self, voice: str) -> bool:
        return voice in self._voice_names or voice in self._custom

    def add_voice(self, audio: bytes, name: str | None = None) -> dict:
        """Register a voice cloned from an audio sample; returns {"id", "name"}.

        The id is a hash of the bytes, so uploading the same sample again is a
        cheap no-op that returns the same id.
        """
        voice_id = f"voice_{hashlib.sha256(audio).hexdigest()[:16]}"
        with self._lock:
            known = self._custom.get(voice_id)
            if known is not None:
                self._custom.move_to_end(voice_id)
                return {"id": voice_id, "name": known["name"]}
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "sample"
                source.write_bytes(audio)
                wav_path = Path(tmp) / "sample.wav"
                seconds = decode_sample(
                    source, wav_path, self.sample_rate, MAX_SAMPLE_SECONDS
                )
                if seconds < MIN_SAMPLE_SECONDS:
                    raise ValueError(
                        f"the audio sample is {seconds:.1f} s; give at least "
                        f"{MIN_SAMPLE_SECONDS:.0f} s (5-30 s of clean speech works best)"
                    )
                state = self.model.get_state_for_audio_prompt(wav_path)
            name = (name or "").strip()[:64] or "custom voice"
            self._custom[voice_id] = {"name": name, "state": state}
            while len(self._custom) > MAX_CUSTOM_VOICES:
                self._custom.popitem(last=False)
        return {"id": voice_id, "name": name}

    def _voice_state(self, voice: str) -> dict:
        if voice in self._custom:
            self._custom.move_to_end(voice)
            return self._custom[voice]["state"]
        # Encoding a wav prompt takes seconds; a cached state is reusable
        # because generation copies it (copy_state=True).
        if voice not in self._voice_states:
            source = self._custom_voices.get(voice, voice)
            self._voice_states[voice] = self.model.get_state_for_audio_prompt(source)
        return self._voice_states[voice]

    def execute(self, prompt: str, config: dict = {}, batch_id=None, media=[]) -> str:
        voice = config.get("voice") or self.default_voice
        if not self.has_voice(voice):
            raise ValueError(f"unknown voice '{voice}' (available: {self._voice_names})")
        progress_state = config.get("progress_state")

        with self._lock:
            self.raise_if_cancelled(config)
            state = self._voice_state(voice)
            seed = config.get("seed")
            if seed is not None:
                import torch

                torch.manual_seed(seed)
            chunks = []
            for chunk in self.model.generate_audio_stream(state, prompt.strip()):
                self.raise_if_cancelled(config)
                chunks.append(chunk.reshape(-1).cpu().numpy())
                if progress_state is not None:
                    # Total chunks aren't known up front, so total_steps stays 0.
                    progress_state["step"] = len(chunks)

        if not chunks:
            raise RuntimeError("the model produced no audio")
        samples = np.clip(np.concatenate(chunks), -1.0, 1.0)
        pcm16 = (samples * 32767.0).astype("<i2")

        output_file = config["output_file"]
        with wave.open(output_file, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(pcm16.tobytes())
        self.last_imagegen_prompt = prompt
        return output_file

    def dispose(self) -> None:
        self._voice_states = {}
        self._custom = OrderedDict()
        super().dispose()

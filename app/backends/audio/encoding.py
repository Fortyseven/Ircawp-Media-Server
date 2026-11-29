"""Turn a backend's 16-bit mono WAV into the audio format a client asked for.

Backends always emit WAV; this is the one place that applies `speed` and picks
the container/codec, so a future TTS backend gets every OpenAI format for free.
"""

import logging
import shutil
import subprocess
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

# response_format -> (media type, ffmpeg output args). `opus` is Ogg-wrapped and
# `aac` is raw ADTS, matching what OpenAI returns for those formats.
FORMATS: dict[str, tuple[str, list[str]]] = {
    "mp3": ("audio/mpeg", ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"]),
    "opus": ("audio/opus", ["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"]),
    "aac": ("audio/aac", ["-c:a", "aac", "-b:a", "128k", "-f", "adts"]),
    "flac": ("audio/flac", ["-c:a", "flac", "-f", "flac"]),
    "wav": ("audio/wav", ["-c:a", "pcm_s16le", "-f", "wav"]),
    "pcm": ("audio/pcm", ["-f", "s16le"]),
}


def media_type(response_format: str) -> str:
    return FORMATS[response_format][0]


def tempo_filter(speed: float) -> str:
    """ffmpeg `atempo` chain for `speed` (pitch-preserving).

    A single atempo stage is only guaranteed within 0.5-2.0, so larger changes
    are chained from stages that each stay inside that range.
    """
    stages = []
    while speed < 0.5:
        stages.append(0.5)
        speed /= 0.5
    while speed > 2.0:
        stages.append(2.0)
        speed /= 2.0
    stages.append(speed)
    return ",".join(f"atempo={stage:.6g}" for stage in stages)


def encode_speech(wav_path: str | Path, response_format: str, speed: float = 1.0) -> bytes:
    """Return the audio in `response_format` at `speed`x. Blocking (runs ffmpeg)."""
    wav_path = Path(wav_path)
    if speed == 1.0 and response_format == "wav":
        return wav_path.read_bytes()
    if speed == 1.0 and response_format == "pcm":
        with wave.open(str(wav_path), "rb") as wav:
            return wav.readframes(wav.getnframes())

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"ffmpeg is required for response_format '{response_format}' / speed != 1"
        )
    out_path = wav_path.with_name(f"{wav_path.stem}.{response_format}.out")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_path)]
    if speed != 1.0:
        command += ["-af", tempo_filter(speed)]
    command += FORMATS[response_format][1] + [str(out_path)]
    try:
        proc = subprocess.run(command, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to encode {response_format}: {proc.stderr.strip()}")
        return out_path.read_bytes()
    finally:
        out_path.unlink(missing_ok=True)


def decode_sample(
    src_path: str | Path, dst_wav: str | Path, sample_rate: int, max_seconds: float
) -> float:
    """Normalise any browser-playable audio to a mono 16-bit WAV, capped in length.

    Returns the resulting duration in seconds. Raises ValueError when ffmpeg
    cannot read the input (the caller's data is at fault, not the server).
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to read voice samples")
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src_path),
         "-vn", "-t", str(max_seconds), "-ac", "1", "-ar", str(sample_rate),
         "-c:a", "pcm_s16le", str(dst_wav)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        logger.warning("ffmpeg rejected a voice sample: %s", proc.stderr.strip())
        raise ValueError("could not read the audio sample (unsupported or corrupt audio)")
    with wave.open(str(dst_wav), "rb") as wav:
        return wav.getnframes() / wav.getframerate()

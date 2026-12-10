"""AudioExtractor: FFmpeg-based audio/video extraction and format normalization.

Converts MP4 music videos, MP3 files, and arbitrary WAV files into a standardized
44.1 kHz PCM WAV ready for vocal separation and melody extraction.
Uses system `ffmpeg` if present in PATH, otherwise falls back to `imageio-ffmpeg`'s
bundled static binary so Windows users need zero manual PATH setup.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import soundfile as sf


class AudioExtractionError(RuntimeError):
    """Raised when audio/video extraction fails or FFmpeg is unavailable."""


@dataclass(frozen=True)
class ExtractedAudioInfo:
    """Metadata for a standardized extracted WAV file."""

    wav_path: Path
    sample_rate: int
    channels: int
    duration_sec: float
    source_format: str


def resolve_ffmpeg_binary() -> Optional[str]:
    """Locate an executable FFmpeg binary (PATH first, then imageio-ffmpeg fallback)."""
    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def extract_to_standard_wav(
    input_path: str | Path,
    output_wav: str | Path,
    target_sr: int = 44100,
    channels: int = 2,
    max_duration_sec: float = 300.0,
) -> ExtractedAudioInfo:
    """Extract and normalize audio from MP4, MP3, or WAV into standard PCM_16 WAV.

    Args:
        input_path: Path to source .mp4, .mp3, or .wav file.
        output_wav: Destination standardized .wav file path.
        target_sr: Target sample rate in Hz (default 44100).
        channels: Output channel count (2 = stereo for Demucs compatibility).
        max_duration_sec: Hard safety cap on audio length for CPU responsiveness.
    """
    src = Path(input_path)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower().lstrip(".")

    if not src.is_file():
        raise AudioExtractionError(f"Input media file not found: {src}")

    ffmpeg_bin = resolve_ffmpeg_binary()
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src),
            "-vn",  # Strip video stream (essential for MP4)
            "-t",
            str(max_duration_sec),
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(target_sr),
            "-ac",
            str(channels),
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not dst.is_file():
            err_tail = (proc.stderr or proc.stdout or "Unknown FFmpeg error")[-400:]
            raise AudioExtractionError(f"FFmpeg failed to extract audio from .{ext}: {err_tail}")
    elif ext == "wav":
        # Pure-Python fallback for WAV when FFmpeg is absent
        data, sr = sf.read(str(src), dtype="float32")
        if data.ndim == 1 and channels == 2:
            import numpy as np

            data = np.stack([data, data], axis=-1)
        sf.write(str(dst), data, sr, subtype="PCM_16")
    else:
        raise AudioExtractionError(
            f"FFmpeg is required to decode .{ext} files. Install `imageio-ffmpeg` or system FFmpeg."
        )

    info = sf.info(str(dst))
    if info.duration <= 0.05:
        raise AudioExtractionError("Extracted audio is empty or too short (< 50 ms).")

    return ExtractedAudioInfo(
        wav_path=dst,
        sample_rate=info.samplerate,
        channels=info.channels,
        duration_sec=round(float(info.duration), 3),
        source_format=ext,
    )

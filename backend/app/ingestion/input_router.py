"""InputRouter: Unified entry point for MIDI, MP3/WAV, and MP4 inputs.

Guarantees the core architectural invariant:
Every supported input format (MIDI, Audio, or Video) is converted into the
canonical `MelodyData` representation before entering Music Analysis and the
Joint Multi-Voice Harmony Generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.analysis.midi_parser import parse_midi_file
from app.audio_processing.extractor import ExtractedAudioInfo, extract_to_standard_wav
from app.audio_processing.melody_extractor import (
    ExtractionDiagnostics,
    get_melody_extractor,
)
from app.audio_processing.separator import SeparationResult, get_vocal_separator
from app.models.melody import MelodyData

SUPPORTED_MIDI_EXTS = {".mid", ".midi"}
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3"}
SUPPORTED_VIDEO_EXTS = {".mp4"}
SUPPORTED_ALL_EXTS = SUPPORTED_MIDI_EXTS | SUPPORTED_AUDIO_EXTS | SUPPORTED_VIDEO_EXTS


class UnsupportedMediaError(ValueError):
    """Raised when an uploaded file has an unsupported extension."""


@dataclass
class IngestionOutcome:
    """Unified output from ingesting MIDI, MP3/WAV, or MP4 into MelodyData."""

    melody: MelodyData
    source_format: str
    needs_confirmation: bool
    extracted_audio: Optional[ExtractedAudioInfo] = None
    separation: Optional[SeparationResult] = None
    diagnostics: Optional[ExtractionDiagnostics] = None


def ingest_media_file(
    raw_bytes: bytes,
    filename: str,
    work_dir: Path,
    allow_polyphonic_top_line: bool = False,
    audio_mode: str = "full_song",       # "full_song" or "dry_vocal"
    lead_strategy: str = "dominant",     # "dominant" or "top_line"
    smoothing: str = "vocal_smooth",     # "vocal_smooth", "balanced", or "detailed"
    extractor_backend: str = "auto",     # "auto" (TorchCREPE), "torchcrepe_neural", or "librosa_pyin"
) -> IngestionOutcome:
    """Route an uploaded MIDI, MP3/WAV, or MP4 file into Unified MelodyData."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_ALL_EXTS:
        raise UnsupportedMediaError(
            f"Unsupported format '{ext}'. Supported formats: .mid, .midi, .wav, .mp3, .mp4"
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    raw_path = work_dir / f"input{ext}"
    raw_path.write_bytes(raw_bytes)

    # 1. MIDI direct path (fast, deterministic gold standard)
    if ext in SUPPORTED_MIDI_EXTS:
        melody = parse_midi_file(
            raw_bytes,
            source_name=filename,
            allow_polyphonic_top_line=allow_polyphonic_top_line,
        )
        return IngestionOutcome(
            melody=melody,
            source_format=ext.lstrip("."),
            needs_confirmation=False,
        )

    # 2. Audio (MP3/WAV) & Video (MP4) pipeline:
    #    Audio Extraction -> Vocal Separation -> Melody Extraction -> MelodyData
    extracted = extract_to_standard_wav(
        input_path=raw_path,
        output_wav=work_dir / "extracted.wav",
        target_sr=44100,
        channels=2,
    )

    separator = get_vocal_separator(mode=audio_mode)
    sep_res = separator.separate(
        input_wav=extracted.wav_path,
        output_dir=work_dir / "stems",
    )

    extractor = get_melody_extractor(extractor_backend)
    melody, diag = extractor.extract(
        vocal_wav=sep_res.vocal_wav,
        source_name=filename,
        strategy=lead_strategy,
        smoothing=smoothing,
    )

    return IngestionOutcome(
        melody=melody,
        source_format=ext.lstrip("."),
        needs_confirmation=True,
        extracted_audio=extracted,
        separation=sep_res,
        diagnostics=diag,
    )

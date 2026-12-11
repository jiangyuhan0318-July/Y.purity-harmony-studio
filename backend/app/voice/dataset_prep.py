"""Local Dry-Vocal Dataset Preprocessor & Quality Auditor for Phase 3B (RVC v2).

Prepares raw self-recorded (or artist-authorized) singing clips into a clean,
Colab-ready RVC v2 training dataset (`dataset.zip`):
  1. Converts .wav / .mp3 / .m4a / .flac / .mp4 to mono 40 kHz PCM_16 via FFmpeg.
  2. Applies 65 Hz high-pass filter to remove room rumble / mic handling noise.
  3. Performs silence-aware slicing into clean 1.5s–8.0s vocal clips.
  4. Peak-normalizes clips to -1.5 dBFS and detects source clipping.
  5. Audits vocal pitch-range coverage (low / mid / high span in semitones) so
     the singer knows whether head-voice & chest-voice registers are well covered
     before spending GPU time on Colab.
  6. Packages `slices/*.wav` + `dataset_report.json` into a single `dataset.zip`.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from app.audio_processing.extractor import extract_to_standard_wav

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
RVC_TARGET_SR = 40000


def midi_to_note_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES[midi % 12]}{octave}"


@dataclass(frozen=True)
class DatasetAuditReport:
    """Quality and vocal-range coverage summary for an RVC v2 training dataset."""

    dataset_name: str
    sample_rate: int
    source_files_count: int
    slice_count: int
    total_duration_sec: float
    avg_slice_sec: float
    clipped_slices_count: int
    min_midi: int
    median_midi: int
    max_midi: int
    comfortable_min_midi: int
    comfortable_max_midi: int
    min_note: str
    median_note: str
    max_note: str
    comfortable_min_note: str
    comfortable_max_note: str
    pitch_span_semitones: int
    register_coverage: str       # "full", "moderate", or "narrow"
    warnings: list[str]
    zip_path: str


def _highpass_vocal(y: np.ndarray, sr: int, cutoff_hz: float = 65.0) -> np.ndarray:
    """Remove low-frequency rumble below 65 Hz using zero-phase Butterworth filter."""
    if len(y) < 64:
        return y
    sos = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _split_long_segment(
    seg: np.ndarray,
    sr: int,
    max_sec: float = 8.0,
    min_sec: float = 1.5,
) -> list[np.ndarray]:
    """Recursively split segments longer than max_sec at the quietest interior valley."""
    max_n = int(round(max_sec * sr))
    min_n = int(round(min_sec * sr))
    if len(seg) <= max_n:
        return [seg] if len(seg) >= min_n else []

    # Search for quietest RMS window in the middle 50% of the segment
    search_lo = max(min_n, int(len(seg) * 0.25))
    search_hi = min(len(seg) - min_n, int(len(seg) * 0.75))
    if search_lo >= search_hi:
        cut = len(seg) // 2
    else:
        hop = 512
        sub = seg[search_lo:search_hi]
        rms = librosa.feature.rms(y=sub, frame_length=1024, hop_length=hop)[0]
        min_frame = int(np.argmin(rms))
        cut = search_lo + min_frame * hop

    left = seg[:cut]
    right = seg[cut:]
    return _split_long_segment(left, sr, max_sec, min_sec) + _split_long_segment(
        right, sr, max_sec, min_sec
    )


def _slice_vocal_audio(
    y: np.ndarray,
    sr: int,
    top_db: float = 32.0,
    min_sec: float = 1.5,
    max_sec: float = 8.0,
    merge_pause_sec: float = 0.35,
) -> list[np.ndarray]:
    """Split continuous recording into clean 1.5s–8.0s vocal clips."""
    intervals = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        return []

    max_pause = int(round(merge_pause_sec * sr))
    max_len = int(round(max_sec * sr))
    pad = int(round(0.06 * sr))  # 60 ms gentle breath padding at slice edges

    # Merge nearby non-silent intervals while keeping combined length <= max_sec
    merged: list[list[int]] = []
    for s, e in intervals:
        s_i, e_i = int(s), int(e)
        if merged and (s_i - merged[-1][1]) <= max_pause and (e_i - merged[-1][0]) <= max_len:
            merged[-1][1] = e_i
        else:
            merged.append([s_i, e_i])

    slices: list[np.ndarray] = []
    for s, e in merged:
        s_pad = max(0, s - pad)
        e_pad = min(len(y), e + pad)
        seg = y[s_pad:e_pad]
        slices.extend(_split_long_segment(seg, sr, max_sec=max_sec, min_sec=min_sec))
    return slices


def _estimate_pitch_range(slices: Sequence[np.ndarray], sr: int) -> tuple[int, int, int, int, int]:
    """Audit vocal pitch range: (p5_min, p10_comfort_min, p50_med, p90_comfort_max, p95_max)."""
    if not slices:
        return 0, 0, 0, 0, 0
    step = max(1, len(slices) // 12)
    sampled = slices[::step][:12]

    all_midis: list[np.ndarray] = []
    for seg in sampled:
        y22 = librosa.resample(seg, orig_sr=sr, target_sr=22050)
        f0, vf, _ = librosa.pyin(
            y22,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C6"),
            sr=22050,
            hop_length=512,
        )
        valid = f0[vf & ~np.isnan(f0)]
        if len(valid) > 0:
            all_midis.append(librosa.hz_to_midi(valid))

    if not all_midis:
        return 0, 0, 0, 0, 0

    concat = np.concatenate(all_midis)
    lo = int(round(float(np.percentile(concat, 5))))
    c_lo = int(round(float(np.percentile(concat, 10))))
    med = int(round(float(np.percentile(concat, 50))))
    c_hi = int(round(float(np.percentile(concat, 90))))
    hi = int(round(float(np.percentile(concat, 95))))
    return lo, c_lo, med, c_hi, hi


def prepare_rvc_dataset(
    input_files: Sequence[str | Path],
    output_dir: str | Path,
    dataset_name: str = "my_voice",
    target_sr: int = RVC_TARGET_SR,
    min_slice_sec: float = 1.5,
    max_slice_sec: float = 8.0,
) -> DatasetAuditReport:
    """Process one or more raw dry-vocal recordings into a Colab-ready RVC v2 dataset.zip."""
    if not input_files:
        raise ValueError("At least one vocal recording file must be provided.")

    safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in dataset_name.strip()) or "my_voice"
    out_root = Path(output_dir)
    raw_dir = out_root / "normalized_sources"
    slices_dir = out_root / "slices"
    raw_dir.mkdir(parents=True, exist_ok=True)
    slices_dir.mkdir(parents=True, exist_ok=True)

    all_slices: list[np.ndarray] = []
    clipped_count = 0

    for idx, src in enumerate(input_files):
        src_path = Path(src)
        std_wav = raw_dir / f"src_{idx:02d}.wav"
        extract_to_standard_wav(
            input_path=src_path,
            output_wav=std_wav,
            target_sr=target_sr,
            channels=1,
            max_duration_sec=1800.0,  # Up to 30 min per recording
        )
        y, sr = sf.read(str(std_wav), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        # Remove DC offset & sub-65 Hz rumble
        y = y - float(np.mean(y))
        y = _highpass_vocal(y, sr=sr, cutoff_hz=65.0)

        segs = _slice_vocal_audio(
            y,
            sr=sr,
            min_sec=min_slice_sec,
            max_sec=max_slice_sec,
        )
        for seg in segs:
            peak = float(np.max(np.abs(seg)))
            if peak < 0.015:
                continue
            if peak >= 0.99:
                clipped_count += 1
            # Normalize peak cleanly to -1.5 dBFS (0.84)
            norm = (seg / peak) * 0.84
            # 10 ms edge fade to avoid clicks
            fade = min(int(0.01 * sr), len(norm) // 4)
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                norm[:fade] *= ramp
                norm[-fade:] *= ramp[::-1]
            all_slices.append(norm.astype(np.float32))

    if not all_slices:
        raise ValueError(
            "No usable vocal slices (1.5s–8.0s) could be extracted. "
            "Check that the recording contains clear singing above silence."
        )

    # Write numbered 40 kHz WAV slices
    slice_paths: list[Path] = []
    total_samples = 0
    for i, seg in enumerate(all_slices, start=1):
        p = slices_dir / f"{safe_name}_{i:04d}.wav"
        sf.write(str(p), seg, target_sr, subtype="PCM_16")
        slice_paths.append(p)
        total_samples += len(seg)

    total_sec = round(total_samples / float(target_sr), 2)
    avg_sec = round(total_sec / len(all_slices), 2)

    min_m, c_min_m, med_m, c_max_m, max_m = _estimate_pitch_range(all_slices, sr=target_sr)
    span = max(0, max_m - min_m) if min_m > 0 else 0
    if span >= 18:
        coverage = "full"
    elif span >= 12:
        coverage = "moderate"
    else:
        coverage = "narrow"

    warnings: list[str] = []
    if total_sec < 180.0:
        warnings.append(
            f"Usable singing is {total_sec:.0f}s (< 3 min). Fine for a quick test, "
            "but 5–10 minutes produces much more natural high/low harmonies."
        )
    if span > 0 and span < 14:
        warnings.append(
            f"Pitch span is narrow ({span} semitones: {midi_to_note_name(min_m)}–{midi_to_note_name(max_m)}). "
            "Record additional chest-voice (low) and head-voice (high) phrases to prevent straining."
        )
    if clipped_count > 0:
        warnings.append(
            f"{clipped_count} slice(s) had digital clipping (peak >= 0.99). "
            "Consider lowering mic gain slightly on future recordings."
        )

    zip_path = out_root / f"{safe_name}_rvc_dataset.zip"
    report = DatasetAuditReport(
        dataset_name=safe_name,
        sample_rate=target_sr,
        source_files_count=len(input_files),
        slice_count=len(slice_paths),
        total_duration_sec=total_sec,
        avg_slice_sec=avg_sec,
        clipped_slices_count=clipped_count,
        min_midi=min_m,
        median_midi=med_m,
        max_midi=max_m,
        comfortable_min_midi=c_min_m,
        comfortable_max_midi=c_max_m,
        min_note=midi_to_note_name(min_m) if min_m > 0 else "N/A",
        median_note=midi_to_note_name(med_m) if med_m > 0 else "N/A",
        max_note=midi_to_note_name(max_m) if max_m > 0 else "N/A",
        comfortable_min_note=midi_to_note_name(c_min_m) if c_min_m > 0 else "N/A",
        comfortable_max_note=midi_to_note_name(c_max_m) if c_max_m > 0 else "N/A",
        pitch_span_semitones=span,
        register_coverage=coverage,
        warnings=warnings,
        zip_path=str(zip_path),
    )

    report_file = out_root / "dataset_report.json"
    report_file.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sp in slice_paths:
            zf.write(sp, arcname=f"slices/{sp.name}")
        zf.write(report_file, arcname="dataset_report.json")

    return report

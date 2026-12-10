"""Melody Extraction converting vocal WAV audio into Unified MelodyData.

Supports two pluggable MIR backends sharing the same vocal-stabilization and
music-theory post-processing pipeline:
  1. `TorchCrepeExtractor` (Deep Learning MIR — Default when installed):
     Uses CREPE CNN pitch estimation + Viterbi trajectory decoding (`torchcrepe`)
     which is dramatically more continuous and accurate on real singing with reverb,
     vibrato, and register shifts than classic signal-processing F0 trackers.
  2. `LibrosaPyinExtractor` (Classic Signal Processing MIR — Lightweight fallback):
     Probabilistic YIN F0 tracking (`librosa.pyin`).

Shared Vocal Post-Processing Pipeline:
  - Gentle energy & confidence gating -> continuous float MIDI contour
  - Global a-cappella tuning calibration
  - Short dropout bridging (<= 140 ms inside active singing)
  - Edge-preserving median smoothing & hysteresis pitch locking
  - Core-window median pitch estimation (ignores attack scoop & breath tail)
  - Key-aware stray-note snapping (snaps brief out-of-scale glitches to diatonic scale)
  - Legato phrase connection (closes tiny inter-note gaps <= 160 ms within a phrase)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from app.analysis.music_analyzer import detect_key
from app.models.melody import MelodyData, NoteEvent, TempoEvent, TimeSignatureEvent


class MelodyExtractionError(RuntimeError):
    """Raised when no usable vocal melody can be extracted from audio."""


@dataclass(frozen=True)
class SmoothingPreset:
    """Tunable parameters controlling vocal pitch stability vs rhythmic detail."""

    name: str
    median_frames: int           # Odd window size for float-MIDI vibrato smoothing
    hysteresis_semitones: float  # Departure required to leave current locked pitch
    min_note_sec: float          # Minimum standalone note duration
    merge_gap_sec: float         # Bridge same-pitch notes / dropouts up to this gap
    legato_connect_sec: float    # Close tiny gaps between consecutive notes inside a phrase
    voiced_prob_min: float       # Minimum pitch confidence / periodicity
    rms_gate_ratio: float        # Relative RMS energy floor to ignore silence
    use_onset_split: bool        # Split repeated same-pitch notes on strong articulation
    onset_delta: float
    key_snap_max_dur: float      # Snap out-of-scale notes shorter than this to detected scale


SMOOTHING_PRESETS: dict[str, SmoothingPreset] = {
    "vocal_smooth": SmoothingPreset(
        name="vocal_smooth",
        median_frames=7,
        hysteresis_semitones=0.62,
        min_note_sec=0.11,
        merge_gap_sec=0.14,
        legato_connect_sec=0.16,
        voiced_prob_min=0.05,
        rms_gate_ratio=0.045,
        use_onset_split=True,
        onset_delta=0.25,
        key_snap_max_dur=0.35,
    ),
    "balanced": SmoothingPreset(
        name="balanced",
        median_frames=5,
        hysteresis_semitones=0.56,
        min_note_sec=0.09,
        merge_gap_sec=0.10,
        legato_connect_sec=0.11,
        voiced_prob_min=0.04,
        rms_gate_ratio=0.035,
        use_onset_split=True,
        onset_delta=0.18,
        key_snap_max_dur=0.25,
    ),
    "detailed": SmoothingPreset(
        name="detailed",
        median_frames=3,
        hysteresis_semitones=0.50,
        min_note_sec=0.07,
        merge_gap_sec=0.05,
        legato_connect_sec=0.05,
        voiced_prob_min=0.02,
        rms_gate_ratio=0.025,
        use_onset_split=True,
        onset_delta=0.12,
        key_snap_max_dur=0.0,  # Disable key snapping in detailed mode
    ),
}


@dataclass(frozen=True)
class ExtractionDiagnostics:
    """Quality telemetry returned to the Lead Vocal Confirmation UI."""

    extractor_id: str
    voiced_ratio: float
    detected_bpm: float
    note_count: int
    polyphony_warning: bool
    strategy: str
    smoothing: str = "vocal_smooth"
    tuning_offset_cents: float = 0.0


class BaseMelodyExtractor(ABC):
    """Abstract interface converting a vocal WAV file into canonical MelodyData."""

    extractor_id: str = "base"
    extractor_label: str = "Base Melody Extractor"

    @abstractmethod
    def extract(
        self,
        vocal_wav: Path,
        source_name: str,
        strategy: str = "dominant",
        smoothing: str = "vocal_smooth",
    ) -> tuple[MelodyData, ExtractionDiagnostics]:
        """Extract monophonic lead melody into Unified MelodyData."""


def _bridge_short_dropouts(
    contour: np.ndarray,
    rms_norm: np.ndarray,
    max_gap_frames: int,
    rms_floor: float,
) -> np.ndarray:
    """Linearly interpolate brief F0 NaN dropouts inside active singing phrases."""
    out = contour.copy()
    n = len(out)
    i = 0
    while i < n:
        if not np.isnan(out[i]):
            i += 1
            continue
        start = i
        while i < n and np.isnan(out[i]):
            i += 1
        end = i
        gap_len = end - start
        if start > 0 and end < n and gap_len <= max_gap_frames:
            left_val = out[start - 1]
            right_val = out[end]
            gap_has_energy = float(np.mean(rms_norm[start:end])) >= rms_floor * 0.65
            if gap_has_energy and abs(right_val - left_val) <= 3.5:
                interp = np.linspace(left_val, right_val, gap_len + 2)[1:-1]
                out[start:end] = interp
    return out


def _smooth_float_contour(contour: np.ndarray, window: int) -> np.ndarray:
    """Edge-preserving NaN-aware median smoothing over voiced regions."""
    n = len(contour)
    half = window // 2
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if np.isnan(contour[i]):
            continue
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        vals = contour[lo:hi]
        valid = vals[~np.isnan(vals)]
        if len(valid) >= 1:
            out[i] = float(np.median(valid))
    return out


def _snap_stray_out_of_scale_notes(
    melody: MelodyData,
    max_dur_sec: float,
) -> list[NoteEvent]:
    """Snap brief out-of-scale glitch notes to the nearest diatonic scale tone."""
    if max_dur_sec <= 0 or len(melody.notes) < 5:
        return melody.notes

    key = detect_key(melody)
    if key.confidence < 0.50:
        return melody.notes

    scale_set = set(key.scale_pcs)
    # In minor keys also allow harmonic minor raised 7th (leading tone)
    if key.mode == "minor":
        scale_set.add((key.tonic_pc + 11) % 12)

    snapped: list[NoteEvent] = []
    for idx, note in enumerate(melody.notes):
        if (note.pitch % 12) in scale_set or note.duration >= max_dur_sec:
            snapped.append(note)
            continue

        # Choose nearest scale pitch (+/- 1 semitone), breaking ties toward previous note
        prev_p = snapped[-1].pitch if snapped else note.pitch
        candidates = [note.pitch - 1, note.pitch + 1]
        in_scale = [p for p in candidates if (p % 12) in scale_set]
        if in_scale:
            best_p = min(in_scale, key=lambda p: abs(p - prev_p))
            snapped.append(
                NoteEvent(
                    pitch=best_p,
                    start_time=note.start_time,
                    duration=note.duration,
                    velocity=note.velocity,
                    start_beat=note.start_beat,
                    duration_beats=note.duration_beats,
                )
            )
        else:
            snapped.append(note)
    return snapped


def _connect_legato_phrase(
    notes: list[NoteEvent],
    sec_per_beat: float,
    legato_connect_sec: float,
    merge_same_pitch_sec: float,
) -> list[NoteEvent]:
    """Close tiny inter-note gaps within a vocal phrase & re-merge identical pitches."""
    if len(notes) <= 1:
        return notes

    # First merge adjacent identical pitches that may have emerged after key-snapping
    merged: list[NoteEvent] = [notes[0]]
    for note in notes[1:]:
        prev = merged[-1]
        gap = note.start_time - prev.end_time
        if note.pitch == prev.pitch and gap <= merge_same_pitch_sec:
            new_dur = round(note.end_time - prev.start_time, 6)
            merged[-1] = NoteEvent(
                pitch=prev.pitch,
                start_time=prev.start_time,
                duration=new_dur,
                velocity=max(prev.velocity, note.velocity),
                start_beat=prev.start_beat,
                duration_beats=round(new_dur / sec_per_beat, 6),
            )
        else:
            merged.append(note)

    if legato_connect_sec <= 0:
        return merged

    # Extend each note slightly to bridge tiny silent gaps (<= legato_connect_sec) inside phrases
    connected: list[NoteEvent] = []
    for idx, note in enumerate(merged):
        if idx + 1 < len(merged):
            nxt = merged[idx + 1]
            gap = nxt.start_time - note.end_time
            if 0.005 < gap <= legato_connect_sec:
                new_dur = round(max(note.duration, nxt.start_time - note.start_time - 0.01), 6)
                connected.append(
                    NoteEvent(
                        pitch=note.pitch,
                        start_time=note.start_time,
                        duration=new_dur,
                        velocity=note.velocity,
                        start_beat=note.start_beat,
                        duration_beats=round(new_dur / sec_per_beat, 6),
                    )
                )
                continue
        connected.append(note)
    return connected


def _contour_to_melody(
    raw_midi: np.ndarray,
    confidence: np.ndarray,
    rms: np.ndarray,
    onset_frames: set[int],
    frame_dur: float,
    bpm: float,
    source_name: str,
    extractor_id: str,
    strategy: str,
    preset: SmoothingPreset,
) -> tuple[MelodyData, ExtractionDiagnostics]:
    """Shared vocal-stabilization pipeline converting a float MIDI contour into MelodyData."""
    n_frames = len(raw_midi)
    rms_max = float(np.max(rms)) if len(rms) else 1.0
    rms_norm = rms / max(1e-8, rms_max)

    valid_mask = ~np.isnan(raw_midi)
    if np.sum(valid_mask) < 2:
        raise MelodyExtractionError(
            "No clear vocal melody could be extracted. Try a louder recording or 'Detailed' mode."
        )

    # 1. Global tuning calibration
    deviations = raw_midi[valid_mask] - np.round(raw_midi[valid_mask])
    tuning_offset_semitones = float(np.median(deviations))
    calibrated = raw_midi - tuning_offset_semitones

    # 2. Bridge short F0 dropouts inside active singing BEFORE median smoothing
    max_gap_frames = max(2, int(round(preset.merge_gap_sec / frame_dur)))
    bridged = _bridge_short_dropouts(
        calibrated,
        rms_norm=rms_norm,
        max_gap_frames=max_gap_frames,
        rms_floor=preset.rms_gate_ratio,
    )

    # 3. Edge-preserving float-MIDI median smoothing
    smoothed = _smooth_float_contour(bridged, window=preset.median_frames)

    # 4. Hysteresis pitch segmentation + core-window median pitch
    min_frames = max(2, int(round(preset.min_note_sec / frame_dur)))
    raw_segments: list[list[float]] = []
    seg_start = -1
    locked_pitch = -1
    seg_vals: list[float] = []
    seg_rms: list[float] = []

    def commit_segment(end_f: int) -> None:
        if seg_start < 0 or not seg_vals:
            return
        n_v = len(seg_vals)
        trim = max(0, int(n_v * 0.2))
        core = seg_vals[trim : n_v - trim] if (n_v - 2 * trim) >= 2 else seg_vals
        final_pitch = int(round(float(np.median(core))))
        mean_e = float(np.mean(seg_rms)) if seg_rms else 0.5
        raw_segments.append([float(seg_start), float(end_f), float(final_pitch), mean_e])

    for i in range(n_frames):
        val = smoothed[i]
        if np.isnan(val):
            commit_segment(i)
            seg_start = -1
            locked_pitch = -1
            seg_vals = []
            seg_rms = []
            continue

        if seg_start < 0:
            seg_start = i
            locked_pitch = int(round(val))
            seg_vals = [val]
            seg_rms = [float(rms[i])]
            continue

        pitch_departed = abs(val - locked_pitch) >= preset.hysteresis_semitones
        strong_rearticulation = (i in onset_frames) and ((i - seg_start) >= min_frames)

        if pitch_departed or strong_rearticulation:
            commit_segment(i)
            seg_start = i
            locked_pitch = int(round(val))
            seg_vals = [val]
            seg_rms = [float(rms[i])]
        else:
            seg_vals.append(val)
            seg_rms.append(float(rms[i]))

    commit_segment(n_frames)

    # 5. Merge same-pitch gaps & absorb short scoops without punching holes
    merged: list[list[float]] = []
    for seg in raw_segments:
        if merged and int(seg[2]) == int(merged[-1][2]) and (seg[0] - merged[-1][1]) <= max_gap_frames:
            merged[-1][1] = seg[1]
            merged[-1][3] = 0.5 * (merged[-1][3] + seg[3])
        else:
            merged.append(seg)

    cleaned: list[list[float]] = []
    for idx, seg in enumerate(merged):
        dur_sec = (seg[1] - seg[0]) * frame_dur
        if dur_sec < preset.min_note_sec:
            if cleaned and (seg[0] - cleaned[-1][1]) <= max_gap_frames:
                cleaned[-1][1] = seg[1]
            elif idx + 1 < len(merged) and (merged[idx + 1][0] - seg[1]) <= max_gap_frames:
                merged[idx + 1][0] = seg[0]
            continue
        cleaned.append(seg)

    final_segs: list[list[float]] = []
    for seg in cleaned:
        if final_segs and int(seg[2]) == int(final_segs[-1][2]) and (seg[0] - final_segs[-1][1]) <= max_gap_frames:
            final_segs[-1][1] = seg[1]
            final_segs[-1][3] = 0.5 * (final_segs[-1][3] + seg[3])
        else:
            final_segs.append(seg)

    sec_per_beat = 60.0 / bpm
    notes: list[NoteEvent] = []
    for s_f, e_f, pitch_f, mean_e in final_segs:
        start_sec = s_f * frame_dur
        dur_sec = (e_f - s_f) * frame_dur
        vel = int(round(48 + 68 * min(1.0, mean_e / max(1e-6, rms_max))))
        notes.append(
            NoteEvent(
                pitch=max(24, min(108, int(pitch_f))),
                start_time=round(start_sec, 6),
                duration=round(dur_sec, 6),
                velocity=max(35, min(120, vel)),
                start_beat=round(start_sec / sec_per_beat, 6),
                duration_beats=round(dur_sec / sec_per_beat, 6),
            )
        )

    if not notes:
        raise MelodyExtractionError(
            "No stable melody notes remained after vocal smoothing. "
            "Try switching smoothing mode to 'Balanced' or 'Detailed'."
        )

    tempo_us = int(round(60_000_000.0 / bpm))
    temp_melody = MelodyData(
        notes=notes,
        tempo_map=[TempoEvent(tick=0, time_sec=0.0, tempo_us_per_beat=tempo_us)],
        time_signatures=[TimeSignatureEvent(tick=0, beat=0.0, numerator=4, denominator=4)],
        ticks_per_beat=480,
        source_type="audio",
        source_name=source_name,
    )

    # 6. Music-theory cleanup: snap brief out-of-scale glitches + legato phrase connection
    snapped = _snap_stray_out_of_scale_notes(temp_melody, max_dur_sec=preset.key_snap_max_dur)
    connected = _connect_legato_phrase(
        snapped,
        sec_per_beat=sec_per_beat,
        legato_connect_sec=preset.legato_connect_sec,
        merge_same_pitch_sec=preset.merge_gap_sec,
    )

    melody = MelodyData(
        notes=connected,
        tempo_map=temp_melody.tempo_map,
        time_signatures=temp_melody.time_signatures,
        ticks_per_beat=480,
        source_type="audio",
        source_name=source_name,
    )

    voiced_ratio = float(np.mean(valid_mask)) if n_frames else 0.0
    vconfs = confidence[valid_mask]
    mean_conf = float(np.mean(vconfs)) if len(vconfs) else 0.0
    polyphony_warning = mean_conf < 0.42

    diag = ExtractionDiagnostics(
        extractor_id=extractor_id,
        voiced_ratio=round(voiced_ratio, 3),
        detected_bpm=bpm,
        note_count=len(connected),
        polyphony_warning=polyphony_warning,
        strategy=strategy,
        smoothing=preset.name,
        tuning_offset_cents=round(tuning_offset_semitones * 100.0, 1),
    )
    return melody, diag


class TorchCrepeExtractor(BaseMelodyExtractor):
    """Deep Learning vocal F0 extractor using CREPE CNN + Viterbi decoding."""

    extractor_id = "torchcrepe_neural"
    extractor_label = "TorchCREPE Neural Vocal F0"

    def __init__(
        self,
        model_capacity: str = "tiny",
        sample_rate: int = 16000,
        hop_length: int = 320,  # 20 ms frame step at 16 kHz
        fmin_hz: float = 65.4,  # C2
        fmax_hz: float = 1046.5,  # C6
    ) -> None:
        self.model_capacity = model_capacity
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.fmin_hz = fmin_hz
        self.fmax_hz = fmax_hz

    @staticmethod
    def is_available() -> bool:
        try:
            import torchcrepe  # type: ignore  # noqa: F401

            return True
        except Exception:
            return False

    def extract(
        self,
        vocal_wav: Path,
        source_name: str,
        strategy: str = "dominant",
        smoothing: str = "vocal_smooth",
    ) -> tuple[MelodyData, ExtractionDiagnostics]:
        import torch
        import torchcrepe  # type: ignore

        preset = SMOOTHING_PRESETS.get(smoothing, SMOOTHING_PRESETS["vocal_smooth"])
        y, sr = librosa.load(str(vocal_wav), sr=self.sample_rate, mono=True)
        if len(y) < sr * 0.2:
            raise MelodyExtractionError("Audio is too short to extract a melody.")

        peak = float(np.max(np.abs(y)))
        if peak < 1e-4:
            raise MelodyExtractionError("Audio track is silent; no melody detected.")
        y = (y / peak).astype(np.float32)

        # Tempo estimation
        tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=self.hop_length)
        bpm = float(np.atleast_1d(tempo_arr)[0]) if tempo_arr is not None else 110.0
        if not (55.0 <= bpm <= 190.0):
            bpm = 110.0
        bpm = round(bpm, 1)

        fmin = self.fmin_hz * (1.25 if strategy == "top_line" else 1.0)
        audio_tensor = torch.from_numpy(y).unsqueeze(0)  # (1, T)

        with torch.no_grad():
            pitch, periodicity = torchcrepe.predict(
                audio_tensor,
                sr,
                hop_length=self.hop_length,
                fmin=fmin,
                fmax=self.fmax_hz,
                model=self.model_capacity,
                decoder=torchcrepe.decode.viterbi,
                return_periodicity=True,
                batch_size=512,
                device="cpu",
            )

        f0 = pitch[0].cpu().numpy()
        periodicity_np = periodicity[0].cpu().numpy()

        # Align RMS and onsets to exact same frame count
        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
        n_frames = min(len(f0), len(periodicity_np), len(rms))
        f0 = f0[:n_frames]
        periodicity_np = periodicity_np[:n_frames]
        rms = rms[:n_frames]
        rms_norm = rms / max(1e-8, float(np.max(rms)))

        onset_frames: set[int] = set()
        if preset.use_onset_split:
            oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop_length)
            onset_frames = set(
                librosa.onset.onset_detect(
                    onset_envelope=oenv,
                    sr=sr,
                    hop_length=self.hop_length,
                    delta=preset.onset_delta,
                    wait=max(5, int(round(0.14 * sr / self.hop_length))),
                    backtrack=False,
                ).tolist()
            )

        # Periodicity threshold for CREPE (0.22 cleanly keeps singing & drops silence/breath)
        per_thresh = max(0.18, preset.voiced_prob_min * 3.5)
        raw_midi = np.full(n_frames, np.nan, dtype=np.float64)
        for i in range(n_frames):
            if (
                f0[i] > 20.0
                and periodicity_np[i] >= per_thresh
                and rms_norm[i] >= preset.rms_gate_ratio
            ):
                raw_midi[i] = float(librosa.hz_to_midi(f0[i]))

        # Fallback if recording is unusually breathy
        if np.sum(~np.isnan(raw_midi)) < 4:
            for i in range(n_frames):
                if f0[i] > 20.0 and periodicity_np[i] >= 0.10 and rms_norm[i] >= 0.025:
                    raw_midi[i] = float(librosa.hz_to_midi(f0[i]))

        return _contour_to_melody(
            raw_midi=raw_midi,
            confidence=periodicity_np,
            rms=rms,
            onset_frames=onset_frames,
            frame_dur=self.hop_length / float(sr),
            bpm=bpm,
            source_name=source_name,
            extractor_id=self.extractor_id,
            strategy=strategy,
            preset=preset,
        )


class LibrosaPyinExtractor(BaseMelodyExtractor):
    """Classic MIR pitch-to-MIDI extractor using librosa.pyin."""

    extractor_id = "librosa_pyin"
    extractor_label = "librosa pYIN (Classic MIR)"

    def __init__(
        self,
        sample_rate: int = 22050,
        hop_length: int = 512,
        fmin_note: str = "C2",
        fmax_note: str = "C6",
    ) -> None:
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.fmin_hz = float(librosa.note_to_hz(fmin_note))
        self.fmax_hz = float(librosa.note_to_hz(fmax_note))

    def extract(
        self,
        vocal_wav: Path,
        source_name: str,
        strategy: str = "dominant",
        smoothing: str = "vocal_smooth",
    ) -> tuple[MelodyData, ExtractionDiagnostics]:
        preset = SMOOTHING_PRESETS.get(smoothing, SMOOTHING_PRESETS["vocal_smooth"])

        y, sr = librosa.load(str(vocal_wav), sr=self.sample_rate, mono=True)
        if len(y) < sr * 0.2:
            raise MelodyExtractionError("Audio is too short to extract a melody.")

        peak = float(np.max(np.abs(y)))
        if peak < 1e-4:
            raise MelodyExtractionError("Audio track is silent; no melody detected.")
        y = y / peak

        tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=self.hop_length)
        bpm = float(np.atleast_1d(tempo_arr)[0]) if tempo_arr is not None else 110.0
        if not (55.0 <= bpm <= 190.0):
            bpm = 110.0
        bpm = round(bpm, 1)

        fmin = self.fmin_hz * (1.25 if strategy == "top_line" else 1.0)
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=fmin,
            fmax=self.fmax_hz,
            sr=sr,
            hop_length=self.hop_length,
        )

        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
        rms_max = float(np.max(rms)) if len(rms) else 1.0
        rms_norm = rms / max(1e-8, rms_max)

        onset_frames: set[int] = set()
        if preset.use_onset_split:
            oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop_length)
            onset_frames = set(
                librosa.onset.onset_detect(
                    onset_envelope=oenv,
                    sr=sr,
                    hop_length=self.hop_length,
                    delta=preset.onset_delta,
                    wait=max(4, int(round(0.14 * sr / self.hop_length))),
                    backtrack=False,
                ).tolist()
            )

        n_frames = len(f0)
        raw_midi = np.full(n_frames, np.nan, dtype=np.float64)
        for i in range(n_frames):
            if (
                not np.isnan(f0[i])
                and (voiced_flag[i] or voiced_prob[i] >= preset.voiced_prob_min)
                and rms_norm[i] >= preset.rms_gate_ratio
            ):
                raw_midi[i] = float(librosa.hz_to_midi(f0[i]))

        if np.sum(~np.isnan(raw_midi)) < 4:
            for i in range(n_frames):
                if not np.isnan(f0[i]) and rms_norm[i] >= 0.02:
                    raw_midi[i] = float(librosa.hz_to_midi(f0[i]))

        return _contour_to_melody(
            raw_midi=raw_midi,
            confidence=voiced_prob,
            rms=rms,
            onset_frames=onset_frames,
            frame_dur=self.hop_length / float(sr),
            bpm=bpm,
            source_name=source_name,
            extractor_id=self.extractor_id,
            strategy=strategy,
            preset=preset,
        )


def get_melody_extractor(backend: str = "auto") -> BaseMelodyExtractor:
    """Return the requested melody extractor (defaults to TorchCREPE Neural when available)."""
    if backend == "librosa_pyin":
        return LibrosaPyinExtractor()
    if backend in ("auto", "torchcrepe_neural") and TorchCrepeExtractor.is_available():
        return TorchCrepeExtractor(model_capacity="tiny")
    return LibrosaPyinExtractor()

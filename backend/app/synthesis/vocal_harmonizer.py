"""VocalHarmonizerSynthesizer: Formant-Preserving Real-Voice Harmonizer (Phase 3 Route A).

How it works (same core DSP architecture as studio vocal harmonizers like Antares / Nectar):
- Given the actual singer's separated vocal audio (`vocal_stem.wav`), the extracted Lead
  `NoteEvent`s, and a generated Harmony `VoiceTrack`:
  1. For Lead: returns the original real singing voice directly (100% authentic!).
  2. For Harmony 1..N: slices the real singing voice at each note's time window, computes
     the exact semitone shift `delta = harmony_pitch - lead_pitch`, applies high-quality
     phase-vocoder pitch shifting (`librosa.effects.pitch_shift`), and restores the singer's
     ORIGINAL vocal-tract spectral envelope via cepstral liftering (formant preservation —
     no chipmunk/monster artifacts!), with smooth Hann crossfades between segments and
     subtle humanization offset so harmonies blend naturally behind the lead!
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import numpy as np

from app.models.melody import NoteEvent, VoiceTrack
from app.synthesis.base import BaseSynthesizer


def _cepstral_envelope(mag: np.ndarray, n_fft: int, lifter_order: int = 52) -> np.ndarray:
    """Compute accurate vocal-tract spectral envelope per frame via tapered cepstral liftering.

    At 44.1 kHz, quefrency bins 1..52 (~0..1.18 ms) capture narrow female & male
    F1/F2/F3/F4 vocal-tract formants cleanly while excluding F0 pitch harmonics
    (which sit at bins >= 73 for <= 600 Hz singing).
    """
    log_mag = np.log(mag + 1e-6)
    cep = np.fft.irfft(log_mag, n=n_fft, axis=0)
    lifter = np.zeros(n_fft, dtype=np.float64)
    taper_start = max(1, lifter_order - 10)
    lifter[0] = 1.0
    lifter[1:taper_start] = 1.0
    taper = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, lifter_order - taper_start)))
    lifter[taper_start:lifter_order] = taper
    lifter[n_fft - taper_start + 1 :] = 1.0
    lifter[n_fft - lifter_order + 1 : n_fft - taper_start + 1] = taper[::-1]
    smooth_log = np.fft.rfft(cep * lifter[:, None], axis=0).real
    return np.exp(smooth_log)


def formant_preserving_pitch_shift(
    segment: np.ndarray,
    sr: int,
    n_steps: float,
    n_fft: int = 2048,
) -> np.ndarray:
    """Shift pitch by `n_steps` semitones while accurately preserving original vocal formants."""
    if abs(n_steps) < 0.05 or len(segment) < n_fft:
        return segment.astype(np.float32)

    shifted = librosa.effects.pitch_shift(
        segment.astype(np.float32),
        sr=sr,
        n_steps=float(n_steps),
        bins_per_octave=12,
        n_fft=n_fft,
    )
    if len(shifted) != len(segment):
        if len(shifted) < len(segment):
            shifted = np.pad(shifted, (0, len(segment) - len(shifted)))
        else:
            shifted = shifted[: len(segment)]

    hop = n_fft // 4
    S_orig = librosa.stft(segment.astype(np.float32), n_fft=n_fft, hop_length=hop)
    S_shft = librosa.stft(shifted.astype(np.float32), n_fft=n_fft, hop_length=hop)

    min_frames = min(S_orig.shape[1], S_shft.shape[1])
    S_orig = S_orig[:, :min_frames]
    S_shft = S_shft[:, :min_frames]

    # Scale lifter order proportionally with sample rate (~1.2 ms cutoff)
    lifter_order = max(24, int(round(sr * 0.0012)))
    env_orig = _cepstral_envelope(np.abs(S_orig), n_fft=n_fft, lifter_order=lifter_order)
    env_shft = _cepstral_envelope(np.abs(S_shft), n_fft=n_fft, lifter_order=lifter_order)

    # Restore original female/male vocal-tract formant peaks cleanly
    ratio = np.clip(env_orig / (env_shft + 1e-6), 0.20, 4.5)
    S_corrected = S_shft * ratio
    out = librosa.istft(S_corrected, hop_length=hop, length=len(segment))
    return out.astype(np.float32)


def _lead_pitch_at_time(lead_notes: list[NoteEvent], t_mid: float) -> Optional[int]:
    """Find the lead note pitch active around t_mid."""
    best_pitch: Optional[int] = None
    best_dist = 1e9
    for n in lead_notes:
        if n.start_time <= t_mid <= n.end_time:
            return n.pitch
        dist = min(abs(t_mid - n.start_time), abs(t_mid - n.end_time))
        if dist < best_dist and dist < 0.35:
            best_dist = dist
            best_pitch = n.pitch
    return best_pitch


class VocalHarmonizerSynthesizer(BaseSynthesizer):
    """Sings harmony tracks in the original singer's real voice via formant-preserving pitch shift."""

    engine_id = "real_vocal_harmonizer"
    engine_label = "Real Voice Harmonizer (Formant-Preserving Vocal)"
    is_personalized_voice = True

    def __init__(
        self,
        vocal_wav_path: Path,
        lead_notes: list[NoteEvent],
        sample_rate: int = 44100,
    ) -> None:
        self.vocal_wav_path = Path(vocal_wav_path)
        self.lead_notes = lead_notes
        self.sample_rate = sample_rate
        y, _ = librosa.load(str(self.vocal_wav_path), sr=self.sample_rate, mono=True)
        self._source_vocal = y.astype(np.float32)

    def synthesize_array(
        self,
        track: VoiceTrack,
        total_duration_sec: Optional[float] = None,
    ) -> np.ndarray:
        src = self._source_vocal
        min_dur = len(src) / float(self.sample_rate)
        final_dur = max(min_dur, total_duration_sec or min_dur)
        n_total = int(round(final_dur * self.sample_rate))

        # Lead track: return the singer's real vocal audio directly!
        if track.role == "lead":
            out = np.zeros(n_total, dtype=np.float32)
            copy_len = min(n_total, len(src))
            out[:copy_len] = src[:copy_len]
            peak = float(np.max(np.abs(out)))
            if peak > 0.92:
                out *= 0.92 / peak
            return out

        # Harmony track: formant-preserving pitch-shift of the singer's real voice per note
        buf = np.zeros(n_total, dtype=np.float64)
        pad_sec = 0.04  # 40 ms overlap padding for seamless crossfades
        pad_n = int(round(pad_sec * self.sample_rate))

        # Subtle micro-timing humanization (10-18 ms) so harmonies don't phase-cancel the lead
        voice_offset_ms = 12 if "1" in track.name else 20
        offset_n = int(round((voice_offset_ms / 1000.0) * self.sample_rate))

        for note in track.notes:
            t_mid = note.start_time + note.duration * 0.5
            lead_p = _lead_pitch_at_time(self.lead_notes, t_mid)
            if lead_p is None:
                continue

            delta_st = max(-12, min(12, note.pitch - lead_p))

            raw_s = max(0, int(round(note.start_time * self.sample_rate)) - pad_n)
            raw_e = min(len(src), int(round(note.end_time * self.sample_rate)) + pad_n)
            if raw_e - raw_s < 512:
                continue

            seg = src[raw_s:raw_e]
            shifted = formant_preserving_pitch_shift(seg, sr=self.sample_rate, n_steps=float(delta_st))

            # Smooth raised-cosine fade-in / fade-out at boundaries to eliminate clicks
            fade_n = min(pad_n, len(shifted) // 3)
            if fade_n > 1:
                win = np.ones(len(shifted), dtype=np.float64)
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
                win[:fade_n] = ramp
                win[-fade_n:] = ramp[::-1]
                shifted = shifted * win

            dst_s = min(n_total, raw_s + offset_n)
            dst_e = min(n_total, dst_s + len(shifted))
            if dst_e > dst_s:
                buf[dst_s:dst_e] += shifted[: dst_e - dst_s] * 0.85

        peak = float(np.max(np.abs(buf)))
        if peak > 0.90:
            buf *= 0.90 / peak
        return buf.astype(np.float32)

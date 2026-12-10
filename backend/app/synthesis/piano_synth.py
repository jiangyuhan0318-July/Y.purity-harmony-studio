"""PianoSynthesizer: Clean pure-Python acoustic/electric-piano DSP synthesizer.

Why Piano first (v1):
- Zero external native binaries (no FluidSynth DLL required on Windows).
- Clear pitch center, natural attack & decay, and crisp harmonic overtones make
  it ideal for evaluating chord consonance, voice leading, and harmony quality.
- Distinct timbre brightness between Lead (brighter concert piano) and Harmonies
  (warmer soft piano) makes multi-part listening effortless.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from app.models.melody import VoiceTrack
from app.synthesis.base import BaseSynthesizer


def midi_to_hz(midi_pitch: int) -> float:
    """Convert MIDI note number to fundamental frequency in Hz (A4 = 440 Hz)."""
    return 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))


class PianoSynthesizer(BaseSynthesizer):
    """Pure-NumPy additive harmonic piano synthesizer with velocity-sensitive envelope."""

    engine_id = "piano_dsp"
    engine_label = "Acoustic Piano (DSP Preview)"
    is_personalized_voice = False

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate

    def _render_note(
        self,
        pitch: int,
        duration_sec: float,
        velocity: int,
        is_lead: bool,
    ) -> np.ndarray:
        """Synthesize a single piano-like note with natural overtone decay."""
        release_sec = 0.22
        total_sec = max(0.04, duration_sec) + release_sec
        n_samples = int(round(total_sec * self.sample_rate))
        t = np.arange(n_samples, dtype=np.float64) / self.sample_rate

        f0 = midi_to_hz(pitch)
        vel_gain = 0.25 + 0.75 * (max(1, min(127, velocity)) / 127.0)

        # Harmonic amplitudes & decay rates (higher harmonics decay faster like real piano strings)
        if is_lead:
            harmonics = [
                (1, 1.00, 1.4),
                (2, 0.48, 2.2),
                (3, 0.24, 3.3),
                (4, 0.13, 4.8),
                (5, 0.06, 6.5),
                (6, 0.03, 8.5),
            ]
        else:
            # Slightly warmer/softer tone for backing harmony tracks
            harmonics = [
                (1, 1.00, 1.2),
                (2, 0.34, 2.4),
                (3, 0.15, 3.8),
                (4, 0.07, 5.5),
                (5, 0.03, 7.2),
            ]

        nyquist = self.sample_rate * 0.45
        sig = np.zeros(n_samples, dtype=np.float64)
        for mult, amp, decay in harmonics:
            freq = f0 * mult
            if freq >= nyquist:
                break
            # Tiny string inharmonicity for realistic piano shimmer
            inharmonic_freq = freq * (1.0 + 0.00018 * (mult * mult - 1))
            sig += amp * np.exp(-decay * t) * np.sin(2.0 * np.pi * inharmonic_freq * t)

        # Crisp hammer attack (6 ms) + smooth release after note_off
        attack_samples = max(1, int(0.006 * self.sample_rate))
        env = np.ones(n_samples, dtype=np.float64)
        env[:attack_samples] = np.linspace(0.0, 1.0, attack_samples)

        note_off_idx = min(n_samples, int(round(duration_sec * self.sample_rate)))
        if note_off_idx < n_samples:
            rel_len = n_samples - note_off_idx
            env[note_off_idx:] = np.linspace(1.0, 0.0, rel_len) ** 1.8

        out = sig * env * vel_gain * 0.28
        return out

    def synthesize_array(
        self,
        track: VoiceTrack,
        total_duration_sec: Optional[float] = None,
    ) -> np.ndarray:
        """Render all notes in a VoiceTrack onto a fixed-length sample-accurate buffer."""
        if not track.notes:
            length = max(1, int(round((total_duration_sec or 1.0) * self.sample_rate)))
            return np.zeros(length, dtype=np.float32)

        tail_sec = 0.4
        min_dur = max(n.end_time for n in track.notes) + tail_sec
        final_dur = max(min_dur, total_duration_sec or min_dur)
        n_total = int(round(final_dur * self.sample_rate))
        buf = np.zeros(n_total, dtype=np.float64)

        is_lead = track.role == "lead"
        for note in track.notes:
            start_idx = max(0, int(round(note.start_time * self.sample_rate)))
            if start_idx >= n_total:
                continue
            wave = self._render_note(
                pitch=note.pitch,
                duration_sec=note.duration,
                velocity=note.velocity,
                is_lead=is_lead,
            )
            end_idx = min(n_total, start_idx + len(wave))
            buf[start_idx:end_idx] += wave[: end_idx - start_idx]

        peak = float(np.max(np.abs(buf)))
        if peak > 0.92:
            buf *= 0.92 / peak
        return buf.astype(np.float32)

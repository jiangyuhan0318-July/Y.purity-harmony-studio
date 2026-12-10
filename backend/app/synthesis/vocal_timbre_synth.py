"""VocalTimbreSynthesizer: DSP Singing Guide Vocal + Reference Spectral-Envelope Matching.

Honesty & Engineering Note:
- Uses a Rosenberg-style glottal pulse source + delayed singing vibrato + breath
  aspiration + vocal-tract formant resonators ("Ah" / "Oo" backing choir vowels).
- When a user Voice Profile reference WAV is provided, extracts the singer's average
  cepstral spectral envelope (vocal tract timbre) and shapes the synthesized vocal
  spectrum to match it.
- Explicitly labeled as `DSP Vocal Synth + Reference Timbre Matching` (is_personalized_voice=False
  for deep-learning SVS/SVC), providing a zero-training CPU-friendly Route A preview
  while adhering strictly to BaseSynthesizer so neural SVS/SVC (e.g., Seed-VC / DiffSinger)
  can drop in later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from app.models.melody import VoiceTrack
from app.synthesis.base import BaseSynthesizer
from app.synthesis.piano_synth import midi_to_hz

# Standard warm backing-vocal vowel formants: (freq_hz, bandwidth_hz, gain)
VOWEL_FORMANTS: dict[str, list[tuple[float, float, float]]] = {
    "ah": [(700.0, 90.0, 1.0), (1150.0, 110.0, 0.72), (2550.0, 160.0, 0.28), (3400.0, 220.0, 0.12)],
    "oo": [(340.0, 70.0, 1.0), (780.0, 95.0, 0.55), (2350.0, 160.0, 0.16), (3300.0, 220.0, 0.08)],
}


def extract_reference_spectral_envelope(
    ref_wav: Path,
    n_fft: int = 1024,
    sr: int = 44100,
    lifter_order: int = 28,
) -> np.ndarray:
    """Extract the average smooth vocal-tract spectral envelope from a reference voice WAV."""
    y, _ = librosa.load(str(ref_wav), sr=sr, mono=True, duration=15.0)
    if len(y) < n_fft:
        return np.ones(n_fft // 2 + 1, dtype=np.float64)

    # Keep only active voiced frames (top 60% RMS)
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=n_fft // 4)) + 1e-6
    frame_energy = np.mean(stft, axis=0)
    thresh = float(np.percentile(frame_energy, 40))
    active = stft[:, frame_energy >= thresh]
    if active.shape[1] == 0:
        active = stft

    log_mag = np.log(np.mean(active, axis=1))
    # Cepstral liftering: keep low-quefrency vocal-tract envelope, remove pitch harmonics
    cepstrum = np.fft.irfft(log_mag, n=n_fft)
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[0] = 1.0
    lifter[1:lifter_order] = 1.0
    lifter[n_fft - lifter_order + 1 :] = 1.0
    smooth_log = np.fft.rfft(cepstrum * lifter).real
    env = np.exp(smooth_log)
    # Normalize mean gain to 1.0
    return env / (float(np.mean(env)) + 1e-8)


def apply_spectral_envelope_transfer(
    audio: np.ndarray,
    ref_env: np.ndarray,
    n_fft: int = 1024,
    strength: float = 0.65,
) -> np.ndarray:
    """Shape synthesized vocal audio toward the reference singer's spectral envelope."""
    if len(audio) < n_fft:
        return audio

    S = librosa.stft(audio.astype(np.float32), n_fft=n_fft, hop_length=n_fft // 4)
    mag = np.abs(S) + 1e-6
    src_mean = np.mean(mag, axis=1)
    src_env = src_mean / (float(np.mean(src_mean)) + 1e-8)

    ratio = (ref_env / (src_env + 1e-6)) ** strength
    ratio = np.clip(ratio, 0.35, 2.8)
    S_shaped = S * ratio[:, None]
    out = librosa.istft(S_shaped, hop_length=n_fft // 4, length=len(audio))
    return out.astype(np.float32)


class VocalTimbreSynthesizer(BaseSynthesizer):
    """Formant singing synthesizer with optional Voice Profile spectral-envelope matching."""

    engine_id = "vocal_timbre_dsp"
    engine_label = "Vocal Choir Guide Synth (DSP + Timbre Match)"
    is_personalized_voice = False

    def __init__(
        self,
        sample_rate: int = 44100,
        reference_wav: Optional[Path] = None,
        profile_name: Optional[str] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.reference_wav = reference_wav
        self._ref_env: Optional[np.ndarray] = None
        if reference_wav and Path(reference_wav).is_file():
            self._ref_env = extract_reference_spectral_envelope(
                Path(reference_wav), sr=self.sample_rate
            )
            self.engine_label = (
                f"Vocal Synth + Timbre Match ({profile_name or Path(reference_wav).stem} · DSP)"
            )

    def _glottal_source(self, f0_curve: np.ndarray, n_samples: int) -> np.ndarray:
        """Generate rich band-limited glottal pulse train + subtle breath aspiration."""
        phase = np.cumsum(2.0 * np.pi * f0_curve / self.sample_rate)
        sig = np.zeros(n_samples, dtype=np.float64)
        nyquist = self.sample_rate * 0.42
        max_f0 = float(np.max(f0_curve))
        max_harm = min(22, max(4, int(nyquist / max(50.0, max_f0))))

        # Rosenberg-like spectral tilt (~ -12 dB/octave)
        for k in range(1, max_harm + 1):
            amp = 1.0 / (k ** 1.35)
            sig += amp * np.sin(k * phase)

        # Gentle breathiness (filtered white noise)
        rng = np.random.default_rng(42)
        noise = rng.standard_normal(n_samples) * 0.035
        sos_bp = butter(2, [900.0, 4200.0], btype="bandpass", fs=self.sample_rate, output="sos")
        breath = sosfilt(sos_bp, noise)
        return sig + breath

    def _apply_formants(self, source: np.ndarray, vowel: str) -> np.ndarray:
        """Pass glottal source through parallel vocal-tract formant resonators."""
        formants = VOWEL_FORMANTS.get(vowel, VOWEL_FORMANTS["ah"])
        out = np.zeros_like(source, dtype=np.float64)
        for freq, bw, gain in formants:
            lo = max(40.0, freq - bw * 0.65)
            hi = min(self.sample_rate * 0.45, freq + bw * 0.65)
            if lo >= hi:
                continue
            sos = butter(2, [lo, hi], btype="bandpass", fs=self.sample_rate, output="sos")
            out += gain * sosfilt(sos, source)
        return out

    def _render_vocal_note(
        self,
        pitch: int,
        duration_sec: float,
        velocity: int,
        is_lead: bool,
    ) -> np.ndarray:
        release_sec = 0.16
        total_sec = max(0.06, duration_sec) + release_sec
        n_samples = int(round(total_sec * self.sample_rate))
        t = np.arange(n_samples, dtype=np.float64) / self.sample_rate

        f0 = midi_to_hz(pitch)
        # Natural delayed singing vibrato (kicks in after 0.20s on sustained notes)
        vib_onset = np.clip((t - 0.18) / 0.25, 0.0, 1.0)
        vib_depth = 0.012 if is_lead else 0.008  # ~20 cents lead, ~14 cents backing
        f0_curve = f0 * (1.0 + vib_depth * vib_onset * np.sin(2.0 * np.pi * 5.2 * t))

        source = self._glottal_source(f0_curve, n_samples)
        vowel = "ah" if is_lead else "oo"
        shaped = self._apply_formants(source, vowel=vowel)

        # Smooth vocal attack (45 ms) & breath release
        attack_n = max(1, int(0.045 * self.sample_rate))
        env = np.ones(n_samples, dtype=np.float64)
        env[:attack_n] = np.linspace(0.0, 1.0, attack_n) ** 1.3

        off_idx = min(n_samples, int(round(duration_sec * self.sample_rate)))
        if off_idx < n_samples:
            rel_n = n_samples - off_idx
            env[off_idx:] = np.linspace(1.0, 0.0, rel_n) ** 1.6

        vel_gain = 0.30 + 0.70 * (max(1, min(127, velocity)) / 127.0)
        return shaped * env * vel_gain * 0.45

    def synthesize_array(
        self,
        track: VoiceTrack,
        total_duration_sec: Optional[float] = None,
    ) -> np.ndarray:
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
            wave = self._render_vocal_note(
                pitch=note.pitch,
                duration_sec=note.duration,
                velocity=note.velocity,
                is_lead=is_lead,
            )
            end_idx = min(n_total, start_idx + len(wave))
            buf[start_idx:end_idx] += wave[: end_idx - start_idx]

        # Apply user Voice Profile spectral-envelope timbre shaping if available
        if self._ref_env is not None and float(np.max(np.abs(buf))) > 1e-4:
            buf = apply_spectral_envelope_transfer(
                buf.astype(np.float32), self._ref_env, strength=0.65
            ).astype(np.float64)

        peak = float(np.max(np.abs(buf)))
        if peak > 0.90:
            buf *= 0.90 / peak
        return buf.astype(np.float32)

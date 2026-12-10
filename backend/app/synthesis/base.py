"""Abstract BaseSynthesizer interface for decoupled audio rendering.

Design goal:
- v1 (Phase 2) uses PianoSynthesizer (pure-Python DSP) or optional SoundFontSynthesizer
  so users can accurately audition intervals, voice leading, and chord consonance.
- Future Phase 3/4 Singing Voice Synthesis (SVS) / Singing Voice Conversion (SVC)
  models will implement this exact interface without touching Harmony Engine or UI.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import soundfile as sf

from app.models.melody import VoiceTrack


class BaseSynthesizer(ABC):
    """Abstract interface for rendering VoiceTrack(s) into synchronized WAV audio."""

    sample_rate: int = 44100
    engine_id: str = "base"
    engine_label: str = "Base Synthesizer"
    is_personalized_voice: bool = False

    @abstractmethod
    def synthesize_array(
        self,
        track: VoiceTrack,
        total_duration_sec: Optional[float] = None,
    ) -> np.ndarray:
        """Render a single VoiceTrack into a float32 mono waveform in [-1.0, 1.0].

        Args:
            track: Monophonic VoiceTrack to render.
            total_duration_sec: Fixed output duration in seconds so all tracks in a
                song share identical sample length for sample-accurate playback sync.
        """

    def render_track_wav(
        self,
        track: VoiceTrack,
        output_path: str | Path,
        total_duration_sec: Optional[float] = None,
    ) -> Path:
        """Render one track to a 16-bit PCM WAV file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        audio = self.synthesize_array(track, total_duration_sec=total_duration_sec)
        sf.write(str(out), audio, self.sample_rate, subtype="PCM_16")
        return out

    def render_mix_wav(
        self,
        tracks: Sequence[VoiceTrack],
        output_path: str | Path,
        volumes: Optional[Sequence[float]] = None,
        mutes: Optional[Sequence[bool]] = None,
        total_duration_sec: Optional[float] = None,
    ) -> Path:
        """Render and mix multiple tracks into one synchronized stereo/mono WAV file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if not tracks:
            sf.write(str(out), np.zeros(self.sample_rate, dtype=np.float32), self.sample_rate, subtype="PCM_16")
            return out

        if total_duration_sec is None:
            total_duration_sec = max(
                (max((n.end_time for n in tr.notes), default=0.0) for tr in tracks),
                default=1.0,
            ) + 0.6

        n_samples = max(1, int(round(total_duration_sec * self.sample_rate)))
        mix = np.zeros(n_samples, dtype=np.float64)

        for idx, tr in enumerate(tracks):
            if mutes and idx < len(mutes) and mutes[idx]:
                continue
            vol = volumes[idx] if (volumes and idx < len(volumes)) else (1.0 if tr.role == "lead" else 0.78)
            if vol <= 0.0:
                continue
            wave = self.synthesize_array(tr, total_duration_sec=total_duration_sec)
            length = min(n_samples, len(wave))
            mix[:length] += wave[:length].astype(np.float64) * float(vol)

        # Gentle soft-clip / peak normalization to prevent digital clipping
        peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
        if peak > 0.92:
            mix = mix * (0.92 / peak)

        sf.write(str(out), mix.astype(np.float32), self.sample_rate, subtype="PCM_16")
        return out

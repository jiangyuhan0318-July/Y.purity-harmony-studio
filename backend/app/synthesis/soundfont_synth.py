"""Optional SoundFontSynthesizer adapter for FluidSynth + .sf2 SoundFonts.

If the user installs the `fluidsynth` binary and supplies a `.sf2` SoundFont,
this adapter renders tracks through FluidSynth while adhering to BaseSynthesizer.
Otherwise, the system cleanly falls back to PianoSynthesizer.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from app.harmony.midi_exporter import export_single_track_midi
from app.models.melody import MelodyData, VoiceTrack
from app.synthesis.base import BaseSynthesizer


class SoundFontSynthesizer(BaseSynthesizer):
    """FluidSynth CLI wrapper implementing BaseSynthesizer (optional backend)."""

    engine_id = "soundfont_fluidsynth"
    engine_label = "SoundFont (FluidSynth)"
    is_personalized_voice = False

    def __init__(self, soundfont_path: str | Path, sample_rate: int = 44100) -> None:
        self.soundfont_path = Path(soundfont_path)
        self.sample_rate = sample_rate
        if not self.is_available(self.soundfont_path):
            raise RuntimeError(
                "FluidSynth binary or SoundFont (.sf2) file not found. "
                "Use PianoSynthesizer or install FluidSynth + a .sf2 file."
            )

    @staticmethod
    def is_available(soundfont_path: Optional[str | Path] = None) -> bool:
        has_bin = shutil.which("fluidsynth") is not None
        if soundfont_path is None:
            return has_bin
        return has_bin and Path(soundfont_path).is_file()

    def synthesize_array(
        self,
        track: VoiceTrack,
        total_duration_sec: Optional[float] = None,
    ) -> np.ndarray:
        melody_stub = MelodyData(notes=track.notes)
        with tempfile.TemporaryDirectory() as tmp:
            mid_path = Path(tmp) / "track.mid"
            wav_path = Path(tmp) / "track.wav"
            export_single_track_midi(track, melody_stub, mid_path)
            cmd = [
                "fluidsynth",
                "-ni",
                "-F",
                str(wav_path),
                "-r",
                str(self.sample_rate),
                str(self.soundfont_path),
                str(mid_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            data, _ = sf.read(str(wav_path), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)

        if total_duration_sec is not None:
            target_len = int(round(total_duration_sec * self.sample_rate))
            if len(data) < target_len:
                data = np.pad(data, (0, target_len - len(data)))
            else:
                data = data[:target_len]
        return data.astype(np.float32)

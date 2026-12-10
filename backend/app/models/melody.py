"""Unified Melody Representation shared across MIDI and future Audio-to-MIDI inputs.

All downstream modules (Music Analyzer, Joint Multi-Voice Harmony Generator,
MIDI Exporter, and Audio Synthesizer) consume these canonical structures so
symbolic MIDI and future WAV/MP3 pitch-extracted inputs work identically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class NoteEvent:
    """Canonical representation of a single musical note."""

    pitch: int              # MIDI note number (0-127, e.g., 60 = C4)
    start_time: float       # Start time in seconds (tempo-map accurate)
    duration: float         # Duration in seconds (> 0)
    velocity: int = 80      # MIDI velocity (1-127)
    start_beat: float = 0.0 # Metric position in quarter-note beats
    duration_beats: float = 1.0  # Length in quarter-note beats

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration

    @property
    def end_beat(self) -> float:
        return self.start_beat + self.duration_beats


@dataclass(frozen=True)
class TempoEvent:
    """Tempo change event anchored in both ticks and seconds."""

    tick: int
    time_sec: float
    tempo_us_per_beat: int  # Microseconds per quarter note (default 500000 = 120 BPM)

    @property
    def bpm(self) -> float:
        return 60_000_000.0 / self.tempo_us_per_beat


@dataclass(frozen=True)
class TimeSignatureEvent:
    """Meter change event."""

    tick: int
    beat: float
    numerator: int = 4
    denominator: int = 4


@dataclass(frozen=True)
class ChordEvent:
    """Harmonic chord segment aligned to beats and seconds."""

    symbol: str                     # e.g., "C", "Am", "G7", "Fmaj7"
    root_pc: int                    # Pitch class 0-11 (C=0, C#=1, ..., B=11)
    quality: str                    # e.g., "major", "minor", "dominant7", "diminished"
    chord_pcs: tuple[int, ...]      # Ordered chord pitch classes (root, 3rd, 5th, [7th...])
    start_beat: float
    end_beat: float
    start_time: float
    end_time: float
    bar_index: int
    confidence: float = 1.0
    alternatives: tuple[str, ...] = ()
    source: str = "auto"            # "auto", "manual", or "override"


@dataclass
class VoiceTrack:
    """A single monophonic vocal/instrumental part (Lead or Harmony N)."""

    name: str                       # e.g., "Lead", "Harmony 1", "Harmony 2"
    role: str                       # "lead" or "harmony"
    notes: list[NoteEvent]
    min_pitch: int = 48
    max_pitch: int = 84
    midi_program: int = 0           # General MIDI program (0 = Acoustic Grand Piano)


@dataclass
class MelodyData:
    """Unified Melody Representation independent of input source (MIDI or Audio)."""

    notes: list[NoteEvent]
    tempo_map: list[TempoEvent] = field(
        default_factory=lambda: [TempoEvent(tick=0, time_sec=0.0, tempo_us_per_beat=500_000)]
    )
    time_signatures: list[TimeSignatureEvent] = field(
        default_factory=lambda: [TimeSignatureEvent(tick=0, beat=0.0, numerator=4, denominator=4)]
    )
    ticks_per_beat: int = 480
    source_type: str = "midi"       # "midi" or "audio"
    source_name: str = "untitled"

    @property
    def total_duration_sec(self) -> float:
        if not self.notes:
            return 0.0
        return max(n.end_time for n in self.notes)

    @property
    def total_beats(self) -> float:
        if not self.notes:
            return 0.0
        return max(n.end_beat for n in self.notes)

    @property
    def primary_bpm(self) -> float:
        return self.tempo_map[0].bpm if self.tempo_map else 120.0

    @property
    def primary_time_signature(self) -> tuple[int, int]:
        if not self.time_signatures:
            return (4, 4)
        ts = self.time_signatures[0]
        return (ts.numerator, ts.denominator)

    @property
    def pitch_range(self) -> tuple[int, int]:
        if not self.notes:
            return (0, 0)
        pitches = [n.pitch for n in self.notes]
        return (min(pitches), max(pitches))

    def beat_to_sec(self, beat: float) -> float:
        """Convert a quarter-note beat position to seconds using the full tempo map."""
        if not self.tempo_map:
            return beat * 0.5
        target_tick = beat * self.ticks_per_beat
        return tick_to_seconds(target_tick, self.tempo_map, self.ticks_per_beat)


def tick_to_seconds(
    tick: float,
    tempo_map: list[TempoEvent],
    ticks_per_beat: int,
) -> float:
    """Integrate tick position to exact wall-clock seconds across tempo changes."""
    if not tempo_map:
        return (tick / ticks_per_beat) * 0.5

    active = tempo_map[0]
    for ev in tempo_map:
        if ev.tick <= tick:
            active = ev
        else:
            break

    delta_ticks = tick - active.tick
    sec_per_tick = (active.tempo_us_per_beat / 1_000_000.0) / ticks_per_beat
    return active.time_sec + delta_ticks * sec_per_tick

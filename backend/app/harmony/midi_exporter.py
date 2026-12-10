"""MIDI Exporter for individual voice tracks and merged multi-track MIDI files.

Preserves the exact tempo map and time signatures from MelodyData so exported
MIDI files stay 100% time-aligned with the original input melody.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import mido

from app.models.melody import MelodyData, TempoEvent, TimeSignatureEvent, VoiceTrack


def _build_meta_track(
    tempo_map: list[TempoEvent],
    time_signatures: list[TimeSignatureEvent],
) -> mido.MidiTrack:
    """Create a conductor/meta track holding tempo changes and time signatures."""
    events: list[tuple[int, mido.MetaMessage]] = []
    for ts in time_signatures:
        events.append(
            (
                ts.tick,
                mido.MetaMessage(
                    "time_signature",
                    numerator=ts.numerator,
                    denominator=ts.denominator,
                    time=0,
                ),
            )
        )
    for t in tempo_map:
        events.append((t.tick, mido.MetaMessage("set_tempo", tempo=t.tempo_us_per_beat, time=0)))

    events.sort(key=lambda x: x[0])
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Tempo & Meter", time=0))

    prev_tick = 0
    for tick, msg in events:
        delta = max(0, tick - prev_tick)
        track.append(msg.copy(time=delta))
        prev_tick = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def _build_voice_track(
    voice: VoiceTrack,
    ticks_per_beat: int,
    channel: int,
) -> mido.MidiTrack:
    """Convert a VoiceTrack into a MIDI track with note_on / note_off events."""
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=voice.name, time=0))
    track.append(mido.Message("program_change", program=voice.midi_program, channel=channel, time=0))

    raw_events: list[tuple[int, int, mido.Message]] = []
    for note in voice.notes:
        start_tick = max(0, int(round(note.start_beat * ticks_per_beat)))
        dur_ticks = max(1, int(round(note.duration_beats * ticks_per_beat)))
        end_tick = start_tick + dur_ticks
        # Sort priority: note_off (0) before note_on (1) at identical ticks
        raw_events.append(
            (
                start_tick,
                1,
                mido.Message("note_on", note=note.pitch, velocity=note.velocity, channel=channel, time=0),
            )
        )
        raw_events.append(
            (
                end_tick,
                0,
                mido.Message("note_off", note=note.pitch, velocity=0, channel=channel, time=0),
            )
        )

    raw_events.sort(key=lambda e: (e[0], e[1]))
    prev_tick = 0
    for tick, _, msg in raw_events:
        delta = max(0, tick - prev_tick)
        track.append(msg.copy(time=delta))
        prev_tick = tick

    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def export_single_track_midi(
    voice: VoiceTrack,
    melody: MelodyData,
    output_path: str | Path,
    channel: int = 0,
) -> Path:
    """Export one VoiceTrack (e.g., Lead or Harmony 1) to a standalone MIDI file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(type=1, ticks_per_beat=melody.ticks_per_beat)
    mid.tracks.append(_build_meta_track(melody.tempo_map, melody.time_signatures))
    mid.tracks.append(_build_voice_track(voice, melody.ticks_per_beat, channel=channel))
    mid.save(str(out))
    return out


def export_merged_midi(
    tracks: Sequence[VoiceTrack],
    melody: MelodyData,
    output_path: str | Path,
) -> Path:
    """Export Lead + all Harmony tracks into one multi-track Type-1 MIDI file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(type=1, ticks_per_beat=melody.ticks_per_beat)
    mid.tracks.append(_build_meta_track(melody.tempo_map, melody.time_signatures))

    for idx, voice in enumerate(tracks):
        # Skip GM percussion channel 9
        channel = idx if idx < 9 else idx + 1
        mid.tracks.append(_build_voice_track(voice, melody.ticks_per_beat, channel=channel))

    mid.save(str(out))
    return out

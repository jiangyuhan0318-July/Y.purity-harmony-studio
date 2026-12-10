"""MIDI Parser converting standard MIDI files into Unified MelodyRepresentation.

Handles:
- Multi-track MIDI files with global tempo maps (set_tempo changes mid-song)
- Time signature meta events
- Velocity-0 note_on events treated as note_off
- Strict validation for empty/corrupted files and polyphonic overlap handling
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import mido

from app.models.melody import (
    MelodyData,
    NoteEvent,
    TempoEvent,
    TimeSignatureEvent,
    tick_to_seconds,
)

DEFAULT_TEMPO_US = 500_000  # 120 BPM


class MidiParseError(ValueError):
    """Raised when a MIDI file is invalid, empty, or violates melody constraints."""


def _build_tempo_map(midi: mido.MidiFile) -> list[TempoEvent]:
    """Collect all set_tempo events across all tracks and compute cumulative seconds."""
    raw_tempos: list[tuple[int, int]] = []
    for track in midi.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                raw_tempos.append((abs_tick, int(msg.tempo)))

    raw_tempos.sort(key=lambda x: x[0])

    # Deduplicate same-tick tempo events (keep last defined at that tick)
    deduped: list[tuple[int, int]] = []
    for tick, tempo in raw_tempos:
        if deduped and deduped[-1][0] == tick:
            deduped[-1] = (tick, tempo)
        else:
            deduped.append((tick, tempo))

    if not deduped or deduped[0][0] > 0:
        deduped.insert(0, (0, DEFAULT_TEMPO_US))

    tempo_map: list[TempoEvent] = []
    cur_sec = 0.0
    prev_tick = 0
    prev_tempo = deduped[0][1]

    for idx, (tick, tempo) in enumerate(deduped):
        if idx > 0:
            delta_ticks = tick - prev_tick
            cur_sec += (delta_ticks / midi.ticks_per_beat) * (prev_tempo / 1_000_000.0)
        tempo_map.append(TempoEvent(tick=tick, time_sec=cur_sec, tempo_us_per_beat=tempo))
        prev_tick = tick
        prev_tempo = tempo

    return tempo_map


def _extract_time_signatures(midi: mido.MidiFile) -> list[TimeSignatureEvent]:
    """Extract time signature meta-events across all tracks."""
    events: list[TimeSignatureEvent] = []
    for track in midi.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "time_signature":
                events.append(
                    TimeSignatureEvent(
                        tick=abs_tick,
                        beat=abs_tick / midi.ticks_per_beat,
                        numerator=int(msg.numerator),
                        denominator=int(msg.denominator),
                    )
                )
    events.sort(key=lambda e: e.tick)
    if not events:
        events.append(TimeSignatureEvent(tick=0, beat=0.0, numerator=4, denominator=4))
    return events


def parse_midi_file(
    source: Union[str, Path, bytes, BinaryIO],
    source_name: str = "uploaded.mid",
    allow_polyphonic_top_line: bool = False,
    overlap_tolerance_sec: float = 0.03,
) -> MelodyData:
    """Parse a MIDI file into a tempo-accurate MelodyData object.

    Args:
        source: File path, raw bytes, or binary stream of a .mid/.midi file.
        source_name: Display name for metadata.
        allow_polyphonic_top_line: If False, raises MidiParseError when simultaneous
            notes overlap beyond `overlap_tolerance_sec`. If True, keeps the highest
            pitch at each onset and trims slight overlaps to enforce monophony.
        overlap_tolerance_sec: Legato overlap tolerance in seconds (default 30 ms).

    Returns:
        Normalized MelodyData ready for analysis and harmony generation.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            source_name = path.name
            midi = mido.MidiFile(path)
        elif isinstance(source, bytes):
            midi = mido.MidiFile(file=io.BytesIO(source))
        else:
            midi = mido.MidiFile(file=source)
    except Exception as exc:
        raise MidiParseError(f"Invalid or corrupted MIDI file: {exc}") from exc

    if midi.ticks_per_beat <= 0:
        raise MidiParseError("MIDI file has invalid ticks_per_beat.")

    tempo_map = _build_tempo_map(midi)
    time_signatures = _extract_time_signatures(midi)

    # Extract raw (start_tick, end_tick, pitch, velocity) across non-drum channels
    raw_notes: list[tuple[int, int, int, int]] = []
    for track in midi.tracks:
        abs_tick = 0
        # Keyed by (channel, pitch) -> stack of (start_tick, velocity)
        active_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for msg in track:
            abs_tick += msg.time
            if msg.is_meta:
                continue
            channel = getattr(msg, "channel", 0)
            if channel == 9:  # Skip General MIDI percussion channel 10 (0-indexed 9)
                continue

            if msg.type == "note_on" and msg.velocity > 0:
                key = (channel, int(msg.note))
                active_notes.setdefault(key, []).append((abs_tick, int(msg.velocity)))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (channel, int(msg.note))
                stack = active_notes.get(key)
                if stack:
                    start_tick, vel = stack.pop(0)
                    if abs_tick > start_tick:
                        raw_notes.append((start_tick, abs_tick, int(msg.note), vel))

        # Close any dangling notes at end of track
        for (channel, pitch), stack in active_notes.items():
            for start_tick, vel in stack:
                if abs_tick > start_tick:
                    raw_notes.append((start_tick, abs_tick, pitch, vel))

    if not raw_notes:
        raise MidiParseError("MIDI file contains no pitched melody notes.")

    # Sort by start_tick ascending, pitch descending (so highest note comes first on ties)
    raw_notes.sort(key=lambda n: (n[0], -n[2]))

    notes: list[NoteEvent] = []
    for start_tick, end_tick, pitch, vel in raw_notes:
        start_sec = tick_to_seconds(start_tick, tempo_map, midi.ticks_per_beat)
        end_sec = tick_to_seconds(end_tick, tempo_map, midi.ticks_per_beat)
        dur_sec = end_sec - start_sec
        if dur_sec <= 1e-4:
            continue

        start_beat = start_tick / midi.ticks_per_beat
        dur_beats = (end_tick - start_tick) / midi.ticks_per_beat

        notes.append(
            NoteEvent(
                pitch=pitch,
                start_time=round(start_sec, 6),
                duration=round(dur_sec, 6),
                velocity=max(1, min(127, vel)),
                start_beat=round(start_beat, 6),
                duration_beats=round(dur_beats, 6),
            )
        )

    if not notes:
        raise MidiParseError("MIDI file has no notes with positive duration.")

    notes = _enforce_monophony(
        notes,
        allow_polyphonic_top_line=allow_polyphonic_top_line,
        overlap_tolerance_sec=overlap_tolerance_sec,
    )

    return MelodyData(
        notes=notes,
        tempo_map=tempo_map,
        time_signatures=time_signatures,
        ticks_per_beat=midi.ticks_per_beat,
        source_type="midi",
        source_name=source_name,
    )


def _enforce_monophony(
    notes: list[NoteEvent],
    allow_polyphonic_top_line: bool,
    overlap_tolerance_sec: float,
) -> list[NoteEvent]:
    """Validate or resolve overlapping notes to ensure a clean monophonic lead."""
    cleaned: list[NoteEvent] = []
    for note in notes:
        if not cleaned:
            cleaned.append(note)
            continue

        prev = cleaned[-1]
        # Simultaneous onset (chord)
        if abs(note.start_time - prev.start_time) <= overlap_tolerance_sec:
            if not allow_polyphonic_top_line:
                raise MidiParseError(
                    "Polyphonic MIDI detected (simultaneous notes). "
                    "Please upload a monophonic lead melody or enable top-line extraction."
                )
            # Keep the higher pitch (since sorted pitch descending, prev is already higher)
            if note.pitch > prev.pitch:
                cleaned[-1] = note
            continue

        # Overlap with previous note
        overlap = prev.end_time - note.start_time
        if overlap > overlap_tolerance_sec:
            if not allow_polyphonic_top_line:
                raise MidiParseError(
                    f"Overlapping notes detected at t={note.start_time:.2f}s "
                    f"(overlap={overlap:.2f}s). Please upload a monophonic melody."
                )
            # Trim previous note to stop at current note's start
            new_dur = max(0.02, note.start_time - prev.start_time)
            new_dur_beats = max(0.01, note.start_beat - prev.start_beat)
            cleaned[-1] = NoteEvent(
                pitch=prev.pitch,
                start_time=prev.start_time,
                duration=round(new_dur, 6),
                velocity=prev.velocity,
                start_beat=prev.start_beat,
                duration_beats=round(new_dur_beats, 6),
            )
        elif overlap > 0:
            # Tiny legato overlap within tolerance -> trim cleanly
            new_dur = max(0.01, note.start_time - prev.start_time)
            new_dur_beats = max(0.01, note.start_beat - prev.start_beat)
            cleaned[-1] = NoteEvent(
                pitch=prev.pitch,
                start_time=prev.start_time,
                duration=round(new_dur, 6),
                velocity=prev.velocity,
                start_beat=prev.start_beat,
                duration_beats=round(new_dur_beats, 6),
            )

        cleaned.append(note)

    return cleaned

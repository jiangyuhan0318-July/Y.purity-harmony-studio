"""Built-in musical test melodies for evaluation and quick Studio auditioning.

Provides the 5 benchmark musical cases:
1. C Major simple stepwise melody
2. A Minor melody (with harmonic-minor leading tone)
3. Pop chord progression excerpt (C - G - Am - F)
4. Melody with large interval leaps (6ths, 7ths, octaves)
5. Multi-style comparison phrase (reused across pop_warm / classical_choral / jazz_rich)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import mido


def create_midi_from_spec(
    notes: Sequence[tuple[int, float, float, int]],
    bpm: float = 110.0,
    tempo_changes: Sequence[tuple[float, float]] | None = None,
    ticks_per_beat: int = 480,
) -> bytes:
    """Create a standard Type-1 MIDI byte payload from (pitch, start_beat, dur_beats, vel)."""
    import io

    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)

    # Track 0: tempo & time signature
    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    tempos = [(0.0, bpm)]
    if tempo_changes:
        tempos.extend(tempo_changes)
    tempos.sort(key=lambda x: x[0])

    prev_tick = 0
    for beat, b_val in tempos:
        tick = int(round(beat * ticks_per_beat))
        delta = max(0, tick - prev_tick)
        meta_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(b_val), time=delta))
        prev_tick = tick
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    # Track 1: melody notes
    note_track = mido.MidiTrack()
    note_track.append(mido.MetaMessage("track_name", name="Lead Melody", time=0))

    raw_events: list[tuple[int, int, mido.Message]] = []
    for pitch, start_beat, dur_beats, vel in notes:
        s_tick = int(round(start_beat * ticks_per_beat))
        e_tick = s_tick + max(1, int(round(dur_beats * ticks_per_beat)))
        raw_events.append((s_tick, 1, mido.Message("note_on", note=pitch, velocity=vel, time=0)))
        raw_events.append((e_tick, 0, mido.Message("note_off", note=pitch, velocity=0, time=0)))

    raw_events.sort(key=lambda e: (e[0], e[1]))
    prev_tick = 0
    for tick, _, msg in raw_events:
        note_track.append(msg.copy(time=max(0, tick - prev_tick)))
        prev_tick = tick
    note_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(note_track)

    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


SAMPLE_MELODIES: dict[str, dict] = {
    "c_major_simple": {
        "title": "C Major Simple Melody",
        "description": "4-bar stepwise C Major phrase ending on tonic cadence.",
        "bpm": 108.0,
        "suggested_chords": ["C", "F", "G", "C"],
        "notes": [
            # Bar 1 (C): C5 D5 E5 G5
            (72, 0.0, 1.0, 92), (74, 1.0, 1.0, 88), (76, 2.0, 1.0, 94), (79, 3.0, 1.0, 90),
            # Bar 2 (F): A5 G5 F5 E5
            (81, 4.0, 1.0, 95), (79, 5.0, 1.0, 88), (77, 6.0, 1.0, 90), (76, 7.0, 1.0, 86),
            # Bar 3 (G): D5 E5 F5 D5
            (74, 8.0, 1.0, 90), (76, 9.0, 1.0, 88), (77, 10.0, 1.0, 92), (74, 11.0, 1.0, 86),
            # Bar 4 (C): E5 D5 C5 (half)
            (76, 12.0, 1.0, 92), (74, 13.0, 1.0, 86), (72, 14.0, 2.0, 96),
        ],
    },
    "a_minor_melody": {
        "title": "A Minor Lyrical Melody",
        "description": "4-bar A minor melody with harmonic minor leading tone (G#).",
        "bpm": 96.0,
        "suggested_chords": ["Am", "Dm", "E7", "Am"],
        "notes": [
            # Bar 1 (Am): A4 C5 E5 C5
            (69, 0.0, 1.0, 90), (72, 1.0, 1.0, 88), (76, 2.0, 1.5, 95), (72, 3.5, 0.5, 84),
            # Bar 2 (Dm): D5 F5 E5 D5
            (74, 4.0, 1.0, 92), (77, 5.0, 1.0, 94), (76, 6.0, 1.0, 88), (74, 7.0, 1.0, 86),
            # Bar 3 (E7): B4 D5 G#4 B4
            (71, 8.0, 1.0, 90), (74, 9.0, 1.0, 92), (68, 10.0, 1.0, 88), (71, 11.0, 1.0, 90),
            # Bar 4 (Am): C5 B4 A4 (half)
            (72, 12.0, 1.0, 92), (71, 13.0, 1.0, 88), (69, 14.0, 2.0, 95),
        ],
    },
    "pop_progression": {
        "title": "Pop Chorus (C - G - Am - F)",
        "description": "Classic 4-bar pop hook over I - V - vi - IV.",
        "bpm": 116.0,
        "suggested_chords": ["C", "G", "Am", "F"],
        "notes": [
            # Bar 1 (C)
            (76, 0.0, 1.0, 94), (76, 1.0, 0.5, 86), (79, 1.5, 1.5, 96), (76, 3.0, 1.0, 88),
            # Bar 2 (G)
            (74, 4.0, 1.5, 92), (71, 5.5, 0.5, 84), (74, 6.0, 1.0, 90), (79, 7.0, 1.0, 95),
            # Bar 3 (Am)
            (76, 8.0, 1.0, 94), (72, 9.0, 1.0, 88), (74, 10.0, 1.0, 90), (76, 11.0, 1.0, 92),
            # Bar 4 (F)
            (77, 12.0, 1.5, 95), (76, 13.5, 0.5, 86), (74, 14.0, 1.0, 88), (72, 15.0, 1.0, 92),
        ],
    },
    "large_leaps": {
        "title": "Large Interval Leaps Melody",
        "description": "Expressive melody with 6th, 7th, and octave leaps to test smooth voice leading.",
        "bpm": 100.0,
        "suggested_chords": ["C", "Am", "F", "G"],
        "notes": [
            # Bar 1 (C): C4 -> C5 -> E4 -> G5-like leap (E5)
            (64, 0.0, 1.0, 90), (76, 1.0, 1.0, 96), (67, 2.0, 1.0, 88), (79, 3.0, 1.0, 95),
            # Bar 2 (Am): A4 -> E5 -> C5 -> A5-drop (A4)
            (69, 4.0, 1.0, 90), (76, 5.0, 1.0, 94), (72, 6.0, 1.0, 88), (69, 7.0, 1.0, 86),
            # Bar 3 (F): F4 -> F5 -> A4 -> C5
            (65, 8.0, 1.0, 90), (77, 9.0, 1.0, 96), (69, 10.0, 1.0, 88), (72, 11.0, 1.0, 92),
            # Bar 4 (G): G4 -> D5 -> B4 -> G5 -> D5
            (67, 12.0, 1.0, 90), (74, 13.0, 1.0, 94), (71, 14.0, 1.0, 90), (74, 15.0, 1.0, 92),
        ],
    },
}


def get_sample_midi_bytes(sample_id: str) -> bytes:
    """Generate MIDI bytes for one of the built-in sample melodies."""
    if sample_id not in SAMPLE_MELODIES:
        raise KeyError(f"Unknown sample_id '{sample_id}'")
    spec = SAMPLE_MELODIES[sample_id]
    return create_midi_from_spec(spec["notes"], bpm=spec["bpm"])


def write_all_sample_midis(output_dir: str | Path) -> dict[str, Path]:
    """Write all built-in sample MIDIs to disk for inspection or manual upload."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for sid in SAMPLE_MELODIES:
        p = out_dir / f"{sid}.mid"
        p.write_bytes(get_sample_midi_bytes(sid))
        paths[sid] = p
    return paths

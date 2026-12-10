"""Unit tests for Step 1: MIDI Parser & Unified Melody Representation."""

from __future__ import annotations

import pytest

from app.analysis.midi_parser import MidiParseError, parse_midi_file
from app.samples import create_midi_from_spec, get_sample_midi_bytes


def test_parse_simple_midi_notes_and_beats() -> None:
    raw = get_sample_midi_bytes("c_major_simple")
    melody = parse_midi_file(raw, source_name="c_major_simple.mid")

    assert len(melody.notes) == 15
    assert melody.notes[0].pitch == 72  # C5
    assert melody.notes[0].start_time == pytest.approx(0.0, abs=1e-4)
    assert melody.notes[-1].pitch == 72
    assert melody.notes[-1].duration_beats == pytest.approx(2.0, abs=1e-3)
    assert melody.primary_bpm == pytest.approx(108.0, abs=0.1)


def test_midi_tempo_change_exact_timing() -> None:
    """Verify start_time and duration accurately integrate mid-song set_tempo events.

    Beats 0..4 at 120 BPM (0.5s/beat -> 2.0s total)
    Beats 4..8 at 60 BPM  (1.0s/beat -> 4.0s total)
    """
    notes = [
        (60, 0.0, 2.0, 90),  # 0.0s .. 1.0s
        (64, 2.0, 2.0, 90),  # 1.0s .. 2.0s
        (67, 4.0, 2.0, 90),  # 2.0s .. 4.0s (at 60 BPM!)
        (72, 6.0, 2.0, 90),  # 4.0s .. 6.0s (at 60 BPM!)
    ]
    raw = create_midi_from_spec(notes, bpm=120.0, tempo_changes=[(4.0, 60.0)])
    melody = parse_midi_file(raw, source_name="tempo_change.mid")

    assert len(melody.tempo_map) == 2
    assert melody.notes[0].start_time == pytest.approx(0.0, abs=1e-3)
    assert melody.notes[0].duration == pytest.approx(1.0, abs=1e-3)
    assert melody.notes[2].start_time == pytest.approx(2.0, abs=1e-3)
    assert melody.notes[2].duration == pytest.approx(2.0, abs=1e-3)
    assert melody.notes[3].start_time == pytest.approx(4.0, abs=1e-3)
    assert melody.notes[3].duration == pytest.approx(2.0, abs=1e-3)
    assert melody.total_duration_sec == pytest.approx(6.0, abs=1e-3)


def test_reject_corrupted_and_polyphonic_midi() -> None:
    with pytest.raises(MidiParseError):
        parse_midi_file(b"not a valid midi file")

    # Simultaneous chord should be rejected in strict monophonic mode
    poly_notes = [
        (60, 0.0, 1.0, 90),
        (64, 0.0, 1.0, 90),
        (67, 0.0, 1.0, 90),
    ]
    poly_bytes = create_midi_from_spec(poly_notes, bpm=120.0)
    with pytest.raises(MidiParseError):
        parse_midi_file(poly_bytes, allow_polyphonic_top_line=False)

    # Top-line extraction should keep highest pitch (G4 = 67)
    extracted = parse_midi_file(poly_bytes, allow_polyphonic_top_line=True)
    assert len(extracted.notes) == 1
    assert extracted.notes[0].pitch == 67

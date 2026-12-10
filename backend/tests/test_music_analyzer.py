"""Unit tests for Step 2: Music Analyzer & 3 Chord Modes."""

from __future__ import annotations

import pytest

from app.analysis.midi_parser import parse_midi_file
from app.analysis.music_analyzer import analyze_melody
from app.samples import get_sample_midi_bytes


def test_detect_c_major_and_auto_chords() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("c_major_simple"))
    analysis = analyze_melody(melody, chord_mode="auto")

    assert analysis.key.tonic_name == "C"
    assert analysis.key.mode == "major"
    assert len(analysis.chords) == 4
    # First and last bars of C major phrase should resolve to C
    assert analysis.chords[0].symbol == "C"
    assert analysis.chords[-1].symbol == "C"
    assert all(len(c.alternatives) >= 2 for c in analysis.chords)


def test_detect_a_minor_key() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("a_minor_melody"))
    analysis = analyze_melody(melody, chord_mode="auto")

    assert analysis.key.tonic_name == "A"
    assert analysis.key.mode == "minor"
    assert analysis.chords[0].symbol == "Am"
    assert analysis.chords[-1].symbol == "Am"


def test_manual_and_suggested_override_chord_modes() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("pop_progression"))

    # Manual mode
    manual = analyze_melody(
        melody,
        chord_mode="manual",
        manual_chords=["C", "G", "Am", "F"],
    )
    assert [c.symbol for c in manual.chords] == ["C", "G", "Am", "F"]
    assert all(c.source == "manual" for c in manual.chords)

    # Suggested + Override mode
    overridden = analyze_melody(
        melody,
        chord_mode="suggested_override",
        chord_overrides={1: "G7", 3: "Fmaj7"},
    )
    assert overridden.chords[1].symbol == "G7"
    assert overridden.chords[1].source == "override"
    assert overridden.chords[3].symbol == "Fmaj7"
    assert overridden.chords[3].source == "override"
    assert overridden.chords[0].source == "auto"

    with pytest.raises(ValueError):
        analyze_melody(melody, chord_mode="manual", manual_chords=[])

"""Step 3 & Evaluation Suite: Musical Quality Tests for Joint Multi-Voice Harmony Generation.

Tests all 5 required musical evaluation cases:
1. C Major simple melody
2. A Minor melody
3. Pop chord progression excerpt (C - G - Am - F)
4. Melody with large interval leaps
5. Multi-style comparison (classical_choral vs pop_warm vs jazz_rich)
"""

from __future__ import annotations

from app.analysis.midi_parser import parse_midi_file
from app.analysis.music_analyzer import analyze_melody
from app.harmony.generator import HarmonyConfig, generate_harmonies
from app.samples import get_sample_midi_bytes


def test_case_1_c_major_simple_musical_quality() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("c_major_simple"))
    analysis = analyze_melody(melody, chord_mode="auto")
    result = generate_harmonies(melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm"))

    q = result.quality
    assert len(result.harmony_tracks) == 2
    assert q.voice_crossing_count == 0
    assert q.out_of_range_count == 0
    assert q.chord_tone_ratio >= 0.90
    assert q.harmony_distinctness_ratio == 1.0
    # Must NOT be a fixed-interval robot (at least 2 distinct interval classes vs lead)
    assert q.interval_variety_count >= 2
    assert q.avg_voice_leading_step <= 4.0


def test_case_2_a_minor_melody_quality() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("a_minor_melody"))
    analysis = analyze_melody(
        melody,
        chord_mode="suggested_override",
        chord_overrides={2: "E7"},  # Harmonic minor dominant
    )
    result = generate_harmonies(melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm"))

    q = result.quality
    assert analysis.key.label == "A minor"
    assert q.voice_crossing_count == 0
    assert q.out_of_range_count == 0
    assert q.chord_tone_ratio >= 0.90
    assert q.harmony_distinctness_ratio == 1.0


def test_case_3_pop_progression_manual_chords() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("pop_progression"))
    analysis = analyze_melody(
        melody,
        key_override="C major",
        chord_mode="manual",
        manual_chords=["C", "G", "Am", "F"],
    )
    result = generate_harmonies(melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm"))

    q = result.quality
    assert q.voice_crossing_count == 0
    assert q.out_of_range_count == 0
    assert q.chord_tone_ratio >= 0.90
    assert q.parallel_fifths_count <= 1
    assert q.parallel_octaves_count == 0


def test_case_4_large_interval_leaps_smooth_voice_leading() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("large_leaps"))
    analysis = analyze_melody(
        melody,
        key_override="C major",
        chord_mode="manual",
        manual_chords=["C", "Am", "F", "G"],
    )
    result = generate_harmonies(melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm"))

    # Lead has huge leaps (avg > 7 semitones); joint DP harmonies should stay much smoother!
    lead_steps = [
        abs(melody.notes[i].pitch - melody.notes[i - 1].pitch)
        for i in range(1, len(melody.notes))
    ]
    lead_avg_leap = sum(lead_steps) / len(lead_steps)

    q = result.quality
    assert lead_avg_leap > 6.0
    assert q.avg_voice_leading_step < lead_avg_leap * 0.65
    assert q.voice_crossing_count == 0
    assert q.out_of_range_count == 0


def test_case_5_multi_style_constraints_and_differences() -> None:
    melody = parse_midi_file(get_sample_midi_bytes("pop_progression"))
    analysis = analyze_melody(
        melody,
        key_override="C major",
        chord_mode="manual",
        manual_chords=["C", "G", "Am", "F"],
    )

    classical = generate_harmonies(
        melody, analysis, HarmonyConfig(num_harmonies=2, style="classical_choral")
    )
    pop = generate_harmonies(
        melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm")
    )
    jazz = generate_harmonies(
        melody, analysis, HarmonyConfig(num_harmonies=2, style="jazz_rich")
    )

    # Classical choral MUST strictly avoid parallel 5ths and parallel octaves
    assert classical.quality.parallel_fifths_count == 0
    assert classical.quality.parallel_octaves_count == 0
    assert classical.quality.voice_crossing_count == 0

    # Styles should produce meaningfully distinct voicings (e.g., jazz vs classical)
    classical_sig = [
        (n.pitch, round(n.start_time, 3))
        for tr in classical.harmony_tracks
        for n in tr.notes
    ]
    jazz_sig = [
        (n.pitch, round(n.start_time, 3))
        for tr in jazz.harmony_tracks
        for n in tr.notes
    ]
    assert classical_sig != jazz_sig

    # Sustained legato tying should reduce note fragmentation compared to 1-to-1 follow-lead
    follow = generate_harmonies(
        melody,
        analysis,
        HarmonyConfig(num_harmonies=2, style="pop_warm", sustain_same_pitch=False),
    )
    assert sum(len(t.notes) for t in pop.harmony_tracks) <= sum(
        len(t.notes) for t in follow.harmony_tracks
    )

    # Verify pop also meets quality invariants
    assert pop.quality.voice_crossing_count == 0
    assert pop.quality.out_of_range_count == 0

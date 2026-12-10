"""Unit tests for Step 4 (MIDI Exporter) and Step 5 (Audio Synthesizer)."""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from app.analysis.midi_parser import parse_midi_file
from app.analysis.music_analyzer import analyze_melody
from app.harmony.generator import HarmonyConfig, generate_harmonies
from app.harmony.midi_exporter import export_merged_midi, export_single_track_midi
from app.samples import get_sample_midi_bytes
from app.synthesis.piano_synth import PianoSynthesizer


def test_midi_export_individual_and_merged(tmp_path: Path) -> None:
    melody = parse_midi_file(get_sample_midi_bytes("pop_progression"))
    analysis = analyze_melody(melody, chord_mode="manual", manual_chords=["C", "G", "Am", "F"])
    res = generate_harmonies(melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm"))

    lead_path = export_single_track_midi(res.lead_track, melody, tmp_path / "lead.mid")
    h1_path = export_single_track_midi(res.harmony_tracks[0], melody, tmp_path / "h1.mid")
    h2_path = export_single_track_midi(res.harmony_tracks[1], melody, tmp_path / "h2.mid")
    merged_path = export_merged_midi([res.lead_track, *res.harmony_tracks], melody, tmp_path / "merged.mid")

    assert lead_path.is_file() and h1_path.is_file() and h2_path.is_file()
    merged = mido.MidiFile(str(merged_path))
    # Track 0 (meta) + Lead + Harmony 1 + Harmony 2 = 4 tracks
    assert len(merged.tracks) == 4


def test_piano_synthesizer_sample_accurate_sync(tmp_path: Path) -> None:
    melody = parse_midi_file(get_sample_midi_bytes("c_major_simple"))
    analysis = analyze_melody(melody, chord_mode="auto")
    res = generate_harmonies(melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm"))

    synth = PianoSynthesizer(sample_rate=22050)
    total_dur = melody.total_duration_sec + 0.5
    all_tracks = [res.lead_track, *res.harmony_tracks]

    wav_lengths = []
    for idx, tr in enumerate(all_tracks):
        out = synth.render_track_wav(tr, tmp_path / f"track_{idx}.wav", total_duration_sec=total_dur)
        data, sr = sf.read(str(out))
        assert sr == 22050
        assert float(np.max(np.abs(data))) > 0.05  # Non-silent
        wav_lengths.append(len(data))

    # All individual tracks must have identical sample count for exact playback sync
    assert len(set(wav_lengths)) == 1

    mix_path = synth.render_mix_wav(
        all_tracks,
        tmp_path / "mix.wav",
        volumes=[1.0, 0.75, 0.75],
        total_duration_sec=total_dur,
    )
    mix_data, sr = sf.read(str(mix_path))
    assert sr == 22050
    assert len(mix_data) == wav_lengths[0]
    assert 0.05 < float(np.max(np.abs(mix_data))) <= 0.95


def test_vocal_timbre_synth_and_real_voice_harmonizer(tmp_path: Path) -> None:
    """Verify Phase 3 Route A engines: VocalTimbreSynthesizer & VocalHarmonizerSynthesizer."""
    from app.synthesis.vocal_harmonizer import VocalHarmonizerSynthesizer
    from app.synthesis.vocal_timbre_synth import VocalTimbreSynthesizer

    melody = parse_midi_file(get_sample_midi_bytes("c_major_simple"))
    analysis = analyze_melody(melody, chord_mode="auto")
    res = generate_harmonies(melody, analysis, HarmonyConfig(num_harmonies=2, style="pop_warm"))

    # 1. Render a reference vocal-like WAV using VocalTimbreSynthesizer
    base_vocal = VocalTimbreSynthesizer(sample_rate=22050)
    ref_wav = base_vocal.render_track_wav(
        res.lead_track,
        tmp_path / "ref_vocal.wav",
        total_duration_sec=melody.total_duration_sec + 0.4,
    )
    ref_data, sr = sf.read(str(ref_wav))
    assert sr == 22050 and float(np.max(np.abs(ref_data))) > 0.05

    # 2. Render Harmony 1 with reference timbre matching
    matched_vocal = VocalTimbreSynthesizer(
        sample_rate=22050, reference_wav=ref_wav, profile_name="Test Singer"
    )
    h1_matched = matched_vocal.render_track_wav(
        res.harmony_tracks[0],
        tmp_path / "h1_matched.wav",
        total_duration_sec=melody.total_duration_sec + 0.4,
    )
    m_data, _ = sf.read(str(h1_matched))
    assert float(np.max(np.abs(m_data))) > 0.05

    # 3. Real Voice Harmonizer (formant-preserving pitch shift on actual vocal stem)
    harmonizer = VocalHarmonizerSynthesizer(
        vocal_wav_path=ref_wav,
        lead_notes=melody.notes,
        sample_rate=22050,
    )
    h1_real = harmonizer.render_track_wav(
        res.harmony_tracks[0],
        tmp_path / "h1_real_voice.wav",
        total_duration_sec=melody.total_duration_sec + 0.4,
    )
    r_data, _ = sf.read(str(h1_real))
    assert float(np.max(np.abs(r_data))) > 0.05
    assert harmonizer.is_personalized_voice is True

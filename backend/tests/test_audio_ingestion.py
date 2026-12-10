"""Contract tests for Milestone 2A: MP3/WAV/MP4 Ingestion -> Unified MelodyData -> Harmony Engine."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.analysis.midi_parser import parse_midi_file
from app.analysis.music_analyzer import analyze_melody
from app.audio_processing.extractor import resolve_ffmpeg_binary
from app.harmony.generator import HarmonyConfig, generate_harmonies
from app.ingestion.input_router import ingest_media_file
from app.main import app
from app.models.melody import VoiceTrack
from app.samples import get_sample_midi_bytes
from app.synthesis.piano_synth import PianoSynthesizer

client = TestClient(app)


def _render_sample_wav(tmp_path: Path, sample_id: str = "c_major_simple") -> Path:
    melody = parse_midi_file(get_sample_midi_bytes(sample_id))
    synth = PianoSynthesizer(sample_rate=44100)
    track = VoiceTrack(name="Lead", role="lead", notes=melody.notes)
    wav_path = tmp_path / f"{sample_id}.wav"
    synth.render_track_wav(track, wav_path, total_duration_sec=melody.total_duration_sec + 0.3)
    return wav_path


def test_wav_to_unified_melody_to_harmony_engine(tmp_path: Path) -> None:
    """Verify WAV audio converts to MelodyData and feeds the unchanged Harmony Engine."""
    wav_path = _render_sample_wav(tmp_path, "c_major_simple")
    outcome = ingest_media_file(
        raw_bytes=wav_path.read_bytes(),
        filename="c_major_simple.wav",
        work_dir=tmp_path / "job_wav",
        audio_mode="dry_vocal",
    )

    assert outcome.melody.source_type == "audio"
    assert outcome.needs_confirmation is True
    assert len(outcome.melody.notes) >= 6

    # Feed directly into unchanged MusicAnalyzer & Joint Multi-Voice Harmony Generator
    analysis = analyze_melody(outcome.melody, chord_mode="auto")
    harmony = generate_harmonies(
        outcome.melody,
        analysis,
        HarmonyConfig(num_harmonies=2, style="pop_warm"),
    )
    assert len(harmony.harmony_tracks) == 2
    assert harmony.quality.voice_crossing_count == 0
    assert harmony.quality.out_of_range_count == 0


def test_mp4_music_video_extraction_and_api_workflow(tmp_path: Path) -> None:
    """Create a real MP4 (video + audio) via FFmpeg and test full upload -> confirm -> generate."""
    ffmpeg_bin = resolve_ffmpeg_binary()
    assert ffmpeg_bin is not None, "FFmpeg (or imageio-ffmpeg) must be available"

    wav_path = _render_sample_wav(tmp_path, "c_major_simple")
    mp4_path = tmp_path / "demo_music_video.mp4"

    # Mux a lightweight black video stream + our melody WAV into a real .mp4 file
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x90:r=5",
        "-i",
        str(wav_path),
        "-shortest",
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0 and mp4_path.is_file()

    # Upload MP4 through the unified /api/melodies/upload endpoint
    # (Use dry_vocal here because the synthetic test audio is a solo piano melody, not human voice)
    r = client.post(
        "/api/melodies/upload",
        files={"file": ("demo_music_video.mp4", mp4_path.read_bytes(), "video/mp4")},
        data={"audio_mode": "dry_vocal", "lead_strategy": "dominant"},
    )
    assert r.status_code == 200, r.text
    summary = r.json()
    pid = summary["project_id"]
    assert summary["source_type"] == "audio"
    assert summary["ingestion"]["source_format"] == "mp4"
    assert summary["ingestion"]["needs_confirmation"] is True
    assert summary["ingestion"]["vocal_stem_url"] is not None
    assert summary["ingestion"]["extracted_preview_url"] is not None

    # Test Lead Vocal Confirmation re-extraction strategy switch
    r_re = client.post(
        f"/api/projects/{pid}/reextract-melody",
        data={"lead_strategy": "top_line"},
    )
    assert r_re.status_code == 200
    assert r_re.json()["ingestion"]["lead_strategy"] == "top_line"

    # Generate harmonies from the MP4-extracted melody
    r_gen = client.post(
        f"/api/projects/{pid}/generate",
        json={"num_harmonies": 2, "style": "pop_warm", "chord_mode": "auto"},
    )
    assert r_gen.status_code == 200
    assert len(r_gen.json()["tracks"]) == 3


def test_vocal_vibrato_and_breath_wobble_stabilization(tmp_path: Path) -> None:
    """Simulate real human singing with ±55-cent vibrato, attack scoop, and global -25c drift.

    Verifies `vocal_smooth` locks cleanly onto the intended 3-note main melody (C4 -> E4 -> G4)
    instead of fracturing into jittery wrong notes.
    """
    import numpy as np
    import soundfile as sf

    from app.audio_processing.melody_extractor import LibrosaPyinExtractor

    sr = 22050
    note_specs = [(60, 0.8), (64, 0.8), (67, 1.0)]  # C4, E4, G4
    chunks = []
    for midi_p, dur in note_specs:
        n = int(sr * dur)
        t = np.arange(n) / sr
        # Global -25 cent flat drift + 5.5 Hz vibrato (±45 cents) + 60 ms attack scoop (-1.2 st)
        scoop = -1.2 * np.exp(-t / 0.03)
        vibrato = 0.45 * np.sin(2 * np.pi * 5.5 * t)
        inst_midi = (midi_p - 0.25) + scoop + vibrato
        inst_hz = 440.0 * (2.0 ** ((inst_midi - 69.0) / 12.0))
        phase = 2 * np.pi * np.cumsum(inst_hz) / sr
        env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur - t) / 0.05)
        sig = (0.7 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)) * env
        chunks.append(sig)
        chunks.append(np.zeros(int(sr * 0.05)))  # Tiny breath pause

    audio = np.concatenate(chunks).astype(np.float32)
    wav_path = tmp_path / "human_vibrato_test.wav"
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")

    extractor = LibrosaPyinExtractor()
    melody, diag = extractor.extract(wav_path, "human_vibrato_test.wav", smoothing="vocal_smooth")

    pitches = [n.pitch for n in melody.notes]
    # Must capture the clean 3-note core melody (C4, E4, G4) without jittery split notes!
    assert len(pitches) == 3, f"Expected 3 clean notes, got {pitches}"
    assert pitches == [60, 64, 67]
    assert diag.smoothing == "vocal_smooth"

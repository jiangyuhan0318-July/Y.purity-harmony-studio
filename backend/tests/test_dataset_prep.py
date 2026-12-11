"""Unit tests for Phase 3B local dry-vocal dataset preprocessor and API."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app
from app.voice.dataset_prep import prepare_rvc_dataset

client = TestClient(app)


def _create_synthetic_vocal_recording(path: Path, sr: int = 44100) -> Path:
    """Synthesize a clean multi-register vocal-like recording spanning G3 to E5 with pauses."""
    # Notes spanning G3 (55) -> D4 (62) -> A4 (69) -> E5 (76) (21 semitones = 'full' coverage)
    phrases = [
        [(55, 1.2), (62, 1.2)],
        [(69, 1.3), (76, 1.3)],
    ]
    chunks: list[np.ndarray] = []
    for phrase in phrases:
        for midi_p, dur in phrase:
            n = int(sr * dur)
            t = np.arange(n) / sr
            hz = 440.0 * (2.0 ** ((midi_p - 69) / 12.0))
            sig = 0.55 * np.sin(2 * np.pi * hz * t) + 0.2 * np.sin(4 * np.pi * hz * t)
            env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur - t) / 0.05)
            chunks.append((sig * env).astype(np.float32))
        # 0.8s silence pause between phrases so slicer creates clean separate clips
        chunks.append(np.zeros(int(sr * 0.8), dtype=np.float32))

    audio = np.concatenate(chunks)
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return path


def test_prepare_rvc_dataset_slicing_audit_and_zip(tmp_path: Path) -> None:
    rec = _create_synthetic_vocal_recording(tmp_path / "singer_dry.wav")
    report = prepare_rvc_dataset(
        input_files=[rec],
        output_dir=tmp_path / "out",
        dataset_name="demo_singer",
    )

    assert report.sample_rate == 40000
    assert report.slice_count >= 2
    assert report.total_duration_sec >= 4.0
    assert report.pitch_span_semitones >= 18
    assert report.register_coverage == "full"

    zip_path = Path(report.zip_path)
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "dataset_report.json" in names
        wavs = [n for n in names if n.startswith("slices/") and n.endswith(".wav")]
        assert len(wavs) == report.slice_count
        parsed = json.loads(zf.read("dataset_report.json").decode("utf-8"))
        assert parsed["dataset_name"] == "demo_singer"


def test_prepare_dataset_api_and_download(tmp_path: Path) -> None:
    rec = _create_synthetic_vocal_recording(tmp_path / "api_dry.wav")
    r = client.post(
        "/api/voice-profiles/prepare-dataset",
        data={"dataset_name": "api_voice"},
        files=[("files", ("api_dry.wav", rec.read_bytes(), "audio/wav"))],
    )
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["slice_count"] >= 2
    assert payload["sample_rate"] == 40000

    r_zip = client.get(payload["download_url"])
    assert r_zip.status_code == 200
    assert r_zip.content[:2] == b"PK"  # Valid ZIP magic header

    # Verify calibrated Voice Profile was auto-registered and constrains Harmony Engine output
    profile_id = payload["profile_id"]
    c_lo = payload["comfortable_min_midi"]
    c_hi = payload["comfortable_max_midi"]
    assert profile_id is not None and c_lo < c_hi

    r_load = client.post("/api/samples/pop_progression/load")
    assert r_load.status_code == 200
    pid = r_load.json()["project_id"]

    r_gen = client.post(
        f"/api/projects/{pid}/generate",
        json={
            "num_harmonies": 2,
            "style": "pop_warm",
            "voice_profile_id": profile_id,
            "synth_engine": "piano_dsp",
        },
    )
    assert r_gen.status_code == 200
    tracks = r_gen.json()["tracks"]
    for tr in tracks:
        if tr["role"] == "harmony":
            for n in tr["notes"]:
                assert c_lo <= n["pitch"] <= c_hi, (
                    f"Harmony note {n['pitch']} exceeded calibrated singer range [{c_lo}, {c_hi}]"
                )

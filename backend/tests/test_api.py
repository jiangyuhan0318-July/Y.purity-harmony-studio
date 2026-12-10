"""End-to-end API tests for the FastAPI backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.samples import get_sample_midi_bytes

client = TestClient(app)


def test_full_api_workflow() -> None:
    # 1. Health check
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["synthesizer"]["is_personalized_voice"] is False

    # 2. Upload MIDI melody
    midi_bytes = get_sample_midi_bytes("pop_progression")
    r = client.post(
        "/api/melodies/upload",
        files={"file": ("pop_progression.mid", midi_bytes, "audio/midi")},
    )
    assert r.status_code == 200
    summary = r.json()
    pid = summary["project_id"]
    assert summary["note_count"] == 16
    assert len(summary["chords"]) == 4

    # 3. Re-analyze with suggested_override
    r = client.post(
        f"/api/projects/{pid}/analyze",
        json={
            "chord_mode": "suggested_override",
            "chord_overrides": {"1": "G7"},
        },
    )
    assert r.status_code == 200
    assert r.json()["chords"][1]["symbol"] == "G7"

    # 4. Generate 2 harmonies (Joint Multi-Voice DP)
    r = client.post(
        f"/api/projects/{pid}/generate",
        json={
            "num_harmonies": 2,
            "style": "pop_warm",
            "chord_mode": "manual",
            "manual_chords": ["C", "G", "Am", "F"],
        },
    )
    assert r.status_code == 200
    gen = r.json()
    assert len(gen["tracks"]) == 3  # Lead + H1 + H2
    assert gen["quality"]["voice_crossing_count"] == 0

    # 5. Download merged MIDI & mix WAV & individual track WAV
    r_mid = client.get(gen["merged_midi_url"])
    assert r_mid.status_code == 200 and len(r_mid.content) > 50

    r_wav = client.get(gen["mix_wav_url"])
    assert r_wav.status_code == 200 and r_wav.content[:4] == b"RIFF"

    r_h1 = client.get(gen["tracks"][1]["wav_url"])
    assert r_h1.status_code == 200 and r_h1.content[:4] == b"RIFF"

    # 6. Export custom Studio mix with muted Harmony 2
    r_custom = client.post(
        f"/api/projects/{pid}/export-mix",
        json={"volumes": [1.0, 0.8, 0.0], "mutes": [False, False, True]},
    )
    assert r_custom.status_code == 200 and r_custom.content[:4] == b"RIFF"

    # 7. Edit lead notes via PUT /api/projects/{pid}/notes (Interactive Piano Roll Editor)
    r_edit = client.put(
        f"/api/projects/{pid}/notes",
        json={
            "notes": [
                {"pitch": 72, "start_time": 0.0, "duration": 0.5, "velocity": 90},
                {"pitch": 76, "start_time": 0.5, "duration": 0.5, "velocity": 92},
                {"pitch": 79, "start_time": 1.0, "duration": 1.0, "velocity": 95},
            ]
        },
    )
    assert r_edit.status_code == 200
    edited = r_edit.json()
    assert edited["note_count"] == 3
    assert edited["ingestion"]["extracted_preview_url"] is not None

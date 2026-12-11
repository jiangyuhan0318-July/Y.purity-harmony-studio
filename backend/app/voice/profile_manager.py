"""Voice Profile Manager (Phase 3 preparation stub).

Honesty contract:
- Stores user-authorized vocal reference recordings and metadata cleanly so Phase 3
  SVS/SVC training & inference can plug directly into BaseSynthesizer.
- Explicitly reports `is_trained = False` and never pretends DSP piano preview is
  personalized singing voice cloning.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

from app.models.schemas import VoiceProfileDTO


class VoiceProfileManager:
    """Manages voice profile metadata and authorized vocal sample uploads."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._meta_file = self.storage_dir / "profiles.json"
        if not self._meta_file.exists():
            self._save(
                [
                    {
                        "profile_id": "default_piano_preview",
                        "name": "Acoustic Piano Preview (Phase 2 DSP)",
                        "status": "active_dsp_preview",
                        "note": (
                            "Temporary DSP piano engine for verifying harmony intervals "
                            "and voice leading. Personalized SVS/SVC arrives in Phase 3."
                        ),
                        "sample_files": [],
                        "is_trained": False,
                    }
                ]
            )

    def _load(self) -> list[dict]:
        return json.loads(self._meta_file.read_text(encoding="utf-8"))

    def _save(self, items: list[dict]) -> None:
        self._meta_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    def list_profiles(self) -> list[VoiceProfileDTO]:
        return [VoiceProfileDTO(**item) for item in self._load()]

    def get_profile_sample(self, profile_id: str) -> tuple[Optional[Path], Optional[str]]:
        """Return (sample_wav_path, profile_name) for a saved Voice Profile if present."""
        for item in self._load():
            if item.get("profile_id") == profile_id:
                files = item.get("sample_files") or []
                if files:
                    candidate = self.storage_dir / profile_id / files[0]
                    if candidate.is_file():
                        return candidate, str(item.get("name") or profile_id)
        return None, None

    def get_profile_range(self, profile_id: str) -> Optional[tuple[int, int]]:
        """Return (comfortable_min_midi, comfortable_max_midi) if calibrated for this profile."""
        for item in self._load():
            if item.get("profile_id") == profile_id:
                lo = item.get("comfortable_min_midi")
                hi = item.get("comfortable_max_midi")
                if isinstance(lo, int) and isinstance(hi, int) and lo < hi:
                    return (lo, hi)
        return None

    def upsert_calibrated_profile(
        self,
        name: str,
        comfortable_min_midi: int,
        comfortable_max_midi: int,
        range_label: str,
        sample_wav_path: Optional[Path] = None,
    ) -> VoiceProfileDTO:
        """Register or update a Voice Profile with audited comfortable vocal limits."""
        items = self._load()
        clean_name = name.strip() or "Calibrated Singer"
        existing = next((it for it in items if it.get("name") == clean_name), None)
        profile_id = existing["profile_id"] if existing else f"vp_{uuid.uuid4().hex[:8]}"

        sample_files = list(existing.get("sample_files", [])) if existing else []
        if sample_wav_path and sample_wav_path.is_file():
            import shutil

            p_dir = self.storage_dir / profile_id
            p_dir.mkdir(parents=True, exist_ok=True)
            dst_name = sample_wav_path.name
            shutil.copy2(sample_wav_path, p_dir / dst_name)
            if dst_name not in sample_files:
                sample_files.append(dst_name)

        entry = {
            "profile_id": profile_id,
            "name": clean_name,
            "status": "range_calibrated_ready_for_colab",
            "note": (
                f"Audited comfortable singing range: {range_label} "
                f"(MIDI {comfortable_min_midi}–{comfortable_max_midi}). "
                "Selecting this profile in Studio automatically constrains harmonies within your range."
            ),
            "sample_files": sample_files,
            "is_trained": False,
            "comfortable_min_midi": comfortable_min_midi,
            "comfortable_max_midi": comfortable_max_midi,
            "comfortable_range_label": range_label,
        }
        if existing:
            items = [entry if it.get("profile_id") == profile_id else it for it in items]
        else:
            items.append(entry)
        self._save(items)
        return VoiceProfileDTO(**entry)

    def create_profile(self, name: str, sample_filename: str, sample_bytes: bytes) -> VoiceProfileDTO:
        profile_id = f"vp_{uuid.uuid4().hex[:8]}"
        p_dir = self.storage_dir / profile_id
        p_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(sample_filename).name or "sample.wav"
        (p_dir / safe_name).write_bytes(sample_bytes)

        entry = {
            "profile_id": profile_id,
            "name": name.strip() or f"Voice {profile_id}",
            "status": "samples_collected_awaiting_phase3_svs",
            "note": (
                "Authorized vocal sample saved. Personalized Singing Voice Synthesis (SVS/SVC) "
                "training is scheduled for Phase 3; Studio currently previews with Piano DSP."
            ),
            "sample_files": [safe_name],
            "is_trained": False,
        }
        items = self._load()
        items.append(entry)
        self._save(items)
        return VoiceProfileDTO(**entry)

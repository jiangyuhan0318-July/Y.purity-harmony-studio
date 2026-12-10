"""Vocal Separation interfaces and pluggable backends (Bypass, Demucs, BS-RoFormer).

Deep Learning MIR layer:
- `BypassSeparator`: For dry/a-cappella vocals (zero latency, zero artifacts).
- `DemucsSeparator`: Full-song vocal separation via Meta's `htdemucs` (Milestone 2B).
  Uses in-process PyTorch inference + `soundfile` I/O (zero torchaudio/sox Windows
  issues), caches the model in memory, and stores weights on E: drive (`E:\\harmony_models`)
  by default so C: drive stays clean.
"""

from __future__ import annotations

import os
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import soundfile as sf


DEFAULT_TORCH_HOME = r"E:\harmony_models"


@dataclass(frozen=True)
class SeparationResult:
    """Output paths and metadata from vocal separation."""

    vocal_wav: Path
    accompaniment_wav: Optional[Path]
    backend_id: str
    separated: bool
    note: str


class BaseVocalSeparator(ABC):
    """Abstract interface for separating lead vocals from full-song mixes."""

    backend_id: str = "base"
    backend_label: str = "Base Separator"

    @abstractmethod
    def separate(self, input_wav: Path, output_dir: Path) -> SeparationResult:
        """Separate vocals from input_wav and write stems into output_dir."""


class BypassSeparator(BaseVocalSeparator):
    """Pass-through separator for dry vocal recordings or when Demucs is not installed."""

    backend_id = "bypass"
    backend_label = "Direct Vocal (No Separation)"

    def __init__(self, reason: str = "Dry vocal input selected; skipping vocal separation.") -> None:
        self.reason = reason

    def separate(self, input_wav: Path, output_dir: Path) -> SeparationResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        vocal_dst = output_dir / "vocals.wav"
        if input_wav.resolve() != vocal_dst.resolve():
            shutil.copy2(input_wav, vocal_dst)
        return SeparationResult(
            vocal_wav=vocal_dst,
            accompaniment_wav=None,
            backend_id=self.backend_id,
            separated=False,
            note=self.reason,
        )


# Process-wide cache so htdemucs loads only once
_DEMUCS_MODEL_CACHE: dict[str, Any] = {}


def resolve_torch_home(custom_dir: Optional[str] = None) -> Path:
    """Resolve model cache directory, preferring E:\\harmony_models to save C: drive space."""
    if custom_dir:
        p = Path(custom_dir)
    elif os.environ.get("HARMONY_TORCH_HOME"):
        p = Path(os.environ["HARMONY_TORCH_HOME"])
    elif Path("E:\\").exists():
        p = Path(DEFAULT_TORCH_HOME)
    else:
        p = Path(__file__).resolve().parents[2] / "data" / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


class DemucsSeparator(BaseVocalSeparator):
    """Demucs (`htdemucs`) two-stem vocal separator (vocals + no_vocals) using soundfile I/O."""

    backend_id = "demucs_htdemucs"
    backend_label = "Demucs (htdemucs)"

    def __init__(self, model_name: str = "htdemucs", torch_home: Optional[str] = None) -> None:
        self.model_name = model_name
        self.torch_home = resolve_torch_home(torch_home)

    @staticmethod
    def is_available() -> bool:
        try:
            import demucs.apply  # type: ignore  # noqa: F401
            import demucs.pretrained  # type: ignore  # noqa: F401

            return True
        except Exception:
            return False

    def _get_model(self) -> Any:
        if self.model_name in _DEMUCS_MODEL_CACHE:
            return _DEMUCS_MODEL_CACHE[self.model_name]

        os.environ["TORCH_HOME"] = str(self.torch_home)
        os.environ["HF_HOME"] = str(self.torch_home / "huggingface")
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        import torch
        from demucs.pretrained import get_model  # type: ignore

        # Use multi-core CPU efficiently without oversubscribing
        num_threads = max(1, min(8, (os.cpu_count() or 4) // 2))
        torch.set_num_threads(num_threads)

        model = get_model(self.model_name)
        model.eval()
        _DEMUCS_MODEL_CACHE[self.model_name] = model
        return model

    def separate(self, input_wav: Path, output_dir: Path) -> SeparationResult:
        if not self.is_available():
            raise RuntimeError(
                "Demucs is not installed yet. Install `demucs` or use Dry Vocal mode."
            )

        import torch
        from demucs.apply import apply_model  # type: ignore

        output_dir.mkdir(parents=True, exist_ok=True)
        model = self._get_model()
        target_sr = int(model.samplerate)

        # Read audio via soundfile -> shape (channels, samples) float32
        data, sr = sf.read(str(input_wav), dtype="float32", always_2d=True)
        # data is (samples, channels) -> transpose to (channels, samples)
        wav = data.T
        if wav.shape[0] == 1:
            wav = np.repeat(wav, 2, axis=0)
        elif wav.shape[0] > 2:
            wav = wav[:2, :]

        if sr != target_sr:
            wav = np.stack(
                [librosa.resample(wav[ch], orig_sr=sr, target_sr=target_sr) for ch in range(2)],
                axis=0,
            )

        # Normalize input per Demucs standard practice
        ref = wav.mean(axis=0)
        ref_mean = float(ref.mean())
        ref_std = float(ref.std()) + 1e-8
        wav_norm = (wav - ref_mean) / ref_std

        tensor = torch.from_numpy(wav_norm).unsqueeze(0)  # (1, 2, T)
        with torch.no_grad():
            sources = apply_model(
                model,
                tensor,
                device="cpu",
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]  # (num_sources, 2, T)

        sources_np = sources.cpu().numpy() * ref_std + ref_mean
        source_names = list(model.sources)  # typically ['drums', 'bass', 'other', 'vocals']
        if "vocals" not in source_names:
            raise RuntimeError(f"Demucs model '{self.model_name}' has no 'vocals' stem.")

        v_idx = source_names.index("vocals")
        vocals = sources_np[v_idx]  # (2, T)
        accompaniment = np.sum(
            [sources_np[i] for i in range(len(source_names)) if i != v_idx],
            axis=0,
        )

        # Peak-safe clipping to [-0.98, 0.98]
        vocals = np.clip(vocals, -0.98, 0.98)
        accompaniment = np.clip(accompaniment, -0.98, 0.98)

        vocal_wav = output_dir / "vocals.wav"
        accomp_wav = output_dir / "no_vocals.wav"
        sf.write(str(vocal_wav), vocals.T, target_sr, subtype="PCM_16")
        sf.write(str(accomp_wav), accompaniment.T, target_sr, subtype="PCM_16")

        return SeparationResult(
            vocal_wav=vocal_wav,
            accompaniment_wav=accomp_wav,
            backend_id=self.backend_id,
            separated=True,
            note=(
                f"Separated vocals & accompaniment with Demucs ({self.model_name}). "
                f"Weights cached in {self.torch_home}."
            ),
        )


def get_vocal_separator(mode: str = "auto") -> BaseVocalSeparator:
    """Resolve the best available vocal separator for the requested mode."""
    if mode == "dry_vocal":
        return BypassSeparator("Dry vocal mode selected; skipping vocal separation.")

    if DemucsSeparator.is_available():
        return DemucsSeparator()

    return BypassSeparator(
        "Demucs vocal separation is not installed yet; "
        "running melody extraction directly on the extracted audio track."
    )

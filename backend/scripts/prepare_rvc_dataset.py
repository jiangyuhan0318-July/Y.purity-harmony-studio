"""CLI helper to prepare a local folder of dry vocal recordings into an RVC v2 dataset.zip.

Usage:
    $env:PYTHONPATH="backend"
    backend\.venv\Scripts\python.exe backend\scripts\prepare_rvc_dataset.py ^
        --name my_voice --input "E:\my_dry_vocals" --output "E:\harmony_models\datasets\my_voice"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.voice.dataset_prep import prepare_rvc_dataset

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".mp4"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dry vocal recordings for Colab RVC v2 training.")
    parser.add_argument("--name", required=True, help="Voice model name (e.g. my_voice)")
    parser.add_argument("--input", required=True, help="Path to a vocal file or folder of vocal recordings")
    parser.add_argument("--output", required=True, help="Output directory for slices and dataset.zip")
    args = parser.parse_args()

    in_path = Path(args.input)
    if in_path.is_file():
        files = [in_path]
    elif in_path.is_dir():
        files = sorted(p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    else:
        raise SystemExit(f"Input path not found: {in_path}")

    if not files:
        raise SystemExit(f"No supported audio files found in {in_path}")

    print(f"Processing {len(files)} recording(s) for '{args.name}'...")
    report = prepare_rvc_dataset(files, output_dir=args.output, dataset_name=args.name)

    print("\n=== RVC Dataset Audit Report ===")
    print(f"Dataset Name   : {report.dataset_name}")
    print(f"Sample Rate    : {report.sample_rate} Hz (mono PCM_16)")
    print(f"Usable Slices  : {report.slice_count} clips (avg {report.avg_slice_sec}s)")
    print(f"Total Singing  : {report.total_duration_sec}s ({report.total_duration_sec / 60:.1f} min)")
    print(
        f"Pitch Coverage : {report.min_note} – {report.max_note} "
        f"(median {report.median_note}, span {report.pitch_span_semitones} st, {report.register_coverage})"
    )
    if report.warnings:
        print("\nWarnings / Recommendations:")
        for w in report.warnings:
            print(f"  - {w}")
    print(f"\nReady for Colab upload: {report.zip_path}")


if __name__ == "__main__":
    main()

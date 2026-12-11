"""REST API routes for Melody Input, Chord Analysis, Harmony Generation, and Studio Export."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.analysis.midi_parser import MidiParseError, parse_midi_file
from app.analysis.music_analyzer import AnalysisResult, analyze_melody
from app.audio_processing.extractor import AudioExtractionError, resolve_ffmpeg_binary
from app.audio_processing.melody_extractor import (
    MelodyExtractionError,
    TorchCrepeExtractor,
    get_melody_extractor,
)
from app.audio_processing.separator import DemucsSeparator
from app.harmony.generator import HarmonyConfig, HarmonyResult, generate_harmonies
from app.harmony.midi_exporter import export_merged_midi, export_single_track_midi
from app.ingestion.input_router import (
    IngestionOutcome,
    UnsupportedMediaError,
    ingest_media_file,
)
from app.models.melody import ChordEvent, MelodyData, NoteEvent, VoiceTrack
from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ChordDTO,
    DatasetAuditDTO,
    HarmonyGenerateRequest,
    HarmonyGenerateResponse,
    IngestionMetadataDTO,
    KeyDTO,
    MelodySummaryDTO,
    MixExportRequest,
    NoteDTO,
    QualityReportDTO,
    TrackDTO,
    UpdateNotesRequest,
    VoiceProfileDTO,
)
from app.samples import SAMPLE_MELODIES, get_sample_midi_bytes
from app.synthesis.base import BaseSynthesizer
from app.synthesis.piano_synth import PianoSynthesizer
from app.synthesis.vocal_harmonizer import VocalHarmonizerSynthesizer
from app.synthesis.vocal_timbre_synth import VocalTimbreSynthesizer
from app.voice.dataset_prep import prepare_rvc_dataset
from app.voice.profile_manager import VoiceProfileManager

router = APIRouter(prefix="/api", tags=["harmony"])

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
PROJECTS_DIR = DATA_ROOT / "projects"
VOICE_PROFILES_DIR = DATA_ROOT / "voice_profiles"
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

SYNTHESIZER = PianoSynthesizer(sample_rate=44100)
VOICE_MANAGER = VoiceProfileManager(VOICE_PROFILES_DIR)


@dataclass
class ProjectState:
    project_id: str
    melody: MelodyData
    analysis: AnalysisResult
    harmony: Optional[HarmonyResult] = None
    work_dir: Path = field(default_factory=lambda: PROJECTS_DIR)
    vocal_wav_path: Optional[Path] = None
    accompaniment_wav_path: Optional[Path] = None
    ingestion: Optional[IngestionMetadataDTO] = None
    last_track_wavs: list[Path] = field(default_factory=list)


_PROJECTS: dict[str, ProjectState] = {}


def _note_to_dto(n: NoteEvent) -> NoteDTO:
    return NoteDTO(
        pitch=n.pitch,
        start_time=n.start_time,
        duration=n.duration,
        velocity=n.velocity,
        start_beat=n.start_beat,
        duration_beats=n.duration_beats,
    )


def _chord_to_dto(c: ChordEvent) -> ChordDTO:
    return ChordDTO(
        bar_index=c.bar_index,
        symbol=c.symbol,
        quality=c.quality,
        start_beat=c.start_beat,
        end_beat=c.end_beat,
        start_time=c.start_time,
        end_time=c.end_time,
        confidence=c.confidence,
        alternatives=list(c.alternatives),
        source=c.source,
    )


def _key_to_dto(analysis: AnalysisResult) -> KeyDTO:
    return KeyDTO(
        tonic_name=analysis.key.tonic_name,
        mode=analysis.key.mode,
        label=analysis.key.label,
        confidence=analysis.key.confidence,
    )


def _build_melody_summary(state: ProjectState) -> MelodySummaryDTO:
    melody = state.melody
    analysis = state.analysis
    return MelodySummaryDTO(
        project_id=state.project_id,
        source_name=melody.source_name,
        source_type=melody.source_type,
        note_count=len(melody.notes),
        total_duration_sec=round(melody.total_duration_sec, 3),
        total_beats=round(melody.total_beats, 3),
        primary_bpm=round(melody.primary_bpm, 2),
        tempo_changes_count=len(melody.tempo_map),
        time_signature=list(melody.primary_time_signature),
        pitch_range=list(melody.pitch_range),
        notes=[_note_to_dto(n) for n in melody.notes],
        key=_key_to_dto(analysis),
        chords=[_chord_to_dto(c) for c in analysis.chords],
        ingestion=state.ingestion,
    )


def _create_project_from_outcome(
    project_id: str,
    work_dir: Path,
    outcome: IngestionOutcome,
) -> MelodySummaryDTO:
    melody = outcome.melody
    analysis = analyze_melody(melody, chord_mode="auto")

    vocal_stem_url: Optional[str] = None
    accomp_stem_url: Optional[str] = None
    preview_url: Optional[str] = None
    vocal_wav_path: Optional[Path] = None
    accomp_wav_path: Optional[Path] = None

    if outcome.separation is not None:
        import shutil

        vocal_wav_path = work_dir / "vocal_stem.wav"
        if outcome.separation.vocal_wav.resolve() != vocal_wav_path.resolve():
            shutil.copy2(outcome.separation.vocal_wav, vocal_wav_path)
        vocal_stem_url = f"/api/projects/{project_id}/files/vocal_stem.wav"

        if outcome.separation.accompaniment_wav and outcome.separation.accompaniment_wav.is_file():
            accomp_dst = work_dir / "accompaniment_stem.wav"
            if outcome.separation.accompaniment_wav.resolve() != accomp_dst.resolve():
                shutil.copy2(outcome.separation.accompaniment_wav, accomp_dst)
            accomp_wav_path = accomp_dst
            accomp_stem_url = f"/api/projects/{project_id}/files/accompaniment_stem.wav"

        lead_preview_track = VoiceTrack(
            name="Extracted Lead",
            role="lead",
            notes=list(melody.notes),
        )
        SYNTHESIZER.render_track_wav(
            lead_preview_track,
            work_dir / "extracted_lead_preview.wav",
            total_duration_sec=melody.total_duration_sec + 0.5,
        )
        preview_url = f"/api/projects/{project_id}/files/extracted_lead_preview.wav"

    ingestion_dto = IngestionMetadataDTO(
        source_format=outcome.source_format,
        needs_confirmation=outcome.needs_confirmation,
        separator_backend=outcome.separation.backend_id if outcome.separation else None,
        separated=outcome.separation.separated if outcome.separation else False,
        separator_note=outcome.separation.note if outcome.separation else None,
        extractor_id=outcome.diagnostics.extractor_id if outcome.diagnostics else None,
        voiced_ratio=outcome.diagnostics.voiced_ratio if outcome.diagnostics else None,
        polyphony_warning=outcome.diagnostics.polyphony_warning if outcome.diagnostics else False,
        lead_strategy=outcome.diagnostics.strategy if outcome.diagnostics else "dominant",
        smoothing=outcome.diagnostics.smoothing if outcome.diagnostics else "vocal_smooth",
        tuning_offset_cents=outcome.diagnostics.tuning_offset_cents if outcome.diagnostics else 0.0,
        vocal_stem_url=vocal_stem_url,
        accompaniment_stem_url=accomp_stem_url,
        extracted_preview_url=preview_url,
    )

    state = ProjectState(
        project_id=project_id,
        melody=melody,
        analysis=analysis,
        work_dir=work_dir,
        vocal_wav_path=vocal_wav_path,
        accompaniment_wav_path=accomp_wav_path,
        ingestion=ingestion_dto,
    )
    _PROJECTS[project_id] = state
    return _build_melody_summary(state)


def _create_project_from_midi(raw_bytes: bytes, filename: str, allow_top_line: bool) -> MelodySummaryDTO:
    project_id = uuid.uuid4().hex[:10]
    work_dir = PROJECTS_DIR / project_id
    try:
        outcome = ingest_media_file(
            raw_bytes=raw_bytes,
            filename=filename,
            work_dir=work_dir,
            allow_polyphonic_top_line=allow_top_line,
        )
    except (MidiParseError, UnsupportedMediaError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _create_project_from_outcome(project_id, work_dir, outcome)


@router.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "synthesizer": {
            "engine_id": SYNTHESIZER.engine_id,
            "engine_label": SYNTHESIZER.engine_label,
            "is_personalized_voice": SYNTHESIZER.is_personalized_voice,
        },
        "capabilities": {
            "supported_inputs": [".mid", ".midi", ".wav", ".mp3", ".mp4"],
            "ffmpeg_available": resolve_ffmpeg_binary() is not None,
            "demucs_available": DemucsSeparator.is_available(),
            "torchcrepe_available": TorchCrepeExtractor.is_available(),
            "melody_extractor": "torchcrepe_neural" if TorchCrepeExtractor.is_available() else "librosa_pyin",
        },
    }


@router.get("/samples")
def list_samples() -> list[dict]:
    return [
        {
            "sample_id": sid,
            "title": meta["title"],
            "description": meta["description"],
            "bpm": meta["bpm"],
            "suggested_chords": meta["suggested_chords"],
        }
        for sid, meta in SAMPLE_MELODIES.items()
    ]


@router.post("/samples/{sample_id}/load", response_model=MelodySummaryDTO)
def load_sample(sample_id: str) -> MelodySummaryDTO:
    if sample_id not in SAMPLE_MELODIES:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
    raw = get_sample_midi_bytes(sample_id)
    return _create_project_from_midi(raw, f"{sample_id}.mid", allow_top_line=False)


@router.post("/melodies/upload", response_model=MelodySummaryDTO)
async def upload_melody(
    file: UploadFile = File(...),
    allow_polyphonic_top_line: bool = Form(default=False),
    audio_mode: str = Form(default="full_song"),
    lead_strategy: str = Form(default="dominant"),
    smoothing: str = Form(default="vocal_smooth"),
    extractor_backend: str = Form(default="auto"),
) -> MelodySummaryDTO:
    filename = file.filename or "uploaded.mid"
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    project_id = uuid.uuid4().hex[:10]
    work_dir = PROJECTS_DIR / project_id
    try:
        outcome = ingest_media_file(
            raw_bytes=raw,
            filename=filename,
            work_dir=work_dir,
            allow_polyphonic_top_line=allow_polyphonic_top_line,
            audio_mode=audio_mode,
            lead_strategy=lead_strategy,
            smoothing=smoothing,
            extractor_backend=extractor_backend,
        )
    except (
        MidiParseError,
        UnsupportedMediaError,
        AudioExtractionError,
        MelodyExtractionError,
    ) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _create_project_from_outcome(project_id, work_dir, outcome)


@router.post("/projects/{project_id}/reextract-melody", response_model=MelodySummaryDTO)
def reextract_lead_melody(
    project_id: str,
    lead_strategy: str = Form(default="dominant"),
    smoothing: str = Form(default="vocal_smooth"),
    extractor_backend: str = Form(default="auto"),
) -> MelodySummaryDTO:
    """Re-run melody extraction on the vocal stem with updated strategy, smoothing, or extractor."""
    state = _PROJECTS.get(project_id)
    if not state or not state.vocal_wav_path or not state.vocal_wav_path.is_file():
        raise HTTPException(status_code=404, detail="Audio vocal stem not found for this project.")

    try:
        extractor = get_melody_extractor(extractor_backend)
        melody, diag = extractor.extract(
            vocal_wav=state.vocal_wav_path,
            source_name=state.melody.source_name,
            strategy=lead_strategy,
            smoothing=smoothing,
        )
    except MelodyExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    state.melody = melody
    state.analysis = analyze_melody(melody, chord_mode="auto")
    state.harmony = None

    lead_preview_track = VoiceTrack(name="Extracted Lead", role="lead", notes=list(melody.notes))
    SYNTHESIZER.render_track_wav(
        lead_preview_track,
        state.work_dir / "extracted_lead_preview.wav",
        total_duration_sec=melody.total_duration_sec + 0.5,
    )

    if state.ingestion:
        state.ingestion = state.ingestion.model_copy(
            update={
                "extractor_id": diag.extractor_id,
                "voiced_ratio": diag.voiced_ratio,
                "polyphony_warning": diag.polyphony_warning,
                "lead_strategy": diag.strategy,
                "smoothing": diag.smoothing,
                "tuning_offset_cents": diag.tuning_offset_cents,
            }
        )
    return _build_melody_summary(state)


@router.put("/projects/{project_id}/notes", response_model=MelodySummaryDTO)
def update_project_notes(project_id: str, req: UpdateNotesRequest) -> MelodySummaryDTO:
    """Save user-edited lead melody notes, refresh key/chords, and re-render preview WAV."""
    state = _PROJECTS.get(project_id)
    if not state:
        raise HTTPException(status_code=404, detail="Project not found.")

    bpm = state.melody.primary_bpm or 110.0
    sec_per_beat = 60.0 / bpm

    sorted_raw = sorted(req.notes, key=lambda n: (n.start_time, -n.pitch))
    new_notes: list[NoteEvent] = []
    for item in sorted_raw:
        new_notes.append(
            NoteEvent(
                pitch=int(item.pitch),
                start_time=round(float(item.start_time), 6),
                duration=round(float(item.duration), 6),
                velocity=int(item.velocity),
                start_beat=round(float(item.start_time) / sec_per_beat, 6),
                duration_beats=round(float(item.duration) / sec_per_beat, 6),
            )
        )

    state.melody = MelodyData(
        notes=new_notes,
        tempo_map=state.melody.tempo_map,
        time_signatures=state.melody.time_signatures,
        ticks_per_beat=state.melody.ticks_per_beat,
        source_type=state.melody.source_type,
        source_name=state.melody.source_name,
    )
    state.analysis = analyze_melody(state.melody, chord_mode="auto")
    state.harmony = None

    # Always render an up-to-date Lead Piano Preview WAV so the user can audition edits immediately
    lead_preview_track = VoiceTrack(name="Extracted Lead", role="lead", notes=list(new_notes))
    SYNTHESIZER.render_track_wav(
        lead_preview_track,
        state.work_dir / "extracted_lead_preview.wav",
        total_duration_sec=state.melody.total_duration_sec + 0.5,
    )
    preview_url = f"/api/projects/{project_id}/files/extracted_lead_preview.wav"
    if state.ingestion:
        state.ingestion = state.ingestion.model_copy(
            update={"extracted_preview_url": preview_url}
        )
    else:
        state.ingestion = IngestionMetadataDTO(
            source_format="midi",
            needs_confirmation=False,
            extracted_preview_url=preview_url,
        )

    return _build_melody_summary(state)


@router.post("/projects/{project_id}/analyze", response_model=AnalyzeResponse)
def reanalyze_project(project_id: str, req: AnalyzeRequest) -> AnalyzeResponse:
    state = _PROJECTS.get(project_id)
    if not state:
        raise HTTPException(status_code=404, detail="Project not found.")
    try:
        analysis = analyze_melody(
            state.melody,
            key_override=req.key_override,
            chord_mode=req.chord_mode,
            manual_chords=req.manual_chords,
            chord_overrides=req.chord_overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    state.analysis = analysis
    return AnalyzeResponse(
        project_id=project_id,
        chord_mode=analysis.chord_mode,
        key=_key_to_dto(analysis),
        chords=[_chord_to_dto(c) for c in analysis.chords],
    )


def _resolve_synthesizer(state: ProjectState, req: HarmonyGenerateRequest) -> BaseSynthesizer:
    """Select the requested BaseSynthesizer implementation cleanly."""
    engine = req.synth_engine
    has_vocal_stem = state.vocal_wav_path is not None and state.vocal_wav_path.is_file()

    if engine == "auto":
        engine = "real_vocal_harmonizer" if has_vocal_stem else "piano_dsp"

    if engine == "real_vocal_harmonizer":
        if has_vocal_stem:
            return VocalHarmonizerSynthesizer(
                vocal_wav_path=state.vocal_wav_path,  # type: ignore[arg-type]
                lead_notes=state.melody.notes,
                sample_rate=44100,
            )
        # Graceful fallback if user selected real_vocal_harmonizer on a pure MIDI input
        engine = "vocal_timbre_dsp"

    if engine == "vocal_timbre_dsp":
        ref_wav: Optional[Path] = None
        ref_name: Optional[str] = None
        if req.voice_profile_id:
            ref_wav, ref_name = VOICE_MANAGER.get_profile_sample(req.voice_profile_id)
        elif has_vocal_stem:
            ref_wav = state.vocal_wav_path
            ref_name = "Uploaded Vocal"
        return VocalTimbreSynthesizer(
            sample_rate=44100,
            reference_wav=ref_wav,
            profile_name=ref_name,
        )

    return SYNTHESIZER


def _mix_wav_files(
    wav_paths: list[Path],
    volumes: list[float],
    mutes: list[bool],
    output_path: Path,
    sample_rate: int = 44100,
) -> Path:
    """Sample-accurately mix pre-rendered track WAV files (including optional accompaniment)."""
    import librosa
    import numpy as np
    import soundfile as sf

    loaded: list[tuple[np.ndarray, float]] = []
    max_len = 0
    for idx, p in enumerate(wav_paths):
        if idx < len(mutes) and mutes[idx]:
            continue
        vol = volumes[idx] if idx < len(volumes) else 1.0
        if vol <= 0.0 or not p.is_file():
            continue
        y, _ = librosa.load(str(p), sr=sample_rate, mono=True)
        loaded.append((y, float(vol)))
        max_len = max(max_len, len(y))

    if max_len == 0:
        sf.write(str(output_path), np.zeros(sample_rate, dtype=np.float32), sample_rate, subtype="PCM_16")
        return output_path

    mix = np.zeros(max_len, dtype=np.float64)
    for y, vol in loaded:
        mix[: len(y)] += y.astype(np.float64) * vol

    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix *= 0.92 / peak
    sf.write(str(output_path), mix.astype(np.float32), sample_rate, subtype="PCM_16")
    return output_path


@router.post("/projects/{project_id}/generate", response_model=HarmonyGenerateResponse)
def generate_project_harmonies(
    project_id: str,
    req: HarmonyGenerateRequest,
) -> HarmonyGenerateResponse:
    state = _PROJECTS.get(project_id)
    if not state:
        raise HTTPException(status_code=404, detail="Project not found.")

    try:
        analysis = analyze_melody(
            state.melody,
            key_override=req.key_override,
            chord_mode=req.chord_mode,
            manual_chords=req.manual_chords,
            chord_overrides=req.chord_overrides,
        )
        # Enforce singer's calibrated comfortable vocal range when a Voice Profile is selected
        effective_ranges = req.voice_ranges
        if effective_ranges is None and req.voice_profile_id:
            singer_range = VOICE_MANAGER.get_profile_range(req.voice_profile_id)
            if singer_range is not None:
                c_lo, c_hi = singer_range
                effective_ranges = [(c_lo, c_hi) for _ in range(req.num_harmonies)]

        cfg = HarmonyConfig(
            num_harmonies=req.num_harmonies,
            style=req.style,
            register_mode=req.register_mode,
            sustain_same_pitch=req.sustain_same_pitch,
            voice_ranges=effective_ranges,
        )
        result = generate_harmonies(state.melody, analysis, cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    state.analysis = analysis
    state.harmony = result
    active_synth = _resolve_synthesizer(state, req)

    all_tracks = [result.lead_track, *result.harmony_tracks]
    total_dur = state.melody.total_duration_sec + 0.55

    # Export individual MIDIs, merged MIDI, individual WAVs, and default mixdown WAV
    track_dtos: list[TrackDTO] = []
    rendered_wavs: list[Path] = []
    default_vols: list[float] = []

    for idx, tr in enumerate(all_tracks):
        tid = "lead" if idx == 0 else f"harmony_{idx}"
        mid_file = state.work_dir / f"{tid}.mid"
        wav_file = state.work_dir / f"{tid}.wav"
        export_single_track_midi(tr, state.melody, mid_file, channel=idx)
        active_synth.render_track_wav(tr, wav_file, total_duration_sec=total_dur)

        rendered_wavs.append(wav_file)
        default_vols.append(1.0 if idx == 0 else 0.72)

        track_dtos.append(
            TrackDTO(
                track_id=tid,
                name=tr.name,
                role=tr.role,
                min_pitch=tr.min_pitch,
                max_pitch=tr.max_pitch,
                notes=[_note_to_dto(n) for n in tr.notes],
                wav_url=f"/api/projects/{project_id}/files/{tid}.wav",
                midi_url=f"/api/projects/{project_id}/files/{tid}.mid",
            )
        )

    # Phase 4 complete workflow: include original Demucs accompaniment stem in Studio mixer!
    if (
        req.include_accompaniment
        and state.accompaniment_wav_path is not None
        and state.accompaniment_wav_path.is_file()
    ):
        rendered_wavs.append(state.accompaniment_wav_path)
        default_vols.append(0.75)
        track_dtos.append(
            TrackDTO(
                track_id="accompaniment",
                name="Original Accompaniment",
                role="accompaniment",
                min_pitch=36,
                max_pitch=84,
                notes=[],
                wav_url=f"/api/projects/{project_id}/files/accompaniment_stem.wav",
                midi_url=f"/api/projects/{project_id}/files/merged.mid",
            )
        )

    state.last_track_wavs = rendered_wavs
    export_merged_midi(all_tracks, state.melody, state.work_dir / "merged.mid")
    _mix_wav_files(
        wav_paths=rendered_wavs,
        volumes=default_vols,
        mutes=[False] * len(rendered_wavs),
        output_path=state.work_dir / "mix.wav",
    )

    q = result.quality
    return HarmonyGenerateResponse(
        project_id=project_id,
        engine_id=active_synth.engine_id,
        engine_label=active_synth.engine_label,
        is_personalized_voice=active_synth.is_personalized_voice,
        key=_key_to_dto(analysis),
        chords=[_chord_to_dto(c) for c in analysis.chords],
        quality=QualityReportDTO(
            parallel_fifths_count=q.parallel_fifths_count,
            parallel_octaves_count=q.parallel_octaves_count,
            voice_crossing_count=q.voice_crossing_count,
            out_of_range_count=q.out_of_range_count,
            chord_tone_ratio=q.chord_tone_ratio,
            avg_voice_leading_step=q.avg_voice_leading_step,
            harmony_distinctness_ratio=q.harmony_distinctness_ratio,
            interval_variety_count=q.interval_variety_count,
        ),
        tracks=track_dtos,
        merged_midi_url=f"/api/projects/{project_id}/files/merged.mid",
        mix_wav_url=f"/api/projects/{project_id}/files/mix.wav",
    )


@router.post("/projects/{project_id}/export-mix")
def export_custom_mix(project_id: str, req: MixExportRequest) -> FileResponse:
    state = _PROJECTS.get(project_id)
    if not state or not state.harmony or not state.last_track_wavs:
        raise HTTPException(status_code=404, detail="Generated harmony project not found.")

    out_path = state.work_dir / "custom_mix.wav"
    _mix_wav_files(
        wav_paths=state.last_track_wavs,
        volumes=req.volumes,
        mutes=req.mutes,
        output_path=out_path,
    )
    return FileResponse(path=str(out_path), media_type="audio/wav", filename=f"{project_id}_mix.wav")


@router.get("/projects/{project_id}/files/{filename}")
def download_project_file(project_id: str, filename: str) -> FileResponse:
    state = _PROJECTS.get(project_id)
    if not state:
        raise HTTPException(status_code=404, detail="Project not found.")

    safe_name = Path(filename).name
    file_path = state.work_dir / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Requested file not found.")

    media = "audio/wav" if safe_name.endswith(".wav") else "audio/midi"
    return FileResponse(path=str(file_path), media_type=media, filename=safe_name)


@router.get("/voice-profiles", response_model=list[VoiceProfileDTO])
def list_voice_profiles() -> list[VoiceProfileDTO]:
    return VOICE_MANAGER.list_profiles()


@router.post("/voice-profiles", response_model=VoiceProfileDTO)
async def create_voice_profile(
    name: str = Form(...),
    file: UploadFile = File(...),
) -> VoiceProfileDTO:
    filename = file.filename or "sample.wav"
    ext = Path(filename).suffix.lower()
    if ext not in (".wav", ".mp3", ".flac", ".m4a"):
        raise HTTPException(status_code=400, detail="Please upload a WAV, MP3, FLAC, or M4A vocal sample.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded vocal sample is empty.")
    return VOICE_MANAGER.create_profile(name=name, sample_filename=filename, sample_bytes=raw)


DATASETS_DIR = DATA_ROOT / "rvc_datasets"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)
_DATASET_ZIPS: dict[str, Path] = {}


@router.post("/voice-profiles/prepare-dataset", response_model=DatasetAuditDTO)
async def prepare_voice_dataset(
    dataset_name: str = Form(default="my_voice"),
    files: list[UploadFile] = File(...),
) -> DatasetAuditDTO:
    """Slice, normalize (40 kHz), audit pitch range, and package dry vocals into dataset.zip."""
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one dry vocal recording.")

    job_id = uuid.uuid4().hex[:10]
    job_dir = DATASETS_DIR / job_id
    raw_dir = job_dir / "uploads"
    raw_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    allowed_exts = {".wav", ".mp3", ".m4a", ".flac", ".mp4"}
    for idx, f in enumerate(files):
        fname = Path(f.filename or f"recording_{idx}.wav").name
        ext = Path(fname).suffix.lower()
        if ext not in allowed_exts:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported format '{ext}' in {fname}. Use .wav, .mp3, .m4a, .flac, or .mp4.",
            )
        raw = await f.read()
        if not raw:
            continue
        dst = raw_dir / f"{idx:02d}_{fname}"
        dst.write_bytes(raw)
        saved_paths.append(dst)

    if not saved_paths:
        raise HTTPException(status_code=400, detail="All uploaded files were empty.")

    try:
        report = prepare_rvc_dataset(
            input_files=saved_paths,
            output_dir=job_dir,
            dataset_name=dataset_name,
        )
    except (ValueError, AudioExtractionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    zip_path = Path(report.zip_path)
    _DATASET_ZIPS[job_id] = zip_path

    # Automatically register a calibrated Voice Profile with the singer's audited comfortable range
    calibrated_profile_id: Optional[str] = None
    if report.comfortable_min_midi > 0 and report.comfortable_max_midi > report.comfortable_min_midi:
        first_slice = next(iter(sorted((job_dir / "slices").glob("*.wav"))), None)
        vp = VOICE_MANAGER.upsert_calibrated_profile(
            name=report.dataset_name,
            comfortable_min_midi=report.comfortable_min_midi,
            comfortable_max_midi=report.comfortable_max_midi,
            range_label=f"{report.comfortable_min_note}–{report.comfortable_max_note}",
            sample_wav_path=first_slice,
        )
        calibrated_profile_id = vp.profile_id

    return DatasetAuditDTO(
        job_id=job_id,
        dataset_name=report.dataset_name,
        sample_rate=report.sample_rate,
        source_files_count=report.source_files_count,
        slice_count=report.slice_count,
        total_duration_sec=report.total_duration_sec,
        avg_slice_sec=report.avg_slice_sec,
        clipped_slices_count=report.clipped_slices_count,
        min_note=report.min_note,
        median_note=report.median_note,
        max_note=report.max_note,
        comfortable_min_midi=report.comfortable_min_midi,
        comfortable_max_midi=report.comfortable_max_midi,
        comfortable_min_note=report.comfortable_min_note,
        comfortable_max_note=report.comfortable_max_note,
        pitch_span_semitones=report.pitch_span_semitones,
        register_coverage=report.register_coverage,
        warnings=report.warnings,
        download_url=f"/api/voice-profiles/datasets/{job_id}/download",
        profile_id=calibrated_profile_id,
    )


@router.get("/voice-profiles/datasets/{job_id}/download")
def download_prepared_dataset(job_id: str) -> FileResponse:
    zip_path = _DATASET_ZIPS.get(job_id)
    if not zip_path or not zip_path.is_file():
        raise HTTPException(status_code=404, detail="Prepared dataset ZIP not found.")
    return FileResponse(path=str(zip_path), media_type="application/zip", filename=zip_path.name)

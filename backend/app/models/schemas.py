"""Pydantic API schemas for the Personalized AI Harmony Generator."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class NoteDTO(BaseModel):
    pitch: int
    start_time: float
    duration: float
    velocity: int
    start_beat: float
    duration_beats: float


class TempoDTO(BaseModel):
    tick: int
    time_sec: float
    bpm: float


class ChordDTO(BaseModel):
    bar_index: int
    symbol: str
    quality: str
    start_beat: float
    end_beat: float
    start_time: float
    end_time: float
    confidence: float
    alternatives: list[str]
    source: str


class KeyDTO(BaseModel):
    tonic_name: str
    mode: str
    label: str
    confidence: float


class IngestionMetadataDTO(BaseModel):
    source_format: str
    needs_confirmation: bool = False
    separator_backend: Optional[str] = None
    separated: bool = False
    separator_note: Optional[str] = None
    extractor_id: Optional[str] = None
    voiced_ratio: Optional[float] = None
    polyphony_warning: bool = False
    lead_strategy: str = "dominant"
    smoothing: str = "vocal_smooth"
    tuning_offset_cents: float = 0.0
    vocal_stem_url: Optional[str] = None
    accompaniment_stem_url: Optional[str] = None
    extracted_preview_url: Optional[str] = None


class MelodySummaryDTO(BaseModel):
    project_id: str
    source_name: str
    source_type: str
    note_count: int
    total_duration_sec: float
    total_beats: float
    primary_bpm: float
    tempo_changes_count: int
    time_signature: list[int]
    pitch_range: list[int]
    notes: list[NoteDTO]
    key: KeyDTO
    chords: list[ChordDTO]
    ingestion: Optional[IngestionMetadataDTO] = None


class EditableNoteDTO(BaseModel):
    pitch: int = Field(ge=24, le=108)
    start_time: float = Field(ge=0.0)
    duration: float = Field(gt=0.02)
    velocity: int = Field(default=88, ge=1, le=127)


class UpdateNotesRequest(BaseModel):
    notes: list[EditableNoteDTO] = Field(min_length=1)


class AnalyzeRequest(BaseModel):
    key_override: Optional[str] = None
    chord_mode: Literal["auto", "manual", "suggested_override"] = "auto"
    manual_chords: Optional[list[str]] = None
    chord_overrides: Optional[dict[int, str]] = None


class AnalyzeResponse(BaseModel):
    project_id: str
    chord_mode: str
    key: KeyDTO
    chords: list[ChordDTO]


class HarmonyGenerateRequest(BaseModel):
    num_harmonies: int = Field(default=2, ge=1, le=4)
    style: Literal["pop_warm", "classical_choral", "jazz_rich"] = "pop_warm"
    register_mode: Literal["below_lead", "above_and_below"] = "below_lead"
    sustain_same_pitch: bool = True
    synth_engine: Literal["auto", "real_vocal_harmonizer", "vocal_timbre_dsp", "piano_dsp"] = "auto"
    voice_profile_id: Optional[str] = None
    include_accompaniment: bool = True
    voice_ranges: Optional[list[tuple[int, int]]] = None
    key_override: Optional[str] = None
    chord_mode: Literal["auto", "manual", "suggested_override"] = "auto"
    manual_chords: Optional[list[str]] = None
    chord_overrides: Optional[dict[int, str]] = None


class QualityReportDTO(BaseModel):
    parallel_fifths_count: int
    parallel_octaves_count: int
    voice_crossing_count: int
    out_of_range_count: int
    chord_tone_ratio: float
    avg_voice_leading_step: float
    harmony_distinctness_ratio: float
    interval_variety_count: int


class TrackDTO(BaseModel):
    track_id: str
    name: str
    role: str
    min_pitch: int
    max_pitch: int
    notes: list[NoteDTO]
    wav_url: str
    midi_url: str


class HarmonyGenerateResponse(BaseModel):
    project_id: str
    engine_id: str
    engine_label: str
    is_personalized_voice: bool
    key: KeyDTO
    chords: list[ChordDTO]
    quality: QualityReportDTO
    tracks: list[TrackDTO]
    merged_midi_url: str
    mix_wav_url: str


class MixExportRequest(BaseModel):
    volumes: list[float]
    mutes: list[bool]


class VoiceProfileDTO(BaseModel):
    profile_id: str
    name: str
    status: str
    note: str
    sample_files: list[str]
    is_trained: bool = False
    comfortable_min_midi: Optional[int] = None
    comfortable_max_midi: Optional[int] = None
    comfortable_range_label: Optional[str] = None


class DatasetAuditDTO(BaseModel):
    job_id: str
    dataset_name: str
    sample_rate: int
    source_files_count: int
    slice_count: int
    total_duration_sec: float
    avg_slice_sec: float
    clipped_slices_count: int
    min_note: str
    median_note: str
    max_note: str
    comfortable_min_midi: int
    comfortable_max_midi: int
    comfortable_min_note: str
    comfortable_max_note: str
    pitch_span_semitones: int
    register_coverage: str
    warnings: list[str]
    download_url: str
    profile_id: Optional[str] = None

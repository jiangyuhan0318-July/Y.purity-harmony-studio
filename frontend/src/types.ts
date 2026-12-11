export interface NoteDTO {
  pitch: number;
  start_time: number;
  duration: number;
  velocity: number;
  start_beat: number;
  duration_beats: number;
}

export interface ChordDTO {
  bar_index: number;
  symbol: string;
  quality: string;
  start_beat: number;
  end_beat: number;
  start_time: number;
  end_time: number;
  confidence: number;
  alternatives: string[];
  source: string;
}

export interface KeyDTO {
  tonic_name: string;
  mode: string;
  label: string;
  confidence: number;
}

export interface IngestionMetadataDTO {
  source_format: string;
  needs_confirmation: boolean;
  separator_backend?: string | null;
  separated: boolean;
  separator_note?: string | null;
  extractor_id?: string | null;
  voiced_ratio?: number | null;
  polyphony_warning: boolean;
  lead_strategy: string;
  smoothing: string;
  tuning_offset_cents: number;
  vocal_stem_url?: string | null;
  accompaniment_stem_url?: string | null;
  extracted_preview_url?: string | null;
}

export interface MelodySummaryDTO {
  project_id: string;
  source_name: string;
  source_type: string;
  note_count: number;
  total_duration_sec: number;
  total_beats: number;
  primary_bpm: number;
  tempo_changes_count: number;
  time_signature: number[];
  pitch_range: number[];
  notes: NoteDTO[];
  key: KeyDTO;
  chords: ChordDTO[];
  ingestion?: IngestionMetadataDTO | null;
}

export interface QualityReportDTO {
  parallel_fifths_count: number;
  parallel_octaves_count: number;
  voice_crossing_count: number;
  out_of_range_count: number;
  chord_tone_ratio: number;
  avg_voice_leading_step: number;
  harmony_distinctness_ratio: number;
  interval_variety_count: number;
}

export interface TrackDTO {
  track_id: string;
  name: string;
  role: string;
  min_pitch: number;
  max_pitch: number;
  notes: NoteDTO[];
  wav_url: string;
  midi_url: string;
}

export interface HarmonyGenerateResponse {
  project_id: string;
  engine_id: string;
  engine_label: string;
  is_personalized_voice: boolean;
  key: KeyDTO;
  chords: ChordDTO[];
  quality: QualityReportDTO;
  tracks: TrackDTO[];
  merged_midi_url: string;
  mix_wav_url: string;
}

export interface SampleInfo {
  sample_id: string;
  title: string;
  description: string;
  bpm: number;
  suggested_chords: string[];
}

export interface VoiceProfileDTO {
  profile_id: string;
  name: string;
  status: string;
  note: string;
  sample_files: string[];
  is_trained: boolean;
  comfortable_min_midi?: number | null;
  comfortable_max_midi?: number | null;
  comfortable_range_label?: string | null;
}

export interface DatasetAuditDTO {
  job_id: string;
  dataset_name: string;
  sample_rate: number;
  source_files_count: number;
  slice_count: number;
  total_duration_sec: number;
  avg_slice_sec: number;
  clipped_slices_count: number;
  min_note: string;
  median_note: string;
  max_note: string;
  comfortable_min_midi: number;
  comfortable_max_midi: number;
  comfortable_min_note: string;
  comfortable_max_note: string;
  pitch_span_semitones: number;
  register_coverage: string;
  warnings: string[];
  download_url: string;
  profile_id?: string | null;
}

export type ChordMode = "auto" | "manual" | "suggested_override";
export type HarmonyStyle = "pop_warm" | "classical_choral" | "jazz_rich";
export type RegisterMode = "below_lead" | "above_and_below";

import type {
  ChordMode,
  HarmonyGenerateResponse,
  HarmonyStyle,
  MelodySummaryDTO,
  RegisterMode,
  SampleInfo,
  VoiceProfileDTO,
} from "./types";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore parse errors
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function fetchSamples(): Promise<SampleInfo[]> {
  const res = await fetch("/api/samples");
  return handleJson<SampleInfo[]>(res);
}

export async function loadSample(sampleId: string): Promise<MelodySummaryDTO> {
  const res = await fetch(`/api/samples/${sampleId}/load`, { method: "POST" });
  return handleJson<MelodySummaryDTO>(res);
}

export async function uploadMedia(
  file: File,
  options: {
    allowTopLine: boolean;
    audioMode: "full_song" | "dry_vocal";
    leadStrategy: "dominant" | "top_line";
    smoothing?: "vocal_smooth" | "balanced" | "detailed";
  }
): Promise<MelodySummaryDTO> {
  const form = new FormData();
  form.append("file", file);
  form.append("allow_polyphonic_top_line", String(options.allowTopLine));
  form.append("audio_mode", options.audioMode);
  form.append("lead_strategy", options.leadStrategy);
  form.append("smoothing", options.smoothing || "vocal_smooth");
  const res = await fetch("/api/melodies/upload", { method: "POST", body: form });
  return handleJson<MelodySummaryDTO>(res);
}

export async function reextractMelody(
  projectId: string,
  leadStrategy: "dominant" | "top_line",
  smoothing: "vocal_smooth" | "balanced" | "detailed",
  extractorBackend: "torchcrepe_neural" | "librosa_pyin" = "torchcrepe_neural"
): Promise<MelodySummaryDTO> {
  const form = new FormData();
  form.append("lead_strategy", leadStrategy);
  form.append("smoothing", smoothing);
  form.append("extractor_backend", extractorBackend);
  const res = await fetch(`/api/projects/${projectId}/reextract-melody`, {
    method: "POST",
    body: form,
  });
  return handleJson<MelodySummaryDTO>(res);
}

export async function updateProjectNotes(
  projectId: string,
  notes: { pitch: number; start_time: number; duration: number; velocity: number }[]
): Promise<MelodySummaryDTO> {
  const res = await fetch(`/api/projects/${projectId}/notes`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ notes }),
  });
  return handleJson<MelodySummaryDTO>(res);
}

export async function generateHarmonies(
  projectId: string,
  payload: {
    num_harmonies: number;
    style: HarmonyStyle;
    register_mode: RegisterMode;
    sustain_same_pitch?: boolean;
    synth_engine?: "auto" | "real_vocal_harmonizer" | "vocal_timbre_dsp" | "piano_dsp";
    voice_profile_id?: string;
    include_accompaniment?: boolean;
    key_override?: string;
    chord_mode: ChordMode;
    manual_chords?: string[];
    chord_overrides?: Record<number, string>;
  }
): Promise<HarmonyGenerateResponse> {
  const res = await fetch(`/api/projects/${projectId}/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<HarmonyGenerateResponse>(res);
}

export async function exportCustomMix(
  projectId: string,
  volumes: number[],
  mutes: boolean[]
): Promise<Blob> {
  const res = await fetch(`/api/projects/${projectId}/export-mix`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ volumes, mutes }),
  });
  if (!res.ok) {
    throw new Error(`Export failed (${res.status})`);
  }
  return res.blob();
}

export async function fetchVoiceProfiles(): Promise<VoiceProfileDTO[]> {
  const res = await fetch("/api/voice-profiles");
  return handleJson<VoiceProfileDTO[]>(res);
}

export async function createVoiceProfile(
  name: string,
  file: File
): Promise<VoiceProfileDTO> {
  const form = new FormData();
  form.append("name", name);
  form.append("file", file);
  const res = await fetch("/api/voice-profiles", { method: "POST", body: form });
  return handleJson<VoiceProfileDTO>(res);
}

export async function prepareRvcDataset(
  datasetName: string,
  files: File[]
): Promise<import("./types").DatasetAuditDTO> {
  const form = new FormData();
  form.append("dataset_name", datasetName);
  files.forEach((f) => form.append("files", f));
  const res = await fetch("/api/voice-profiles/prepare-dataset", {
    method: "POST",
    body: form,
  });
  return handleJson<import("./types").DatasetAuditDTO>(res);
}

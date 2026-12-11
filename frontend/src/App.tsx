import React, { useEffect, useRef, useState } from "react";
import {
  createVoiceProfile,
  exportCustomMix,
  fetchSamples,
  fetchVoiceProfiles,
  generateHarmonies,
  loadSample,
  prepareRvcDataset,
  reextractMelody,
  updateProjectNotes,
  uploadMedia,
} from "./api";
import { MultiTrackPlayer, TrackMixerState } from "./audio/MultiTrackPlayer";
import { HarmonicWaveHero } from "./components/HarmonicWaveHero";
import { LeadPianoRollEditor } from "./components/LeadPianoRollEditor";
import { PianoRoll } from "./components/PianoRoll";
import { Reveal, SpotlightCard } from "./components/Reveal";
import { VocalRecorder } from "./components/VocalRecorder";
import type {
  ChordMode,
  DatasetAuditDTO,
  HarmonyGenerateResponse,
  HarmonyStyle,
  MelodySummaryDTO,
  RegisterMode,
  SampleInfo,
  VoiceProfileDTO,
} from "./types";

type ActiveView = "overview" | "studio" | "voice";
type ThemeMode = "light" | "dark";

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

const REFERENCE_KEYS: { label: string; midi: number; zone: string }[] = [
  { label: "C3", midi: 48, zone: "Male Low" },
  { label: "F3", midi: 53, zone: "Low" },
  { label: "G3", midi: 55, zone: "Female Low" },
  { label: "C4", midi: 60, zone: "Middle C" },
  { label: "E4", midi: 64, zone: "Mid" },
  { label: "G4", midi: 67, zone: "Bridge" },
  { label: "C5", midi: 72, zone: "High" },
  { label: "E5", midi: 76, zone: "Head Voice" },
  { label: "G5", midi: 79, zone: "Upper Head" },
];

let refAudioCtx: AudioContext | null = null;
function playReferencePitch(midi: number): void {
  try {
    if (!refAudioCtx) refAudioCtx = new AudioContext();
    if (refAudioCtx.state === "suspended") refAudioCtx.resume();
    const now = refAudioCtx.currentTime;
    const osc = refAudioCtx.createOscillator();
    const gain = refAudioCtx.createGain();
    osc.type = "triangle";
    osc.frequency.value = 440 * Math.pow(2, (midi - 69) / 12);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.22, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.9);
    osc.connect(gain);
    gain.connect(refAudioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.95);
  } catch {
    // ignore audio block
  }
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>("light");
  const [view, setView] = useState<ActiveView>("overview");
  const [scrolled, setScrolled] = useState(false);

  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [profiles, setProfiles] = useState<VoiceProfileDTO[]>([]);

  // Melody & Analysis State
  const [melody, setMelody] = useState<MelodySummaryDTO | null>(null);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);
  const [allowTopLine, setAllowTopLine] = useState(false);
  const [audioMode, setAudioMode] = useState<"full_song" | "dry_vocal">("full_song");
  const [leadStrategy, setLeadStrategy] = useState<"dominant" | "top_line">("dominant");
  const [smoothing, setSmoothing] = useState<"vocal_smooth" | "balanced" | "detailed">(
    "vocal_smooth"
  );
  const [extractorBackend, setExtractorBackend] = useState<"torchcrepe_neural" | "librosa_pyin">(
    "torchcrepe_neural"
  );
  const [previewRev, setPreviewRev] = useState(0);
  const [keyOverride, setKeyOverride] = useState("");
  const [chordMode, setChordMode] = useState<ChordMode>("suggested_override");
  const [manualChordsText, setManualChordsText] = useState("C, G, Am, F");
  const [chordOverrides, setChordOverrides] = useState<Record<number, string>>({});

  // Harmony Generation Settings
  const [numHarmonies, setNumHarmonies] = useState(2);
  const [style, setStyle] = useState<HarmonyStyle>("pop_warm");
  const [registerMode, setRegisterMode] = useState<RegisterMode>("above_and_below");
  const [sustainSamePitch, setSustainSamePitch] = useState(true);
  const [synthEngine, setSynthEngine] = useState<
    "auto" | "real_vocal_harmonizer" | "vocal_timbre_dsp" | "piano_dsp"
  >("auto");
  const [selectedProfileId, setSelectedProfileId] = useState<string>("");

  // Generated Studio Result
  const [result, setResult] = useState<HarmonyGenerateResponse | null>(null);
  const [mixer, setMixer] = useState<TrackMixerState[]>([]);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playheadSec, setPlayheadSec] = useState(0);
  const [audioReady, setAudioReady] = useState(false);

  // Voice Profile & Phase 3B Dataset Prep Form
  const [vpName, setVpName] = useState("");
  const [vpFile, setVpFile] = useState<File | null>(null);
  const [dsName, setDsName] = useState("my_voice_40k");
  const [dsFiles, setDsFiles] = useState<File[]>([]);
  const [dsReport, setDsReport] = useState<DatasetAuditDTO | null>(null);

  // UI Status
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const playerRef = useRef<MultiTrackPlayer>(new MultiTrackPlayer());

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 18);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    fetchSamples().then(setSamples).catch(() => {});
    fetchVoiceProfiles().then(setProfiles).catch(() => {});
    return () => {
      playerRef.current.stop();
    };
  }, []);

  const switchView = (next: ActiveView) => {
    setView(next);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const applyNewMelody = (data: MelodySummaryDTO, sampleId: string | null) => {
    playerRef.current.stop();
    setMelody(data);
    setActiveSampleId(sampleId);
    setResult(null);
    setAudioReady(false);
    setChordOverrides({});
    setKeyOverride("");
    setManualChordsText(data.chords.map((c) => c.symbol).join(", "));
    setToast(`Loaded ${data.source_name} · ${data.note_count} notes · ${data.key.label}`);
    setError(null);
    setView("studio");
  };

  const handleUploadMedia = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setError(null);
    setToast(
      audioMode === "full_song" && !/\.midi?$/i.test(file.name)
        ? `Separating vocals with Demucs & extracting melody for "${file.name}" (15–35s on CPU)...`
        : `Processing "${file.name}" (extracting audio & melody)...`
    );
    try {
      const data = await uploadMedia(file, {
        allowTopLine,
        audioMode,
        leadStrategy,
        smoothing,
      });
      setPreviewRev((r) => r + 1);
      applyNewMelody(data, null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  };

  const handleReextract = async (
    nextStrategy: "dominant" | "top_line",
    nextSmoothing: "vocal_smooth" | "balanced" | "detailed",
    nextBackend: "torchcrepe_neural" | "librosa_pyin" = extractorBackend
  ) => {
    if (!melody) return;
    setLeadStrategy(nextStrategy);
    setSmoothing(nextSmoothing);
    setExtractorBackend(nextBackend);
    setBusy(true);
    setError(null);
    try {
      const updated = await reextractMelody(
        melody.project_id,
        nextStrategy,
        nextSmoothing,
        nextBackend
      );
      setPreviewRev((r) => r + 1);
      applyNewMelody(updated, null);
      setToast(
        `Updated lead melody (${nextBackend === "torchcrepe_neural" ? "Neural CREPE" : "pYIN"} · ${nextSmoothing.replace("_", " ")} · ${updated.note_count} notes).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Re-extraction failed");
    } finally {
      setBusy(false);
    }
  };

  const handleLoadSample = async (sampleId: string) => {
    setBusy(true);
    setError(null);
    try {
      const data = await loadSample(sampleId);
      applyNewMelody(data, sampleId);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load sample");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveEditedNotes = async (
    editedNotes: { pitch: number; start_time: number; duration: number; velocity: number }[]
  ) => {
    if (!melody) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await updateProjectNotes(melody.project_id, editedNotes);
      setPreviewRev((r) => r + 1);
      applyNewMelody(updated, activeSampleId);
      setToast(
        `Saved ${updated.note_count} edited lead notes · Updated key (${updated.key.label}) & Piano preview.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save edited notes");
    } finally {
      setBusy(false);
    }
  };

  const handleGenerate = async () => {
    if (!melody) return;
    setBusy(true);
    setError(null);
    setToast("Composing joint multi-voice harmony & rendering studio tracks...");
    try {
      const manualList = manualChordsText
        .split(/[,\s]+/)
        .map((s) => s.trim())
        .filter(Boolean);

      const gen = await generateHarmonies(melody.project_id, {
        num_harmonies: numHarmonies,
        style,
        register_mode: registerMode,
        sustain_same_pitch: sustainSamePitch,
        synth_engine: synthEngine,
        voice_profile_id: selectedProfileId || undefined,
        include_accompaniment: true,
        key_override: keyOverride.trim() || undefined,
        chord_mode: chordMode,
        manual_chords: chordMode === "manual" ? manualList : undefined,
        chord_overrides:
          chordMode === "suggested_override" && Object.keys(chordOverrides).length > 0
            ? chordOverrides
            : undefined,
      });

      setResult(gen);
      const initialMixer: TrackMixerState[] = gen.tracks.map((tr) => ({
        volume: tr.role === "lead" ? 1.0 : tr.role === "accompaniment" ? 0.72 : 0.78,
        muted: false,
        solo: false,
      }));
      setMixer(initialMixer);

      await playerRef.current.loadTracks(
        gen.tracks.map((t) => t.wav_url),
        initialMixer,
        (sec, playing) => {
          setPlayheadSec(sec);
          setIsPlaying(playing);
        }
      );
      setAudioReady(true);
      setToast(`${gen.tracks.length} studio tracks ready (${gen.engine_label}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Generation failed");
    } finally {
      setBusy(false);
    }
  };

  const updateTrackMixer = (idx: number, patch: Partial<TrackMixerState>) => {
    setMixer((prev) => {
      const next = prev.map((m, i) => (i === idx ? { ...m, ...patch } : m));
      playerRef.current.updateMixer(next);
      return next;
    });
  };

  const handleTogglePlay = async () => {
    if (!audioReady) return;
    if (isPlaying) {
      playerRef.current.stop();
      setIsPlaying(false);
    } else {
      await playerRef.current.play();
    }
  };

  const handleExportCustomWav = async () => {
    if (!result) return;
    setBusy(true);
    try {
      const anySolo = mixer.some((m) => m.solo);
      const effectiveMutes = mixer.map((m) => m.muted || (anySolo && !m.solo));
      const blob = await exportCustomMix(
        result.project_id,
        mixer.map((m) => m.volume),
        effectiveMutes
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${melody?.source_name.replace(/\.[^.]+$/i, "") || "harmony"}_mix.wav`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : "WAV export failed");
    } finally {
      setBusy(false);
    }
  };

  const runDatasetPreparation = async (datasetName: string, files: File[]) => {
    if (files.length === 0) return;
    setBusy(true);
    setError(null);
    setToast("Slicing dry vocals (40 kHz), auditing pitch coverage, and packaging dataset.zip...");
    try {
      const report = await prepareRvcDataset(datasetName.trim() || "my_voice_40k", files);
      setDsReport(report);
      fetchVoiceProfiles().then(setProfiles).catch(() => {});
      if (report.profile_id) {
        setSelectedProfileId(report.profile_id);
      }
      setToast(
        `Prepared ${report.slice_count} vocal slices (${report.total_duration_sec}s · Safe range: ${report.comfortable_min_note}–${report.comfortable_max_note}).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Dataset preparation failed");
    } finally {
      setBusy(false);
    }
  };

  const handlePrepareDataset = async (e: React.FormEvent) => {
    e.preventDefault();
    await runDatasetPreparation(dsName, dsFiles);
  };

  const handleCreateVoiceProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!vpFile || !vpName.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const created = await createVoiceProfile(vpName.trim(), vpFile);
      setProfiles((prev) => [...prev, created]);
      setVpName("");
      setVpFile(null);
      setToast(`Saved authorized sample for "${created.name}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save voice profile");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page-root">
      {/* Apple-style Minimalist Sticky Navigation */}
      <header className={scrolled ? "apple-nav scrolled" : "apple-nav"}>
        <div className="nav-inner">
          <button className="brand" onClick={() => switchView("overview")}>
            <span className="brand-dot" />
            <span>Harmony</span>
          </button>

          <nav className="nav-links" aria-label="Primary">
            <button
              className={view === "overview" ? "nav-link active" : "nav-link"}
              onClick={() => switchView("overview")}
            >
              Overview
            </button>
            <button
              className={view === "studio" ? "nav-link active" : "nav-link"}
              onClick={() => switchView("studio")}
            >
              Studio
            </button>
            <button
              className={view === "voice" ? "nav-link active" : "nav-link"}
              onClick={() => switchView("voice")}
            >
              Voice Profile
            </button>
          </nav>

          <div className="nav-right">
            <button
              type="button"
              className="theme-pill"
              onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
              title="Switch Light / Pro Dark"
            >
              {theme === "light" ? "Pro Dark" : "Pure Light"}
            </button>
            <button
              type="button"
              className="nav-cta"
              onClick={() => switchView("studio")}
            >
              Launch Studio
            </button>
          </div>
        </div>
      </header>

      {/* OVERVIEW — Authentic Apple.com Scroll-Choreographed Story */}
      {view === "overview" && (
        <main className="overview-flow">
          {/* Full-Viewport Keynote Hero with Mouse-Reactive Harmonic Wave */}
          <section className="hero-stage">
            <HarmonicWaveHero theme={theme} />
            <div className="hero-content">
              <p className="hero-kicker">Harmony Studio</p>
              <h1 className="hero-headline">
                One melody.
                <br />
                <span className="hero-sub-ink">Effortless harmony.</span>
              </h1>
              <p className="hero-lead">
                Drop in a song, a vocal recording, a music video, or MIDI. Hear intelligent
                multi-voice harmonies arranged in seconds—running completely on your machine.
              </p>
              <div className="hero-cta-row">
                <button className="btn-primary-pill" onClick={() => switchView("studio")}>
                  Open Studio
                </button>
                <button
                  className="btn-outline-pill"
                  disabled={busy}
                  onClick={() => handleLoadSample("pop_progression")}
                >
                  Try Pop Chorus Demo
                </button>
              </div>
              <div className="scroll-hint" aria-hidden="true">
                <span>Move cursor across the wave · Scroll to explore</span>
                <span className="scroll-chevron">↓</span>
              </div>
            </div>
          </section>

          {/* Scroll Chapter 1 */}
          <section className="story-band">
            <div className="story-inner">
              <Reveal>
                <p className="chapter-eyebrow">01 · JOINT MULTI-VOICE ENGINE</p>
                <h2 className="chapter-title">
                  Every voice listens
                  <br />
                  to every other voice.
                </h2>
                <p className="chapter-copy">
                  Instead of mechanically copying your melody a fixed third below, our dynamic
                  programming solver evaluates all harmony parts together—balancing smooth voice
                  leading, chord-tone richness, vocal range, and zero parallel fifths.
                </p>
              </Reveal>

              <div className="metric-trio">
                <Reveal delayMs={80}>
                  <SpotlightCard className="story-tile">
                    <span className="tile-big">0</span>
                    <span className="tile-title">Parallel Fifths &amp; Crossings</span>
                    <p>Enforced jointly across Lead and every harmony voice pair.</p>
                  </SpotlightCard>
                </Reveal>
                <Reveal delayMs={180}>
                  <SpotlightCard className="story-tile">
                    <span className="tile-big">3</span>
                    <span className="tile-title">Chord &amp; Style Modes</span>
                    <p>Auto, Manual, or AI Override across Pop, Classical, and Jazz.</p>
                  </SpotlightCard>
                </Reveal>
                <Reveal delayMs={280}>
                  <SpotlightCard className="story-tile">
                    <span className="tile-big">100%</span>
                    <span className="tile-title">Local On-Device Compute</span>
                    <p>Zero cloud tokens. Private audio processing on your own hardware.</p>
                  </SpotlightCard>
                </Reveal>
              </div>
            </div>
          </section>

          {/* Scroll Chapter 2 */}
          <section className="story-band alt">
            <div className="story-inner split">
              <Reveal>
                <p className="chapter-eyebrow">02 · MULTI-MODAL INGESTION</p>
                <h2 className="chapter-title">
                  Sing anything.
                  <br />
                  Edit every note.
                </h2>
                <p className="chapter-copy">
                  Upload MP3, WAV, MP4 music videos, or MIDI. Demucs isolates the lead vocal from
                  full mixes, TorchCREPE tracks pitch smoothly, and our interactive Piano Roll lets
                  you fine-tune any note by ear before composing harmonies.
                </p>
                <div className="chapter-link-row">
                  <button className="text-link" onClick={() => switchView("studio")}>
                    Upload your own recording ›
                  </button>
                </div>
              </Reveal>

              <Reveal delayMs={140}>
                <SpotlightCard className="pipeline-card">
                  <div className="pipe-step">
                    <span className="pipe-num">01</span>
                    <div>
                      <strong>FFmpeg Extraction</strong>
                      <span>MP4 / MP3 / WAV normalized to 44.1 kHz studio PCM</span>
                    </div>
                  </div>
                  <div className="pipe-step">
                    <span className="pipe-num">02</span>
                    <div>
                      <strong>Demucs Vocal Separation</strong>
                      <span>Clean vocal &amp; accompaniment stems on E: drive weights</span>
                    </div>
                  </div>
                  <div className="pipe-step">
                    <span className="pipe-num">03</span>
                    <div>
                      <strong>TorchCREPE Neural F0 + Editor</strong>
                      <span>Key-aware melody stabilization with click-and-drag refinement</span>
                    </div>
                  </div>
                </SpotlightCard>
              </Reveal>
            </div>
          </section>

          {/* Scroll Chapter 3 */}
          <section className="story-band">
            <div className="story-inner center">
              <Reveal>
                <p className="chapter-eyebrow">03 · PRO MULTI-TRACK STUDIO</p>
                <h2 className="chapter-title">
                  Mix, solo, and export
                  <br />
                  in studio quality.
                </h2>
                <p className="chapter-copy center-copy">
                  Audition Real Voice Harmonizer, Vocal Choir Timbre Match, or Acoustic Piano
                  alongside the original accompaniment. Solo any part, sculpt levels in real time,
                  and export synchronized WAV mixes and multi-track MIDI.
                </p>
                <div className="hero-cta-row">
                  <button className="btn-primary-pill" onClick={() => switchView("studio")}>
                    Enter Harmony Studio
                  </button>
                  <button className="btn-outline-pill" onClick={() => switchView("voice")}>
                    Manage Voice Profiles
                  </button>
                </div>
              </Reveal>
            </div>
          </section>
        </main>
      )}

      {/* VOICE PROFILE VIEW */}
      {view === "voice" && (
        <main className="workspace-container">
          {error && <div className="notice error">{error}</div>}
          {toast && !error && <div className="notice info">{toast}</div>}

          <Reveal>
            <div className="workspace-head">
              <p className="chapter-eyebrow">VOICE PROFILES · PHASE 3</p>
              <h1>Personal Voice Modeling</h1>
              <p>
                Upload dry, authorized vocal recordings for spectral timbre matching today and
                custom RVC v2 voice-model training in Phase 3B.
              </p>
            </div>
          </Reveal>

          {/* Standard Singer Recording Guide (with clickable pitch references) */}
          <Reveal delayMs={40}>
            <SpotlightCard className="studio-surface">
              <div className="card-header">
                <div>
                  <span className="step-label">STANDARD SINGER RECORDING PROTOCOL · ~6–8 MIN</span>
                  <h2>How to Record Your Voice Honestly</h2>
                </div>
              </div>
              <p className="confirm-note">
                Do not just sing random clips. Follow these 4 steps in a quiet room (no speaker
                backing music, mic 15–20 cm away).{" "}
                <strong>
                  Never force high notes that crack or low notes that lose pitch
                </strong>{" "}
                — stopping at your honest limit lets Harmony Studio lock future harmonies safely
                inside your natural range.
              </p>

              <div className="guide-grid">
                <div className="guide-step">
                  <span className="pipe-num">01 · ~1 MIN</span>
                  <strong>Vocal Range Calibration</strong>
                  <p>
                    Sing slow 5-note scales descending on &ldquo;Ah&rdquo; until your lowest
                    comfortable chest note, then ascending on &ldquo;Oo / Ah&rdquo; into
                    comfortable head voice. Stop honestly before straining.
                  </p>
                </div>
                <div className="guide-step">
                  <span className="pipe-num">02 · ~1.5 MIN</span>
                  <strong>Sustained Vowels</strong>
                  <p>
                    Hold 3–4 second steady notes on <b>Ah · Eh · Ee · Oh · Oo</b> across Low, Mid,
                    and High zones (both straight tone and natural vibrato) for smooth harmony pads.
                  </p>
                </div>
                <div className="guide-step">
                  <span className="pipe-num">03 · ~1.5 MIN</span>
                  <strong>Register Bridges &amp; Dynamics</strong>
                  <p>
                    Sing smooth <code>1–3–5–8–5–3–1</code> arpeggios crossing your chest-to-head
                    bridge, plus both soft/breathy (mp) and full (mf) phrases.
                  </p>
                </div>
                <div className="guide-step">
                  <span className="pipe-num">04 · ~3–4 MIN</span>
                  <strong>Natural A Cappella Songs</strong>
                  <p>
                    Sing 2–3 contrasting songs a cappella (headphones only if needed), pausing ~1s
                    between phrases for clean 40 kHz slicing.
                  </p>
                </div>
              </div>

              <div className="ref-pitch-bar">
                <span className="spec-k">TAP REFERENCE PITCHES TO FIND YOUR HONEST LIMITS</span>
                <div className="ref-key-row">
                  {REFERENCE_KEYS.map((k) => (
                    <button
                      key={k.midi}
                      type="button"
                      className="ref-key-btn"
                      onClick={() => playReferencePitch(k.midi)}
                    >
                      <strong>{k.label}</strong>
                      <span>{k.zone}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="recorder-section">
                <span className="spec-k">DIRECT BROWSER VOCAL RECORDER (UNCOMPRESSED WAV)</span>
                <VocalRecorder busy={busy} onAnalyzeTakes={runDatasetPreparation} />
              </div>
            </SpotlightCard>
          </Reveal>

          <Reveal delayMs={80}>
            <SpotlightCard className="studio-surface">
              <form className="voice-upload-form" onSubmit={handleCreateVoiceProfile}>
                <input
                  className="apple-input"
                  type="text"
                  placeholder="Profile name (e.g. My Lead Vocal)"
                  value={vpName}
                  onChange={(e) => setVpName(e.target.value)}
                  required
                />
                <label className="apple-file-pill">
                  <span>{vpFile ? vpFile.name : "Choose WAV / MP3 / FLAC"}</span>
                  <input
                    type="file"
                    accept=".wav,.mp3,.flac,.m4a"
                    onChange={(e) => setVpFile(e.target.files?.[0] || null)}
                    hidden
                  />
                </label>
                <button type="submit" className="btn-primary-pill sm" disabled={busy || !vpFile}>
                  Save Sample
                </button>
              </form>

              <div className="profile-grid">
                {profiles.map((p) => (
                  <div key={p.profile_id} className="profile-tile">
                    <div className="profile-top">
                      <h4>{p.name}</h4>
                      <span className="pill-tag">
                        {p.comfortable_range_label
                          ? `Safe Range: ${p.comfortable_range_label}`
                          : p.is_trained
                            ? "SVS Ready"
                            : "Reference Ready"}
                      </span>
                    </div>
                    <p>{p.note}</p>
                    {p.sample_files.length > 0 && (
                      <div className="profile-files">Samples: {p.sample_files.join(", ")}</div>
                    )}
                  </div>
                ))}
              </div>
            </SpotlightCard>
          </Reveal>

          {/* Phase 3B: Colab RVC v2 Dataset Preprocessor */}
          <Reveal delayMs={140}>
            <SpotlightCard className="studio-surface" >
              <div className="card-header">
                <div>
                  <span className="step-label">PHASE 3B · COLAB GPU TRAINING PREP</span>
                  <h2>Prepare Dry-Vocal Dataset (.zip)</h2>
                </div>
              </div>
              <p className="confirm-note">
                Upload 5–10 minutes of dry self-recorded (or artist-authorized) singing covering
                your low, mid, and high (head-voice) registers. We automatically filter rumble,
                slice into 1.5–8s 40 kHz clips, audit your vocal range, and package{" "}
                <code>dataset.zip</code> for <code>training/rvc_v2_colab_train.ipynb</code>.
              </p>

              <form className="voice-upload-form" onSubmit={handlePrepareDataset}>
                <input
                  className="apple-input"
                  type="text"
                  placeholder="Model name (e.g. my_voice_40k)"
                  value={dsName}
                  onChange={(e) => setDsName(e.target.value)}
                  required
                />
                <label className="apple-file-pill">
                  <span>
                    {dsFiles.length > 0
                      ? `${dsFiles.length} file(s) selected`
                      : "Select 1+ Dry Vocal Files (.wav/.mp3/.m4a/.mp4)"}
                  </span>
                  <input
                    type="file"
                    accept=".wav,.mp3,.m4a,.flac,.mp4"
                    multiple
                    onChange={(e) => setDsFiles(Array.from(e.target.files || []))}
                    hidden
                  />
                </label>
                <button
                  type="submit"
                  className="btn-primary-pill sm"
                  disabled={busy || dsFiles.length === 0}
                >
                  {busy ? "Processing..." : "Prepare & Audit Dataset"}
                </button>
              </form>

              {dsReport && (
                <div className="dataset-result">
                  <div className="telemetry-strip">
                    <div className="stat-tile">
                      <span className="stat-num">{dsReport.slice_count}</span>
                      <span className="stat-lbl">40k Slices</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">{dsReport.total_duration_sec}s</span>
                      <span className="stat-lbl">Usable Singing</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">
                        {dsReport.comfortable_min_note}–{dsReport.comfortable_max_note}
                      </span>
                      <span className="stat-lbl">Safe Harmony Range (Locked)</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">
                        {dsReport.min_note}–{dsReport.max_note}
                      </span>
                      <span className="stat-lbl">Full Span ({dsReport.pitch_span_semitones} st)</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">{dsReport.register_coverage}</span>
                      <span className="stat-lbl">Register Coverage</span>
                    </div>
                  </div>

                  {dsReport.warnings.length > 0 && (
                    <div className="notice info">
                      {dsReport.warnings.map((w, i) => (
                        <div key={i}>• {w}</div>
                      ))}
                    </div>
                  )}

                  <a className="btn-primary-pill sm" href={dsReport.download_url} download>
                    Download {dsReport.dataset_name}_rvc_dataset.zip for Colab
                  </a>
                </div>
              )}
            </SpotlightCard>
          </Reveal>
        </main>
      )}

      {/* STUDIO WORKSPACE */}
      {view === "studio" && (
        <main className="workspace-container">
          {error && <div className="notice error">{error}</div>}
          {toast && !error && <div className="notice info">{toast}</div>}

          <Reveal>
            <div className="workspace-head compact">
              <p className="chapter-eyebrow">HARMONY STUDIO</p>
              <h1>Create your arrangement.</h1>
            </div>
          </Reveal>

          <div className="view-stack">
            {/* Step 1: Unified Multi-Modal Input */}
            <Reveal delayMs={40}>
              <SpotlightCard className="studio-surface">
                <div className="card-header">
                  <div>
                    <span className="step-label">STEP 1 · MP3 / WAV / MP4 / MIDI</span>
                    <h2>Melody Source</h2>
                  </div>
                  <div className="input-mode-controls">
                    <div className="segmented-control compact-seg">
                      <button
                        type="button"
                        className={audioMode === "full_song" ? "seg-btn active" : "seg-btn"}
                        onClick={() => setAudioMode("full_song")}
                      >
                        Full Song
                      </button>
                      <button
                        type="button"
                        className={audioMode === "dry_vocal" ? "seg-btn active" : "seg-btn"}
                        onClick={() => setAudioMode("dry_vocal")}
                      >
                        Dry Vocal
                      </button>
                    </div>
                    <label className="toggle-inline">
                      <input
                        type="checkbox"
                        checked={allowTopLine}
                        onChange={(e) => setAllowTopLine(e.target.checked)}
                      />
                      <span>MIDI top-line</span>
                    </label>
                  </div>
                </div>

                <div className="melody-grid">
                  <label className="dropzone">
                    <span className="dropzone-icon">♪</span>
                    <strong>Upload Song, Video, or MIDI</strong>
                    <span>.mp3 · .wav · .mp4 · .mid</span>
                    <input
                      type="file"
                      accept=".mid,.midi,.wav,.mp3,.mp4"
                      onChange={handleUploadMedia}
                      hidden
                    />
                  </label>

                  <div className="preset-grid">
                    {samples.map((s) => (
                      <button
                        key={s.sample_id}
                        type="button"
                        disabled={busy}
                        className={
                          activeSampleId === s.sample_id ? "preset-card active" : "preset-card"
                        }
                        onClick={() => handleLoadSample(s.sample_id)}
                      >
                        <div className="preset-title">{s.title}</div>
                        <div className="preset-meta">
                          <span>{s.bpm} BPM</span>
                          <span>·</span>
                          <span>{s.suggested_chords.join(" – ")}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                {melody && (
                  <div className="spec-bar">
                    <div>
                      <span className="spec-k">FILE</span>
                      <span className="spec-v">{melody.source_name}</span>
                    </div>
                    <div>
                      <span className="spec-k">NOTES</span>
                      <span className="spec-v">{melody.note_count}</span>
                    </div>
                    <div>
                      <span className="spec-k">TEMPO</span>
                      <span className="spec-v">{melody.primary_bpm} BPM</span>
                    </div>
                    <div>
                      <span className="spec-k">METER</span>
                      <span className="spec-v">{melody.time_signature.join("/")}</span>
                    </div>
                    <div>
                      <span className="spec-k">DURATION</span>
                      <span className="spec-v">{melody.total_duration_sec}s</span>
                    </div>
                    <div>
                      <span className="spec-k">DETECTED KEY</span>
                      <span className="spec-v accent">
                        {melody.key.label} ({Math.round(melody.key.confidence * 100)}%)
                      </span>
                    </div>
                  </div>
                )}
              </SpotlightCard>
            </Reveal>

            {/* Step 1.5: Lead Vocal Confirmation + Interactive Editor */}
            {melody && melody.ingestion?.needs_confirmation && (
              <Reveal>
                <SpotlightCard className="studio-surface confirm-surface">
                  <div className="card-header">
                    <div>
                      <span className="step-label">
                        LEAD VOCAL CONFIRMATION · {melody.ingestion.source_format.toUpperCase()} →{" "}
                        {melody.ingestion.extractor_id}
                      </span>
                      <h2>Verify &amp; Edit Lead Melody</h2>
                    </div>
                    <div className="input-mode-controls">
                      <div className="segmented-control compact-seg">
                        <button
                          type="button"
                          disabled={busy}
                          className={
                            melody.ingestion?.extractor_id === "torchcrepe_neural"
                              ? "seg-btn active"
                              : "seg-btn"
                          }
                          onClick={() =>
                            handleReextract(leadStrategy, smoothing, "torchcrepe_neural")
                          }
                        >
                          Neural F0
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          className={
                            melody.ingestion?.extractor_id === "librosa_pyin"
                              ? "seg-btn active"
                              : "seg-btn"
                          }
                          onClick={() => handleReextract(leadStrategy, smoothing, "librosa_pyin")}
                        >
                          pYIN
                        </button>
                      </div>
                      <div className="segmented-control compact-seg">
                        {(
                          [
                            ["vocal_smooth", "Vocal Smooth"],
                            ["balanced", "Balanced"],
                            ["detailed", "Detailed"],
                          ] as const
                        ).map(([val, lbl]) => (
                          <button
                            key={val}
                            type="button"
                            disabled={busy}
                            className={
                              melody.ingestion?.smoothing === val ? "seg-btn active" : "seg-btn"
                            }
                            onClick={() => handleReextract(leadStrategy, val, extractorBackend)}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                      <div className="segmented-control compact-seg">
                        <button
                          type="button"
                          disabled={busy}
                          className={
                            melody.ingestion.lead_strategy === "dominant"
                              ? "seg-btn active"
                              : "seg-btn"
                          }
                          onClick={() => handleReextract("dominant", smoothing, extractorBackend)}
                        >
                          Dominant
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          className={
                            melody.ingestion.lead_strategy === "top_line"
                              ? "seg-btn active"
                              : "seg-btn"
                          }
                          onClick={() => handleReextract("top_line", smoothing, extractorBackend)}
                        >
                          Top-Line
                        </button>
                      </div>
                    </div>
                  </div>

                  {melody.ingestion.separator_note && (
                    <p className="confirm-note">{melody.ingestion.separator_note}</p>
                  )}

                  <div className="audition-pair">
                    {melody.ingestion.vocal_stem_url && (
                      <div className="audition-box">
                        <span className="spec-k">
                          {melody.ingestion.separated
                            ? "SEPARATED VOCALS (DEMUCS)"
                            : "EXTRACTED AUDIO"}
                        </span>
                        <audio
                          controls
                          src={`${melody.ingestion.vocal_stem_url}?t=${melody.project_id}`}
                        />
                      </div>
                    )}
                    {melody.ingestion.accompaniment_stem_url && (
                      <div className="audition-box">
                        <span className="spec-k">SEPARATED ACCOMPANIMENT (NO VOCALS)</span>
                        <audio
                          controls
                          src={`${melody.ingestion.accompaniment_stem_url}?t=${melody.project_id}`}
                        />
                      </div>
                    )}
                    {melody.ingestion.extracted_preview_url && (
                      <div className="audition-box">
                        <span className="spec-k">EXTRACTED LEAD MELODY (PIANO PREVIEW)</span>
                        <audio
                          controls
                          key={previewRev}
                          src={`${melody.ingestion.extracted_preview_url}?v=${previewRev}`}
                        />
                      </div>
                    )}
                  </div>

                  <div className="editor-section">
                    <span className="spec-k">INTERACTIVE LEAD MELODY EDITOR</span>
                    <LeadPianoRollEditor
                      initialNotes={melody.notes}
                      chords={melody.chords}
                      totalDurationSec={melody.total_duration_sec}
                      saving={busy}
                      onSave={handleSaveEditedNotes}
                    />
                  </div>
                </SpotlightCard>
              </Reveal>
            )}

            {/* Step 2: Harmonic Arrangement */}
            {melody && (
              <Reveal>
                <SpotlightCard className="studio-surface">
                  <div className="card-header">
                    <div>
                      <span className="step-label">STEP 2</span>
                      <h2>Harmonic Arrangement</h2>
                    </div>
                    <div className="key-override-box">
                      <span>Key Override</span>
                      <input
                        className="apple-input compact"
                        type="text"
                        placeholder={melody.key.label}
                        value={keyOverride}
                        onChange={(e) => setKeyOverride(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="settings-matrix">
                    <div className="setting-group">
                      <span className="setting-label">Chord Mode</span>
                      <div className="segmented-control">
                        {(
                          [
                            ["suggested_override", "AI + Override"],
                            ["auto", "Auto"],
                            ["manual", "Manual"],
                          ] as const
                        ).map(([val, label]) => (
                          <button
                            key={val}
                            type="button"
                            className={chordMode === val ? "seg-btn active" : "seg-btn"}
                            onClick={() => setChordMode(val)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="setting-group">
                      <span className="setting-label">Harmony Style</span>
                      <div className="segmented-control">
                        {(
                          [
                            ["pop_warm", "Pop Warm"],
                            ["classical_choral", "Classical"],
                            ["jazz_rich", "Jazz Rich"],
                          ] as const
                        ).map(([val, label]) => (
                          <button
                            key={val}
                            type="button"
                            className={style === val ? "seg-btn active" : "seg-btn"}
                            onClick={() => setStyle(val)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="setting-group">
                      <span className="setting-label">Harmony Parts</span>
                      <div className="segmented-control">
                        {[1, 2, 3, 4].map((n) => (
                          <button
                            key={n}
                            type="button"
                            className={numHarmonies === n ? "seg-btn active" : "seg-btn"}
                            onClick={() => setNumHarmonies(n)}
                          >
                            {n}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="setting-group">
                      <span className="setting-label">Register</span>
                      <div className="segmented-control">
                        <button
                          type="button"
                          className={registerMode === "above_and_below" ? "seg-btn active" : "seg-btn"}
                          onClick={() => setRegisterMode("above_and_below")}
                        >
                          High &amp; Low
                        </button>
                        <button
                          type="button"
                          className={registerMode === "below_lead" ? "seg-btn active" : "seg-btn"}
                          onClick={() => setRegisterMode("below_lead")}
                        >
                          Below Lead
                        </button>
                      </div>
                    </div>

                    <div className="setting-group">
                      <span className="setting-label">Harmony Phrasing</span>
                      <div className="segmented-control">
                        <button
                          type="button"
                          className={sustainSamePitch ? "seg-btn active" : "seg-btn"}
                          onClick={() => setSustainSamePitch(true)}
                        >
                          Sustained Legato
                        </button>
                        <button
                          type="button"
                          className={!sustainSamePitch ? "seg-btn active" : "seg-btn"}
                          onClick={() => setSustainSamePitch(false)}
                        >
                          Follow Lead
                        </button>
                      </div>
                    </div>

                    <div className="setting-group">
                      <span className="setting-label">Voice / Audio Engine</span>
                      <div className="segmented-control">
                        {(
                          [
                            ["auto", "Auto"],
                            ["real_vocal_harmonizer", "Real Voice"],
                            ["vocal_timbre_dsp", "Vocal Choir"],
                            ["piano_dsp", "Piano"],
                          ] as const
                        ).map(([val, lbl]) => (
                          <button
                            key={val}
                            type="button"
                            className={synthEngine === val ? "seg-btn active" : "seg-btn"}
                            onClick={() => setSynthEngine(val)}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="setting-group">
                      <span className="setting-label">
                        Singer Profile (Locks Safe Harmony Range)
                      </span>
                      <select
                        className="apple-input"
                        value={selectedProfileId}
                        onChange={(e) => setSelectedProfileId(e.target.value)}
                      >
                        <option value="">Auto Range (No Singer Lock)</option>
                        {profiles
                          .filter((p) => p.sample_files.length > 0 || p.comfortable_range_label)
                          .map((p) => (
                            <option key={p.profile_id} value={p.profile_id}>
                              {p.name}
                              {p.comfortable_range_label
                                ? ` · Safe Range ${p.comfortable_range_label}`
                                : ""}
                            </option>
                          ))}
                      </select>
                    </div>
                  </div>

                  {chordMode === "manual" && (
                    <div className="manual-input-wrap">
                      <span className="setting-label">Bar-by-Bar Chord Progression</span>
                      <input
                        className="apple-input"
                        type="text"
                        placeholder="C, G, Am, F"
                        value={manualChordsText}
                        onChange={(e) => setManualChordsText(e.target.value)}
                      />
                    </div>
                  )}

                  {chordMode === "suggested_override" && (
                    <div className="chord-timeline">
                      {melody.chords.map((ch) => (
                        <div key={ch.bar_index} className="chord-tile">
                          <div className="chord-tile-top">
                            <span>Bar {ch.bar_index + 1}</span>
                            <span>{Math.round(ch.confidence * 100)}%</span>
                          </div>
                          <input
                            className="chord-symbol-input"
                            type="text"
                            value={chordOverrides[ch.bar_index] ?? ch.symbol}
                            onChange={(e) =>
                              setChordOverrides((prev) => ({
                                ...prev,
                                [ch.bar_index]: e.target.value,
                              }))
                            }
                          />
                          {ch.alternatives.length > 0 && (
                            <div className="chord-alts">
                              {ch.alternatives.map((alt) => (
                                <button
                                  key={alt}
                                  type="button"
                                  className="alt-chip"
                                  onClick={() =>
                                    setChordOverrides((prev) => ({
                                      ...prev,
                                      [ch.bar_index]: alt,
                                    }))
                                  }
                                >
                                  {alt}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="generate-footer">
                    <button
                      className="btn-primary-pill"
                      disabled={busy}
                      onClick={handleGenerate}
                    >
                      {busy ? "Composing..." : "Generate Joint Harmonies"}
                    </button>
                  </div>
                </SpotlightCard>
              </Reveal>
            )}

            {/* Step 3: Pro Multi-Track Studio */}
            {result && (
              <Reveal>
                <SpotlightCard className="studio-surface">
                  <div className="studio-top-bar">
                    <div className="transport-cluster">
                      <button
                        className={isPlaying ? "play-circle playing" : "play-circle"}
                        disabled={!audioReady}
                        onClick={handleTogglePlay}
                        aria-label={isPlaying ? "Stop" : "Play"}
                      >
                        {isPlaying ? "■" : "▶"}
                      </button>
                      <div>
                        <span className="step-label">
                          STEP 3 · MULTI-TRACK STUDIO · {result.engine_label}
                        </span>
                        <div className="timecode">
                          {formatTime(playheadSec)}{" "}
                          <span>/ {formatTime(melody?.total_duration_sec || 0)}</span>
                        </div>
                      </div>
                    </div>

                    <div className="export-cluster">
                      <a className="btn-outline-pill sm" href={result.merged_midi_url} download>
                        Export Merged MIDI
                      </a>
                      <button
                        className="btn-primary-pill sm"
                        onClick={handleExportCustomWav}
                        disabled={busy}
                      >
                        Export Mixed WAV
                      </button>
                    </div>
                  </div>

                  <div className="telemetry-strip">
                    <div className="stat-tile">
                      <span className="stat-num">{result.quality.parallel_fifths_count}</span>
                      <span className="stat-lbl">Parallel 5ths</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">{result.quality.parallel_octaves_count}</span>
                      <span className="stat-lbl">Parallel 8ves</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">{result.quality.voice_crossing_count}</span>
                      <span className="stat-lbl">Crossings</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">
                        {Math.round(result.quality.chord_tone_ratio * 100)}%
                      </span>
                      <span className="stat-lbl">Chord Fit</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">{result.quality.avg_voice_leading_step}</span>
                      <span className="stat-lbl">Avg Step (st)</span>
                    </div>
                    <div className="stat-tile">
                      <span className="stat-num">{result.quality.interval_variety_count}</span>
                      <span className="stat-lbl">Interval Variety</span>
                    </div>
                  </div>

                  <PianoRoll
                    tracks={result.tracks.filter((t) => t.notes.length > 0)}
                    chords={result.chords}
                    totalDurationSec={melody?.total_duration_sec || 4}
                    currentTimeSec={playheadSec}
                  />

                  <div className="mixer-stack">
                    {result.tracks.map((tr, idx) => {
                      const st = mixer[idx] || { volume: 1, muted: false, solo: false };
                      return (
                        <div key={tr.track_id} className="mixer-strip">
                          <div className="strip-meta">
                            <strong>{tr.name}</strong>
                            <span>
                              {tr.role === "accompaniment"
                                ? "Demucs Original Stem"
                                : `MIDI ${tr.min_pitch}–${tr.max_pitch}`}
                            </span>
                          </div>

                          <div className="strip-controls">
                            <button
                              type="button"
                              className={st.solo ? "ctrl-pill solo active" : "ctrl-pill solo"}
                              onClick={() => updateTrackMixer(idx, { solo: !st.solo })}
                            >
                              S
                            </button>
                            <button
                              type="button"
                              className={st.muted ? "ctrl-pill mute active" : "ctrl-pill mute"}
                              onClick={() => updateTrackMixer(idx, { muted: !st.muted })}
                            >
                              M
                            </button>

                            <input
                              className="apple-slider"
                              type="range"
                              min={0}
                              max={1.4}
                              step={0.02}
                              value={st.volume}
                              onChange={(e) =>
                                updateTrackMixer(idx, { volume: Number(e.target.value) })
                              }
                            />
                            <span className="strip-vol">{Math.round(st.volume * 100)}%</span>

                            <div className="strip-links">
                              {tr.role !== "accompaniment" && (
                                <a href={tr.midi_url} download>
                                  MIDI
                                </a>
                              )}
                              <a href={tr.wav_url} download>
                                WAV
                              </a>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </SpotlightCard>
              </Reveal>
            )}
          </div>
        </main>
      )}
    </div>
  );
}

export default App;

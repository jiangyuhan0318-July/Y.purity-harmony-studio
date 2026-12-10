# Y.purity Harmony Studio

**From a single vocal melody to multi-voice harmonies — arranged jointly, edited by ear, and run entirely on your own machine.**

[English](README.md) · [简体中文](README.zh-CN.md)

Harmony Studio is a local-first AI music arrangement and vocal harmony system. Give it an MP3, WAV, MP4 music video, or MIDI lead melody: it isolates the vocal track, extracts a stabilized melody contour you can refine directly in a piano roll, solves multi-voice harmonies jointly with dynamic programming, and lets you audition, solo, mix, and export individual or merged MIDI and WAV stems — with zero cloud API tokens.

**Audio / Video / MIDI → Vocal separation → Neural pitch extraction + interactive edit → Joint multi-voice DP → Multi-track studio & export.**

---

## Demo Audio

Sample outputs in [`demos/`](demos/) (dry vocal + generated harmony mix only; original commercial accompaniment is intentionally excluded):

- **Dry Vocal (Input)**: [`demos/dry_vocal.wav`](demos/dry_vocal.wav)
- **Harmonized Version (Output)**: [`demos/harmony_mix.wav`](demos/harmony_mix.wav)

*(Audio demos reflect the current Phase 3A zero-training formant-preserving vocal harmonizer; see Phase 3B below for trained personal voice modeling.)*

---

## Key Design Choices

| Component | What Harmony Studio does | Why it matters |
| :--- | :--- | :--- |
| Unified `MelodyData` | Normalizes MIDI (with mid-song tempo changes) and audio/video pitch extraction into one canonical note representation. | Keeps analysis, harmony generation, synthesis, and UI completely decoupled from input formats. |
| Three chord modes | Supports `Auto` (Viterbi functional harmony), `Manual`, and `AI Suggested + User Override` per bar. | A monophonic melody alone rarely defines one unique progression; users stay in control. |
| Joint Multi-Voice DP | Evaluates candidate multi-voice voicings $(h_1, \dots, h_K)$ simultaneously across all parts instead of optimizing voices independently. | Avoids fixed-interval robotic copying, eliminates voice crossings and parallel 5ths/8ves across all voice pairs, and ties repeated harmony pitches into smooth sustained lines. |
| Human-in-the-loop Lead Editor | Extracts vocals via Demucs (`htdemucs`) + TorchCREPE neural F0, then opens a click-and-drag piano roll with live pitch audition. | Even commercial pitch-to-MIDI tools make 5–10% transcription mistakes on expressive singing; quick manual fixes guarantee clean input to the harmony engine. |
| Swappable `BaseSynthesizer` | Ships with three local engines: **Real Voice Harmonizer** (formant-preserving pitch shift), **Vocal Choir + Reference Timbre Match**, and **Acoustic Piano DSP**. | Audition intervals cleanly on piano, preview harmonies in the singer's real voice today, and drop in trained neural SVS/SVC models later without touching the harmony engine. |
| Local-only execution | Runs 100% on local CPU (model weights cached to `E:\harmony_models` when available). | Private audio, zero cloud cost, zero LLM tokens during use. |

---

## Verified Benchmark Results

Automated unit and musical-quality tests (`pytest backend/tests -v` — 18 tests passing):

| Benchmark Case | Detected Key | Chords | Parallel 5ths / 8ves | Voice Crossings | Chord Fit | Avg Step |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| C Major Simple (`pop_warm`) | C major | `C, F, G7, C` | `0 / 0` | `0` | `100%` | `1.00 st` |
| A Minor Lyrical (`pop_warm`) | A minor | `Am, Dm, E7, Am` | `0 / 0` | `0` | `100%` | `1.25 st` |
| Pop Hook (`classical_choral`) | C major | `C, G, Am, F` | `0 / 0` | `0` | `100%` | `0.77 st` |
| Large Interval Leaps (`pop_warm`) | C major | `C, Am, F, G` | `0 / 0` | `0` | `100%` | `1.63 st` |
| Pop Hook (`jazz_rich`) | C major | `C, G, Am, F` | `0 / 0` | `0` | `100%` | `0.63 st` |

---

## Quick Start

### 1. Backend Setup (Python 3.10–3.13)
```bash
python -m venv backend/.venv
backend/.venv/Scripts/pip install --no-cache-dir -r backend/requirements.txt
# Optional for full-song vocal separation & neural F0:
backend/.venv/Scripts/pip install --no-cache-dir demucs torchcrepe
```

### 2. Frontend Build (Node 18+)
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Launch Studio
```powershell
$env:PYTHONPATH="backend"
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 18000
```
Open `http://127.0.0.1:18000` in your browser.

### 4. Run Tests
```powershell
$env:PYTHONPATH="backend"
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

---

## Roadmap & Honest Limitations

- **Current State (Phase 1, Phase 2, Phase 3A, Phase 4 Complete)**:
  - The current **Real Voice Harmonizer** uses formant-preserving phase-vocoder pitch shifting. Within a comfortable interval (`±3–4` semitones), harmonies retain the singer's natural timbre. However, extreme upward shifts can sound strained/thin and deep downward shifts on female vocals can drift toward a male register because pure DSP cannot model how a real singer transitions between chest voice and head voice.
- **Next — Phase 3B (Trained Personal Singing Voice Model, e.g. RVC v2)**:
  1. Record a **5–10 minute dry vocal dataset** covering the singer's own low, mid, and high (head-voice) registers.
  2. Add local dataset slicing, silence trimming, and range-coverage checks inside `Voice Profile`.
  3. Train a personal 40 kHz RVC v2 voice model on a cloud GPU (~20–30 minutes) and download the compact `.pth` + `.index` weights back to local storage.
  4. Plug `RVCSynthesizer` directly into `BaseSynthesizer` for local CPU inference so high and low harmonies sing naturally in the singer's true vocal registers.

## Vocal Ethics & Artist Consent

Voice is personal identity. Phase 3B voice modeling is designed strictly for **self-recorded vocals or singers who have given explicit consent**. Do not collect, train, or publish voice models of third-party artists without permission, and always respect the licenses of upstream open-source models (Demucs, TorchCREPE, RVC).

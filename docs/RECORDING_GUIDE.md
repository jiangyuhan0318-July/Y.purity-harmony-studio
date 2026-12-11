# Standardized Singer Recording Protocol (Phase 3B Voice Calibration & RVC v2)

> **Purpose**: Do not just sing random songs. This 5-part protocol (~6–8 minutes total) is designed around both **vocal pedagogy (music theory)** and **RVC v2 neural singing synthesis requirements**. Most importantly, it measures your **honest vocal limits** so Harmony Studio automatically keeps generated harmonies inside your comfortable, non-straining range.

---

## 0. Recording Rules (录音环境与诚实原则)

1. **Dry & Quiet**: Record in a quiet room (turn off fans/AC, avoid tiled bathrooms with echo). Keep phone or mic **15–20 cm** away and slightly off-axis to avoid popping `p/b/t` plosives.
2. **No Speaker Bleed**: Never play backing music through speakers while recording. If you want a guide pitch or metronome, wear **closed-back headphones** at low volume.
3. **Honest Limits Rule (最关键原则)**:
   - **Never force, scream, or squeeze** notes above your real range, and **never fry/croak** below your real chest voice.
   - If a high note starts cracking or a low note loses resonance, **stop honestly**. Our preprocessor measures your true comfortable range (`10th–90th percentile`) and locks future harmonies inside it so high harmonies won't strain and low harmonies won't collapse.
4. **Consent**: Only record your own voice or a singer who has given explicit consent.

---

## Part 1 — Vocal Range Calibration (~1 min · 音域摸底)

Use the reference piano keys in **Voice Profile** (or any piano app) to anchor your starting pitch:

- **Low Limit Walk (下行胸声摸底)**:
  - Start around **C4** (female) or **C3** (male). Sing a slow 5-note descending scale `5–4–3–2–1` on **"Ah (啊)"**, stepping down one semitone at a time.
  - Stop as soon as your tone loses clear pitch or turns into vocal fry.
- **High Limit Walk (上行混声/头声摸底)**:
  - Start around **G4** (female) or **G3** (male). Sing a slow 5-note ascending scale `1–2–3–4–5` on **"Oo (乌)"** or **"Ah (啊)"**, stepping up one semitone at a time through your bridge into comfortable head voice/falsetto.
  - Stop before straining or cracking.

*Why*: Establishes both your **absolute range** and your **safe harmony range** (`comfortable_min_midi` – `comfortable_max_midi`).

---

## Part 2 — Sustained Vowels Across Registers (~1.5 min · 长音元音与颤音)

Backing harmonies frequently sustain long notes. Sing **3–4 second steady notes** on each of the 5 core singing vowels:

- Vowels: **`Ah (啊)` · `Eh (诶)` · `Ee (衣)` · `Oh (哦)` · `Oo (乌)`**
- Sing each vowel in **3 zones**:
  1. Comfortable Low (胸声低区)
  2. Comfortable Mid (自然中音区)
  3. Comfortable High (柔和头声/混声区)
- Include both **straight tone** and your **natural vibrato**.

*Why*: Gives RVC clean, stable harmonic spectra for long sustained harmony pads without metallic flutter.

---

## Part 3 — Register Bridges & Dynamics (~1.5 min · 换声区与强弱控制)

- **Arpeggio Bridges**: Sing smooth `1–3–5–8–5–3–1` arpeggios on **"Ah"** and **"Oo"** crossing smoothly from chest voice into head voice and back down.
- **Dynamics**: Sing a few short phrases once softly/breathily (**mp**, like backing vocals) and once full/resonant (**mf–f**, like lead chorus).

*Why*: Teaches the neural model *how your specific voice transitions between chest, mix, and head voice* instead of stretching one chest timbre across every pitch.

---

## Part 4 — Natural Lyrical Singing (~3–4 min · 自然清唱)

- Sing **2–3 contrasting songs** a cappella (slow ballad + mid-tempo pop), covering natural lyrics, consonants, breath phrasing, and expressive pitch bends.
- Pause `~1 second` between phrases so the slicer creates clean 3–8 second clips.

*Why*: Provides phonetic diversity (consonants + vowel transitions) for ContentVec feature alignment.

---

## Part 5 — Automated Audit & Range Locking (自动质检与和声锁域)

Upload your recordings to **Voice Profile → Prepare Dry-Vocal Dataset (.zip)**:
1. The system removes sub-65 Hz rumble, slices into 40 kHz clips, and calculates your **Safe Harmony Range** (e.g., `G3 – D5`).
2. Save the calibrated range to your **Voice Profile**.
3. When generating harmonies in **Studio**, selecting your Voice Profile automatically constrains the **Joint Multi-Voice DP Harmony Generator** to stay inside your comfortable vocal limits.

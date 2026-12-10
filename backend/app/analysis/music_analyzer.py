"""Music Analyzer: Key Detection and 3-Mode Chord Progression Analysis.

Music Theory vs. ML:
- Key detection uses Krumhansl-Schmuckler tonal profiles weighted by note duration
  and metric strength (classic MIR / music cognition model).
- Chord progression inference uses a functional-harmony Hidden Markov / Viterbi
  model over diatonic + secondary dominant chord templates (Music Theory + DP).
- Supports three explicit chord modes so we never falsely assume a monophonic
  melody uniquely determines one "true" chord progression:
    1. `auto`: Automatic chord inference
    2. `manual`: User-provided chord symbols per bar
    3. `suggested_override`: Auto-suggested chords with bar-level user overrides
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

from app.models.melody import ChordEvent, MelodyData

PITCH_CLASS_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PITCH_CLASS_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

NOTE_NAME_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

MAJOR_SCALE_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE_INTERVALS = (0, 2, 3, 5, 7, 8, 10)  # Natural minor

CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "diminished": (0, 3, 6),
    "augmented": (0, 4, 8),
    "dominant7": (0, 4, 7, 10),
    "major7": (0, 4, 7, 11),
    "minor7": (0, 3, 7, 10),
    "half_dim7": (0, 3, 6, 10),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
}

QUALITY_SUFFIX: dict[str, str] = {
    "major": "",
    "minor": "m",
    "diminished": "dim",
    "augmented": "aug",
    "dominant7": "7",
    "major7": "maj7",
    "minor7": "m7",
    "half_dim7": "m7b5",
    "sus2": "sus2",
    "sus4": "sus4",
}


@dataclass(frozen=True)
class KeyEstimate:
    """Detected or user-specified musical key."""

    tonic_pc: int          # 0-11
    tonic_name: str        # e.g., "C", "A", "Bb"
    mode: str              # "major" or "minor"
    confidence: float      # 0.0 - 1.0
    scale_pcs: tuple[int, ...]

    @property
    def label(self) -> str:
        return f"{self.tonic_name} {self.mode}"


@dataclass
class AnalysisResult:
    """Complete music-theory analysis of a MelodyData."""

    key: KeyEstimate
    chords: list[ChordEvent]
    chord_mode: str        # "auto", "manual", or "suggested_override"
    beats_per_bar: float
    num_bars: int


def parse_key_string(key_str: str) -> KeyEstimate:
    """Parse strings like 'C major', 'Am', 'A minor', 'Bb major', 'F#m'."""
    cleaned = key_str.strip()
    if not cleaned:
        raise ValueError("Empty key string.")

    m = re.match(r"^([A-Ga-g])([#b]?)\s*(major|maj|minor|min|m)?$", cleaned, re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognized key format: '{key_str}'. Use e.g. 'C major' or 'A minor'.")

    letter = m.group(1).upper()
    accidental = m.group(2)
    mode_raw = (m.group(3) or "major").lower()
    mode = "minor" if mode_raw in ("minor", "min", "m") else "major"

    pc = NOTE_NAME_TO_PC[(letter + accidental).upper()]
    tonic_name = letter + accidental
    intervals = MAJOR_SCALE_INTERVALS if mode == "major" else MINOR_SCALE_INTERVALS
    scale_pcs = tuple((pc + i) % 12 for i in intervals)

    return KeyEstimate(
        tonic_pc=pc,
        tonic_name=tonic_name,
        mode=mode,
        confidence=1.0,
        scale_pcs=scale_pcs,
    )


def parse_chord_symbol(symbol: str) -> tuple[int, str, tuple[int, ...], str]:
    """Parse a chord symbol like 'C', 'Am', 'G7', 'Fmaj7', 'Dm7', 'Bdim', 'C/E'.

    Returns:
        (root_pc, quality, chord_pcs, normalized_symbol)
    """
    raw = symbol.strip()
    if not raw:
        raise ValueError("Empty chord symbol.")

    # Drop slash bass if present (e.g., C/E -> C)
    main_part = raw.split("/")[0].strip()
    m = re.match(r"^([A-Ga-g])([#b]?)(.*)$", main_part)
    if not m:
        raise ValueError(f"Invalid chord symbol: '{symbol}'")

    letter = m.group(1).upper()
    accidental = m.group(2)
    suffix = m.group(3).strip().lower()

    root_pc = NOTE_NAME_TO_PC[(letter + accidental).upper()]
    root_name = letter + accidental

    if suffix in ("", "maj", "M"):
        quality = "major"
    elif suffix in ("m", "min", "-"):
        quality = "minor"
    elif suffix in ("7", "dom7"):
        quality = "dominant7"
    elif suffix in ("maj7", "ma7", "M7", "Δ7"):
        quality = "major7"
    elif suffix in ("m7", "min7", "-7"):
        quality = "minor7"
    elif suffix in ("dim", "o", "°"):
        quality = "diminished"
    elif suffix in ("m7b5", "ø", "ø7", "halfdim"):
        quality = "half_dim7"
    elif suffix in ("aug", "+"):
        quality = "augmented"
    elif suffix == "sus2":
        quality = "sus2"
    elif suffix == "sus4":
        quality = "sus4"
    else:
        raise ValueError(f"Unsupported chord quality in symbol: '{symbol}'")

    intervals = CHORD_INTERVALS[quality]
    chord_pcs = tuple((root_pc + i) % 12 for i in intervals)
    norm_symbol = f"{root_name}{QUALITY_SUFFIX[quality]}"
    return root_pc, quality, chord_pcs, norm_symbol


def _pearson_corr(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
    den_y = math.sqrt(sum((b - my) ** 2 for b in y))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def detect_key(melody: MelodyData) -> KeyEstimate:
    """Detect musical key using duration + cadence-weighted Krumhansl-Schmuckler profiles."""
    pc_weights = [0.0] * 12
    beats_per_bar = melody.primary_time_signature[0] * (4.0 / melody.primary_time_signature[1])

    for idx, note in enumerate(melody.notes):
        pc = note.pitch % 12
        weight = max(0.05, note.duration_beats)
        # Emphasize downbeats
        beat_in_bar = note.start_beat % beats_per_bar
        if beat_in_bar < 0.25:
            weight *= 1.35
        # Emphasize first and last notes (strong tonal anchors in melodies)
        if idx == 0:
            weight *= 1.4
        if idx == len(melody.notes) - 1:
            weight *= 1.8
        pc_weights[pc] += weight

    best_score = -2.0
    second_score = -2.0
    best_tonic = 0
    best_mode = "major"

    last_pc = melody.notes[-1].pitch % 12 if melody.notes else -1

    for tonic in range(12):
        # Rotate weights so index 0 aligns with candidate tonic
        rotated = [pc_weights[(tonic + i) % 12] for i in range(12)]
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            score = _pearson_corr(rotated, profile)
            # Gentle cadence bonus if the melody ends on the candidate tonic
            if tonic == last_pc:
                score += 0.08
            if score > best_score:
                second_score = best_score
                best_score = score
                best_tonic = tonic
                best_mode = mode
            elif score > second_score:
                second_score = score

    # Prefer flat spellings for flat keys (F, Bb, Eb, Ab, Db, Gb major / D, G, C, F, Bb minor)
    flat_major = {5, 10, 3, 8, 1, 6}
    flat_minor = {2, 7, 0, 5, 10}
    use_flats = (best_mode == "major" and best_tonic in flat_major) or (
        best_mode == "minor" and best_tonic in flat_minor
    )
    tonic_name = (
        PITCH_CLASS_NAMES_FLAT[best_tonic] if use_flats else PITCH_CLASS_NAMES_SHARP[best_tonic]
    )
    intervals = MAJOR_SCALE_INTERVALS if best_mode == "major" else MINOR_SCALE_INTERVALS
    scale_pcs = tuple((best_tonic + i) % 12 for i in intervals)
    confidence = max(0.0, min(1.0, 0.5 + (best_score - second_score) * 2.5))

    return KeyEstimate(
        tonic_pc=best_tonic,
        tonic_name=tonic_name,
        mode=best_mode,
        confidence=round(confidence, 3),
        scale_pcs=scale_pcs,
    )


def _diatonic_chord_palette(key: KeyEstimate) -> list[tuple[str, int, str, tuple[int, ...], str]]:
    """Build candidate chord palette for a key: (degree_tag, root_pc, quality, chord_pcs, symbol)."""
    use_flats = "b" in key.tonic_name or (key.mode == "major" and key.tonic_pc == 5)
    names = PITCH_CLASS_NAMES_FLAT if use_flats else PITCH_CLASS_NAMES_SHARP

    if key.mode == "major":
        specs = [
            ("I", 0, "major"),
            ("ii", 2, "minor"),
            ("iii", 4, "minor"),
            ("IV", 5, "major"),
            ("V", 7, "major"),
            ("V7", 7, "dominant7"),
            ("vi", 9, "minor"),
            ("vii°", 11, "diminished"),
        ]
    else:
        # Include both natural minor (v, VII) and harmonic minor dominant (V, V7)
        specs = [
            ("i", 0, "minor"),
            ("ii°", 2, "diminished"),
            ("III", 3, "major"),
            ("iv", 5, "minor"),
            ("v", 7, "minor"),
            ("V", 7, "major"),
            ("V7", 7, "dominant7"),
            ("VI", 8, "major"),
            ("VII", 10, "major"),
        ]

    palette = []
    for tag, semitone, quality in specs:
        root_pc = (key.tonic_pc + semitone) % 12
        pcs = tuple((root_pc + i) % 12 for i in CHORD_INTERVALS[quality])
        sym = f"{names[root_pc]}{QUALITY_SUFFIX[quality]}"
        palette.append((tag, root_pc, quality, pcs, sym))
    return palette


# Functional harmony transition bonuses (higher = more idiomatic)
MAJOR_TRANSITIONS: dict[tuple[str, str], float] = {
    ("I", "V"): 1.0, ("I", "IV"): 1.0, ("I", "vi"): 0.9, ("I", "ii"): 0.6, ("I", "iii"): 0.4,
    ("ii", "V"): 1.2, ("ii", "V7"): 1.2, ("ii", "IV"): 0.4,
    ("iii", "vi"): 1.0, ("iii", "IV"): 0.8,
    ("IV", "V"): 1.2, ("IV", "V7"): 1.1, ("IV", "I"): 0.9, ("IV", "ii"): 0.6,
    ("V", "I"): 1.4, ("V", "vi"): 0.9, ("V", "IV"): 0.4,
    ("V7", "I"): 1.5, ("V7", "vi"): 0.8,
    ("vi", "IV"): 1.1, ("vi", "ii"): 1.0, ("vi", "V"): 0.7,
    ("vii°", "I"): 1.1,
}

MINOR_TRANSITIONS: dict[tuple[str, str], float] = {
    ("i", "iv"): 1.0, ("i", "V"): 1.0, ("i", "V7"): 1.0, ("i", "VI"): 0.9, ("i", "VII"): 0.9, ("i", "III"): 0.7,
    ("ii°", "V"): 1.2, ("ii°", "V7"): 1.2,
    ("III", "VI"): 1.0, ("III", "iv"): 0.8, ("III", "VII"): 0.7,
    ("iv", "V"): 1.2, ("iv", "V7"): 1.2, ("iv", "i"): 0.9, ("iv", "VII"): 0.7,
    ("v", "i"): 0.8, ("v", "VI"): 0.7,
    ("V", "i"): 1.4, ("V", "VI"): 0.8,
    ("V7", "i"): 1.5, ("V7", "VI"): 0.7,
    ("VI", "iv"): 1.0, ("VI", "ii°"): 0.9, ("VI", "VII"): 1.0, ("VI", "V"): 0.9,
    ("VII", "III"): 1.0, ("VII", "i"): 0.9, ("VII", "VI"): 0.6,
}


def _infer_chords_auto(
    melody: MelodyData,
    key: KeyEstimate,
    beats_per_bar: float,
    num_bars: int,
) -> list[ChordEvent]:
    """Infer bar-level chord progression via Viterbi DP over functional harmony."""
    palette = _diatonic_chord_palette(key)
    trans_table = MAJOR_TRANSITIONS if key.mode == "major" else MINOR_TRANSITIONS
    n_chords = len(palette)

    # Emission score matrix: [bar_idx][chord_idx]
    emissions: list[list[float]] = []
    for bar in range(num_bars):
        bar_start = bar * beats_per_bar
        bar_end = (bar + 1) * beats_per_bar

        # Collect notes overlapping this bar
        bar_notes = [
            n for n in melody.notes
            if n.end_beat > bar_start + 1e-6 and n.start_beat < bar_end - 1e-6
        ]

        bar_scores: list[float] = []
        for tag, root_pc, quality, chord_pcs, sym in palette:
            if not bar_notes:
                # Empty bar -> mildly favor tonic
                score = 0.5 if tag in ("I", "i") else 0.0
            else:
                total_w = 0.0
                match_w = 0.0
                for n in bar_notes:
                    overlap = min(n.end_beat, bar_end) - max(n.start_beat, bar_start)
                    w = max(0.05, overlap)
                    # Strong beat bonus (beat 0 or beat 2 in 4/4)
                    local_beat = n.start_beat - bar_start
                    if local_beat < 0.25:
                        w *= 1.6
                    elif abs(local_beat - beats_per_bar / 2.0) < 0.25:
                        w *= 1.25
                    total_w += w
                    pc = n.pitch % 12
                    if pc == root_pc:
                        match_w += w * 1.15
                    elif pc in chord_pcs:
                        match_w += w * 1.0
                    elif pc in key.scale_pcs:
                        match_w += w * 0.15
                    else:
                        match_w -= w * 0.4
                score = (match_w / total_w) * 3.0 if total_w > 0 else 0.0

            # Structural priors: start & end on tonic, penultimate dominant
            if bar == 0 and tag in ("I", "i"):
                score += 0.6
            if bar == num_bars - 1 and tag in ("I", "i"):
                score += 1.0
            if num_bars >= 2 and bar == num_bars - 2 and tag in ("V", "V7"):
                score += 0.45
            # Slight penalty for diminished unless strongly supported
            if quality == "diminished":
                score -= 0.45
            bar_scores.append(score)
        emissions.append(bar_scores)

    # Viterbi DP
    dp = [[0.0] * n_chords for _ in range(num_bars)]
    backptr = [[0] * n_chords for _ in range(num_bars)]

    for c in range(n_chords):
        dp[0][c] = emissions[0][c]

    for bar in range(1, num_bars):
        for curr in range(n_chords):
            curr_tag = palette[curr][0]
            best_val = -1e9
            best_prev = 0
            for prev in range(n_chords):
                prev_tag = palette[prev][0]
                if prev == curr:
                    t_bonus = 0.25  # Repeating chord is allowed but mildly less favored than progression
                else:
                    t_bonus = trans_table.get((prev_tag, curr_tag), 0.1)
                val = dp[bar - 1][prev] + t_bonus + emissions[bar][curr]
                if val > best_val:
                    best_val = val
                    best_prev = prev
            dp[bar][curr] = best_val
            backptr[bar][curr] = best_prev

    # Backtrack
    chosen = [0] * num_bars
    chosen[-1] = max(range(n_chords), key=lambda c: dp[-1][c])
    for bar in range(num_bars - 2, -1, -1):
        chosen[bar] = backptr[bar + 1][chosen[bar + 1]]

    # Build ChordEvent list with alternatives & confidence
    chords: list[ChordEvent] = []
    for bar in range(num_bars):
        c_idx = chosen[bar]
        tag, root_pc, quality, chord_pcs, sym = palette[c_idx]
        bar_start = bar * beats_per_bar
        bar_end = (bar + 1) * beats_per_bar

        ranked = sorted(range(n_chords), key=lambda i: emissions[bar][i], reverse=True)
        alts = tuple(palette[i][4] for i in ranked if i != c_idx)[:3]

        best_e = emissions[bar][ranked[0]]
        second_e = emissions[bar][ranked[1]] if len(ranked) > 1 else best_e
        conf = max(0.25, min(0.99, 0.55 + (emissions[bar][c_idx] - second_e) * 0.25))

        chords.append(
            ChordEvent(
                symbol=sym,
                root_pc=root_pc,
                quality=quality,
                chord_pcs=chord_pcs,
                start_beat=bar_start,
                end_beat=bar_end,
                start_time=round(melody.beat_to_sec(bar_start), 6),
                end_time=round(melody.beat_to_sec(bar_end), 6),
                bar_index=bar,
                confidence=round(conf, 3),
                alternatives=alts,
                source="auto",
            )
        )

    return chords


def analyze_melody(
    melody: MelodyData,
    key_override: Optional[str] = None,
    chord_mode: str = "auto",
    manual_chords: Optional[list[str]] = None,
    chord_overrides: Optional[dict[int, str]] = None,
) -> AnalysisResult:
    """Analyze melody key and chord progression in one of three modes.

    Args:
        melody: Unified MelodyData.
        key_override: Optional key string like 'C major' or 'A minor'.
        chord_mode: 'auto', 'manual', or 'suggested_override'.
        manual_chords: List of bar-aligned chord symbols when chord_mode == 'manual'.
        chord_overrides: Dict mapping bar_index (0-based) -> chord symbol when
            chord_mode == 'suggested_override'.
    """
    if chord_mode not in ("auto", "manual", "suggested_override"):
        raise ValueError(f"Invalid chord_mode: '{chord_mode}'")

    key = parse_key_string(key_override) if key_override else detect_key(melody)
    ts_num, ts_den = melody.primary_time_signature
    beats_per_bar = ts_num * (4.0 / ts_den)
    num_bars = max(1, math.ceil((melody.total_beats - 1e-6) / beats_per_bar))

    if chord_mode == "manual":
        if not manual_chords:
            raise ValueError("manual_chords must be provided when chord_mode='manual'.")
        chords: list[ChordEvent] = []
        for bar in range(num_bars):
            sym_raw = manual_chords[bar] if bar < len(manual_chords) else manual_chords[-1]
            root_pc, quality, chord_pcs, norm_sym = parse_chord_symbol(sym_raw)
            bar_start = bar * beats_per_bar
            bar_end = (bar + 1) * beats_per_bar
            chords.append(
                ChordEvent(
                    symbol=norm_sym,
                    root_pc=root_pc,
                    quality=quality,
                    chord_pcs=chord_pcs,
                    start_beat=bar_start,
                    end_beat=bar_end,
                    start_time=round(melody.beat_to_sec(bar_start), 6),
                    end_time=round(melody.beat_to_sec(bar_end), 6),
                    bar_index=bar,
                    confidence=1.0,
                    alternatives=(),
                    source="manual",
                )
            )
    else:
        chords = _infer_chords_auto(melody, key, beats_per_bar, num_bars)
        if chord_mode == "suggested_override" and chord_overrides:
            for bar_idx, sym_raw in chord_overrides.items():
                if 0 <= bar_idx < len(chords):
                    root_pc, quality, chord_pcs, norm_sym = parse_chord_symbol(sym_raw)
                    orig = chords[bar_idx]
                    chords[bar_idx] = ChordEvent(
                        symbol=norm_sym,
                        root_pc=root_pc,
                        quality=quality,
                        chord_pcs=chord_pcs,
                        start_beat=orig.start_beat,
                        end_beat=orig.end_beat,
                        start_time=orig.start_time,
                        end_time=orig.end_time,
                        bar_index=orig.bar_index,
                        confidence=1.0,
                        alternatives=orig.alternatives,
                        source="override",
                    )

    return AnalysisResult(
        key=key,
        chords=chords,
        chord_mode=chord_mode,
        beats_per_bar=beats_per_bar,
        num_bars=num_bars,
    )

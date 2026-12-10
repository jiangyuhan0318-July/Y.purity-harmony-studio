"""Music-theory rules and cost functions for Joint Multi-Voice Harmony Generation.

Separates Music Theory constraints (chord-tone compatibility, parallel 5th/8ve
detection, voice crossing, vocal range, style-dependent voicings) from the
Dynamic Programming search algorithm in generator.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from app.models.melody import ChordEvent

# Interval classes (semitones mod 12)
UNISON_OR_OCTAVE = 0
MINOR_SECOND = 1
MAJOR_SECOND = 2
MINOR_THIRD = 3
MAJOR_THIRD = 4
PERFECT_FOURTH = 5
TRITONE = 6
PERFECT_FIFTH = 7
MINOR_SIXTH = 8
MAJOR_SIXTH = 9
MINOR_SEVENTH = 10
MAJOR_SEVENTH = 11


@dataclass(frozen=True)
class VoiceSpec:
    """Configuration for one harmony voice part."""

    name: str
    min_pitch: int
    max_pitch: int
    preferred_offset: int = -4  # Typical semitone offset from lead (negative = below)
    midi_program: int = 0


@dataclass(frozen=True)
class StyleWeights:
    """Style-dependent weights for vertical voicing and horizontal voice leading."""

    name: str
    parallel_fifth_penalty: float
    parallel_octave_penalty: float
    voice_overlap_penalty: float
    minor_second_clash_penalty: float
    tritone_penalty: float
    non_chord_tone_penalty: float
    extension_bonus: float          # Reward for 7th / 9th / 6th color tones (Jazz)
    third_sixth_bonus: float        # Reward for warm 3rds / 6ths against lead (Pop)
    triad_completeness_bonus: float # Reward for covering distinct chord tones
    unison_doubling_penalty: float  # Penalize doubling lead pitch class unnecessarily
    step_cost_scale: float          # Multiplier on voice-leading semitone distance
    leap_threshold: int             # Semitones above which leap penalty accelerates
    leap_penalty_scale: float
    contrary_motion_bonus: float
    spacing_gap_penalty: float      # Penalize excessive gap (>12 semitones) between adjacent voices


STYLE_PRESETS: dict[str, StyleWeights] = {
    "pop_warm": StyleWeights(
        name="pop_warm",
        parallel_fifth_penalty=18.0,
        parallel_octave_penalty=22.0,
        voice_overlap_penalty=4.0,
        minor_second_clash_penalty=25.0,
        tritone_penalty=6.0,
        non_chord_tone_penalty=10.0,
        extension_bonus=0.6,
        third_sixth_bonus=2.2,
        triad_completeness_bonus=3.0,
        unison_doubling_penalty=3.5,
        step_cost_scale=0.65,
        leap_threshold=5,
        leap_penalty_scale=1.6,
        contrary_motion_bonus=1.0,
        spacing_gap_penalty=1.5,
    ),
    "classical_choral": StyleWeights(
        name="classical_choral",
        parallel_fifth_penalty=80.0,   # Near-hard ban on parallel 5ths
        parallel_octave_penalty=80.0,  # Near-hard ban on parallel 8ves
        voice_overlap_penalty=10.0,
        minor_second_clash_penalty=30.0,
        tritone_penalty=8.0,
        non_chord_tone_penalty=14.0,
        extension_bonus=-1.5,          # Prefer pure triads / dominant 7ths over jazz 9ths
        third_sixth_bonus=1.0,
        triad_completeness_bonus=4.2,
        unison_doubling_penalty=3.0,
        step_cost_scale=0.85,
        leap_threshold=4,
        leap_penalty_scale=2.2,
        contrary_motion_bonus=2.2,
        spacing_gap_penalty=2.5,
    ),
    "jazz_rich": StyleWeights(
        name="jazz_rich",
        parallel_fifth_penalty=14.0,
        parallel_octave_penalty=18.0,
        voice_overlap_penalty=3.0,
        minor_second_clash_penalty=16.0,
        tritone_penalty=1.0,           # Tritones are essential in dominant 7th guide tones
        non_chord_tone_penalty=9.0,
        extension_bonus=3.8,           # Actively reward 7ths, 9ths, 13ths
        third_sixth_bonus=1.2,
        triad_completeness_bonus=2.8,
        unison_doubling_penalty=4.5,
        step_cost_scale=0.70,
        leap_threshold=5,
        leap_penalty_scale=1.5,
        contrary_motion_bonus=1.2,
        spacing_gap_penalty=1.2,
    ),
}


def default_voice_specs(
    num_harmonies: int,
    lead_min: int,
    lead_max: int,
    register_mode: str = "below_lead",
) -> list[VoiceSpec]:
    """Build musically sensible default vocal ranges for 1..4 harmony parts."""
    lead_center = (lead_min + lead_max) // 2

    if register_mode == "above_and_below" and num_harmonies >= 2:
        # Harmony 1 above lead (e.g. high harmony / soprano), Harmony 2+ below lead
        specs = [
            VoiceSpec(
                name="Harmony 1 (High)",
                min_pitch=max(48, lead_min + 2),
                max_pitch=min(88, lead_max + 9),
                preferred_offset=4,
            ),
            VoiceSpec(
                name="Harmony 2 (Low)",
                min_pitch=max(40, lead_min - 12),
                max_pitch=min(79, lead_max - 2),
                preferred_offset=-5,
            ),
        ]
        for idx in range(2, num_harmonies):
            drop = 7 + (idx - 1) * 5
            specs.append(
                VoiceSpec(
                    name=f"Harmony {idx + 1}",
                    min_pitch=max(36, lead_min - drop - 7),
                    max_pitch=min(74, lead_max - drop + 2),
                    preferred_offset=-drop,
                )
            )
        return specs[:num_harmonies]

    # Default: stacked below lead (like classic vocal backing harmonies / choir)
    presets = [
        ("Harmony 1", max(45, lead_center - 16), min(84, lead_max - 1), -4),
        ("Harmony 2", max(38, lead_center - 22), min(76, lead_max - 5), -8),
        ("Harmony 3", max(36, lead_center - 28), min(70, lead_max - 9), -12),
        ("Harmony 4", max(33, lead_center - 32), min(66, lead_max - 12), -15),
    ]
    specs = []
    for i in range(num_harmonies):
        name, lo, hi, offset = presets[i]
        if lo >= hi:
            lo = max(36, hi - 14)
        specs.append(VoiceSpec(name=name, min_pitch=lo, max_pitch=hi, preferred_offset=offset))
    return specs


def style_chord_extensions(chord: ChordEvent, style: str) -> set[int]:
    """Return tasteful extension pitch classes (7th, 9th, 6th) for a chord & style."""
    root = chord.root_pc
    exts: set[int] = set()
    if style == "jazz_rich":
        if chord.quality in ("major", "major7"):
            exts.update({(root + 11) % 12, (root + 2) % 12, (root + 9) % 12})  # maj7, 9, 6
        elif chord.quality in ("minor", "minor7"):
            exts.update({(root + 10) % 12, (root + 2) % 12, (root + 5) % 12})  # m7, 9, 11
        elif chord.quality == "dominant7":
            exts.update({(root + 10) % 12, (root + 2) % 12, (root + 9) % 12})  # b7, 9, 13
        else:
            exts.add((root + 10) % 12)
    elif style == "pop_warm":
        if chord.quality == "major":
            exts.add((root + 2) % 12)  # add9 color
        elif chord.quality == "minor":
            exts.add((root + 10) % 12)  # m7 color
    return exts - set(chord.chord_pcs)


def is_parallel_interval(
    prev_a: int,
    prev_b: int,
    curr_a: int,
    curr_b: int,
    target_ic: int,
) -> bool:
    """Detect strict parallel motion (same direction, non-zero motion) at target interval class."""
    da = curr_a - prev_a
    db = curr_b - prev_b
    # Must move in the same direction (neither static, not contrary)
    if da == 0 or db == 0 or (da * db <= 0):
        return False
    prev_ic = abs(prev_a - prev_b) % 12
    curr_ic = abs(curr_a - curr_b) % 12
    return prev_ic == target_ic and curr_ic == target_ic


def vertical_voicing_cost(
    lead_pitch: int,
    voicing: tuple[int, ...],
    chord: ChordEvent,
    scale_pcs: tuple[int, ...],
    voice_specs: Sequence[VoiceSpec],
    weights: StyleWeights,
    is_strong_beat: bool,
) -> float:
    """Evaluate the harmonic quality of a simultaneous multi-voice voicing (lower = better)."""
    cost = 0.0
    chord_set = set(chord.chord_pcs)
    ext_set = style_chord_extensions(chord, weights.name)
    scale_set = set(scale_pcs)
    lead_pc = lead_pitch % 12

    all_pitches = (lead_pitch,) + voicing
    all_pcs = [p % 12 for p in all_pitches]

    # 1. Per-voice chord tone, range comfort, and interval vs lead
    for idx, pitch in enumerate(voicing):
        pc = pitch % 12
        spec = voice_specs[idx]

        # Chord-tone compatibility
        if pc in chord_set:
            # Slight reward for 3rd/5th/7th over doubling root too much
            if pc == chord.root_pc:
                cost -= 0.8
            else:
                cost -= 1.2
        elif pc in ext_set:
            cost -= weights.extension_bonus
        elif pc in scale_set:
            cost += weights.non_chord_tone_penalty * (1.25 if is_strong_beat else 0.7)
        else:
            cost += weights.non_chord_tone_penalty * 2.2

        # Register comfort: mild quadratic penalty near top/bottom of range
        mid = 0.5 * (spec.min_pitch + spec.max_pitch)
        half_span = max(1.0, 0.5 * (spec.max_pitch - spec.min_pitch))
        norm_dist = abs(pitch - mid) / half_span
        if norm_dist > 0.75:
            cost += (norm_dist - 0.75) * 3.0

        # Preferred distance from lead (gentle anchor)
        target_p = lead_pitch + spec.preferred_offset
        cost += abs(pitch - target_p) * 0.08

        # Interval quality against Lead
        diff = abs(lead_pitch - pitch)
        ic = diff % 12
        if diff == 0:
            cost += weights.unison_doubling_penalty * 2.5
        elif ic == UNISON_OR_OCTAVE:
            cost += weights.unison_doubling_penalty
        elif ic in (MINOR_THIRD, MAJOR_THIRD, MINOR_SIXTH, MAJOR_SIXTH):
            cost -= weights.third_sixth_bonus
        elif ic == MINOR_SECOND or (diff == 11 and weights.name != "jazz_rich"):
            cost += weights.minor_second_clash_penalty
        elif ic == TRITONE:
            # Allow tritone when it's the 3rd+7th of a dominant 7th chord
            if not (chord.quality == "dominant7" and pc in chord_set and lead_pc in chord_set):
                cost += weights.tritone_penalty

    # 2. Pairwise vertical consonance & spacing across all harmony voices
    for i in range(len(voicing)):
        for j in range(i + 1, len(voicing)):
            gap = abs(voicing[i] - voicing[j])
            ic = gap % 12
            if gap == 0:
                cost += 25.0  # Never collapse two harmonies onto identical pitch
            elif ic == UNISON_OR_OCTAVE:
                cost += weights.unison_doubling_penalty * 1.4
            elif ic == MINOR_SECOND:
                cost += weights.minor_second_clash_penalty * 0.9
            elif ic == TRITONE and weights.name != "jazz_rich":
                cost += weights.tritone_penalty * 0.7
            # Muddy low-register intervals (minor 2nd / major 2nd / 3rd below C3=48)
            if min(voicing[i], voicing[j]) < 48 and gap < 5:
                cost += 6.0

    # Adjacent voice spacing check (avoid huge holes > 12 semitones in upper voices)
    sorted_p = sorted(all_pitches, reverse=True)
    for k in range(len(sorted_p) - 1):
        gap = sorted_p[k] - sorted_p[k + 1]
        if gap > 12 and k < len(sorted_p) - 2:
            cost += (gap - 12) * weights.spacing_gap_penalty * 0.4
        elif gap > 16:
            cost += (gap - 16) * weights.spacing_gap_penalty * 0.3

    # 3. Chord completeness bonus: reward distinct chord tones covered by ensemble
    covered_chord_pcs = set(all_pcs) & chord_set
    cost -= len(covered_chord_pcs) * (weights.triad_completeness_bonus / max(1, len(chord_set)))

    # Jazz bonus: if at least one harmony hits an extension or 7th
    if weights.name == "jazz_rich":
        if any((p % 12) in ext_set for p in voicing) or (
            len(chord.chord_pcs) >= 4 and any((p % 12) == chord.chord_pcs[3] for p in voicing)
        ):
            cost -= 2.0

    return cost


def transition_voicing_cost(
    prev_lead: int,
    curr_lead: int,
    prev_voicing: tuple[int, ...],
    curr_voicing: tuple[int, ...],
    weights: StyleWeights,
) -> float:
    """Evaluate joint multi-voice transition cost from step t-1 to step t (lower = better)."""
    cost = 0.0
    lead_delta = curr_lead - prev_lead

    prev_all = (prev_lead,) + prev_voicing
    curr_all = (curr_lead,) + curr_voicing

    # 1. Melodic smoothness & leap penalties for each harmony voice
    same_delta_count = 0
    for idx in range(len(curr_voicing)):
        delta = curr_voicing[idx] - prev_voicing[idx]
        dist = abs(delta)

        # Smooth stepwise motion is cheap; leaps accelerate in cost
        cost += dist * weights.step_cost_scale
        if dist > weights.leap_threshold:
            excess = dist - weights.leap_threshold
            cost += (excess ** 1.5) * weights.leap_penalty_scale

        # Contrary or oblique motion bonus when lead moves
        if lead_delta != 0:
            if delta == 0:
                cost -= weights.contrary_motion_bonus * 0.45
            elif (lead_delta > 0 and delta < 0) or (lead_delta < 0 and delta > 0):
                cost -= weights.contrary_motion_bonus
            elif delta == lead_delta and abs(lead_delta) >= 3:
                same_delta_count += 1

    # Mild penalty if ALL harmony voices move in lockstep parallel with a leaping lead
    if same_delta_count == len(curr_voicing) and len(curr_voicing) >= 2:
        cost += 1.8

    # 2. Parallel 5ths and Parallel Octaves across ALL voice pairs (Lead + Harmonies)
    n_all = len(curr_all)
    for i in range(n_all):
        for j in range(i + 1, n_all):
            if is_parallel_interval(
                prev_all[i], prev_all[j], curr_all[i], curr_all[j], PERFECT_FIFTH
            ):
                cost += weights.parallel_fifth_penalty
            if is_parallel_interval(
                prev_all[i], prev_all[j], curr_all[i], curr_all[j], UNISON_OR_OCTAVE
            ):
                cost += weights.parallel_octave_penalty

    # 3. Voice overlap check between adjacent harmony voices
    # Assuming voices are ordered high-to-low when register_mode == 'below_lead'
    for i in range(len(curr_voicing) - 1):
        if prev_voicing[i] > prev_voicing[i + 1] and curr_voicing[i] > curr_voicing[i + 1]:
            # Overlap: higher voice drops below lower voice's previous pitch, or vice versa
            if curr_voicing[i] < prev_voicing[i + 1] or curr_voicing[i + 1] > prev_voicing[i]:
                cost += weights.voice_overlap_penalty

    return cost

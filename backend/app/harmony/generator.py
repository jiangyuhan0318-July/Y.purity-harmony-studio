"""Joint Multi-Voice Harmony Generator using Candidate Voicings + Dynamic Programming.

Instead of optimizing Harmony 1 and Harmony 2 independently, this module constructs
joint candidate voicings (h_1, ..., h_K) at each melody event and finds the globally
optimal multi-voice progression via Viterbi Dynamic Programming.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Optional

from app.analysis.music_analyzer import AnalysisResult
from app.harmony.rules import (
    PERFECT_FIFTH,
    STYLE_PRESETS,
    UNISON_OR_OCTAVE,
    StyleWeights,
    VoiceSpec,
    default_voice_specs,
    is_parallel_interval,
    style_chord_extensions,
    transition_voicing_cost,
    vertical_voicing_cost,
)
from app.models.melody import ChordEvent, MelodyData, NoteEvent, VoiceTrack


@dataclass
class HarmonyConfig:
    """User-configurable parameters for harmony generation."""

    num_harmonies: int = 2
    style: str = "pop_warm"              # "pop_warm", "classical_choral", "jazz_rich"
    register_mode: str = "below_lead"    # "below_lead" or "above_and_below"
    voice_ranges: Optional[list[tuple[int, int]]] = None
    beam_width: int = 48                 # Max joint candidate voicings kept per time step
    harmony_velocity_scale: float = 0.82 # Slightly softer than lead for natural blend
    sustain_same_pitch: bool = True      # Tie consecutive same-pitch harmony notes into smooth lines


@dataclass
class MusicalQualityReport:
    """Objective music-theory evaluation metrics for generated harmonies."""

    parallel_fifths_count: int
    parallel_octaves_count: int
    voice_crossing_count: int
    out_of_range_count: int
    chord_tone_ratio: float
    avg_voice_leading_step: float
    harmony_distinctness_ratio: float
    interval_variety_count: int


@dataclass
class HarmonyResult:
    """Output of the Joint Multi-Voice Harmony Generator."""

    lead_track: VoiceTrack
    harmony_tracks: list[VoiceTrack]
    analysis: AnalysisResult
    config: HarmonyConfig
    quality: MusicalQualityReport


def _chord_at_beat(chords: list[ChordEvent], beat: float) -> ChordEvent:
    """Find the active chord for a given beat position."""
    for ch in chords:
        if ch.start_beat - 1e-6 <= beat < ch.end_beat - 1e-6:
            return ch
    return chords[-1]


def _candidate_pitches_for_voice(
    lead_pitch: int,
    spec: VoiceSpec,
    chord: ChordEvent,
    scale_pcs: tuple[int, ...],
    style: str,
    register_mode: str,
    voice_index: int,
) -> list[int]:
    """Generate musically relevant candidate MIDI pitches for one voice at one step."""
    allowed_pcs = set(chord.chord_pcs) | style_chord_extensions(chord, style)

    lo = spec.min_pitch
    hi = spec.max_pitch

    # Enforce non-crossing relative to Lead
    if register_mode == "above_and_below" and voice_index == 0:
        lo = max(lo, lead_pitch + 2)
    else:
        hi = min(hi, lead_pitch - 1)

    if lo > hi:
        # Fallback if lead goes extremely low/high outside voice range
        lo, hi = spec.min_pitch, spec.max_pitch

    pitches = [p for p in range(lo, hi + 1) if (p % 12) in allowed_pcs]

    # If too few chord/extension tones fit, include diatonic scale tones
    if len(pitches) < 3:
        scale_set = set(scale_pcs)
        pitches = [p for p in range(lo, hi + 1) if (p % 12) in (allowed_pcs | scale_set)]

    # Ultimate safety fallback
    if not pitches:
        clamped = max(spec.min_pitch, min(spec.max_pitch, lead_pitch + spec.preferred_offset))
        pitches = [clamped]

    # Keep candidates closest to the voice's preferred offset to control branching factor
    target = lead_pitch + spec.preferred_offset
    pitches.sort(key=lambda p: abs(p - target))
    return pitches[:8]


def _build_joint_candidates(
    lead_pitch: int,
    chord: ChordEvent,
    scale_pcs: tuple[int, ...],
    voice_specs: list[VoiceSpec],
    weights: StyleWeights,
    register_mode: str,
    is_strong_beat: bool,
    beam_width: int,
) -> list[tuple[tuple[int, ...], float]]:
    """Build and prune top-M valid joint multi-voice candidate tuples (h_1, ..., h_K)."""
    per_voice = [
        _candidate_pitches_for_voice(
            lead_pitch=lead_pitch,
            spec=spec,
            chord=chord,
            scale_pcs=scale_pcs,
            style=weights.name,
            register_mode=register_mode,
            voice_index=idx,
        )
        for idx, spec in enumerate(voice_specs)
    ]

    scored: list[tuple[tuple[int, ...], float]] = []
    for combo in product(*per_voice):
        # Enforce strict no-voice-crossing ordering: h_0 > h_1 > ... > h_{K-1}
        if any(combo[i] <= combo[i + 1] for i in range(len(combo) - 1)):
            continue
        cost = vertical_voicing_cost(
            lead_pitch=lead_pitch,
            voicing=combo,
            chord=chord,
            scale_pcs=scale_pcs,
            voice_specs=voice_specs,
            weights=weights,
            is_strong_beat=is_strong_beat,
        )
        scored.append((combo, cost))

    # Relax strict ordering only if empty (extreme edge case)
    if not scored:
        for combo in product(*per_voice):
            cost = vertical_voicing_cost(
                lead_pitch=lead_pitch,
                voicing=combo,
                chord=chord,
                scale_pcs=scale_pcs,
                voice_specs=voice_specs,
                weights=weights,
                is_strong_beat=is_strong_beat,
            )
            scored.append((combo, cost + 20.0))

    scored.sort(key=lambda x: x[1])
    return scored[:beam_width]


def evaluate_harmony_quality(
    melody: MelodyData,
    harmony_tracks: list[VoiceTrack],
    analysis: AnalysisResult,
    voice_specs: list[VoiceSpec],
) -> MusicalQualityReport:
    """Compute objective music-theory metrics across all generated voices."""
    n_notes = len(melody.notes)
    if n_notes == 0 or not harmony_tracks:
        return MusicalQualityReport(0, 0, 0, 0, 0.0, 0.0, 0.0, 0)

    p5_count = 0
    p8_count = 0
    crossing_count = 0
    out_of_range_count = 0
    chord_tone_hits = 0
    total_harmony_notes = 0
    step_sum = 0
    step_count = 0
    distinct_steps = 0
    h1_intervals: set[int] = set()

    for t in range(n_notes):
        lead_p = melody.notes[t].pitch
        chord = _chord_at_beat(analysis.chords, melody.notes[t].start_beat)
        chord_and_ext = set(chord.chord_pcs) | style_chord_extensions(chord, "jazz_rich")
        curr_v = [tr.notes[t].pitch for tr in harmony_tracks]

        # Voice crossing check (h_0 > h_1 > ... > h_{K-1})
        for i in range(len(curr_v) - 1):
            if curr_v[i] <= curr_v[i + 1]:
                crossing_count += 1

        if len(curr_v) >= 2 and len(set(curr_v)) == len(curr_v):
            distinct_steps += 1
        elif len(curr_v) == 1:
            distinct_steps += 1

        h1_intervals.add(abs(lead_p - curr_v[0]) % 12)

        for idx, p in enumerate(curr_v):
            total_harmony_notes += 1
            spec = voice_specs[idx]
            if p < spec.min_pitch or p > spec.max_pitch:
                out_of_range_count += 1
            if (p % 12) in set(chord.chord_pcs) or (p % 12) in chord_and_ext:
                chord_tone_hits += 1

        if t > 0:
            prev_lead = melody.notes[t - 1].pitch
            prev_v = [tr.notes[t - 1].pitch for tr in harmony_tracks]
            prev_all = [prev_lead] + prev_v
            curr_all = [lead_p] + curr_v

            for idx in range(len(curr_v)):
                step_sum += abs(curr_v[idx] - prev_v[idx])
                step_count += 1

            for i in range(len(curr_all)):
                for j in range(i + 1, len(curr_all)):
                    if is_parallel_interval(
                        prev_all[i], prev_all[j], curr_all[i], curr_all[j], PERFECT_FIFTH
                    ):
                        p5_count += 1
                    if is_parallel_interval(
                        prev_all[i], prev_all[j], curr_all[i], curr_all[j], UNISON_OR_OCTAVE
                    ):
                        p8_count += 1

    return MusicalQualityReport(
        parallel_fifths_count=p5_count,
        parallel_octaves_count=p8_count,
        voice_crossing_count=crossing_count,
        out_of_range_count=out_of_range_count,
        chord_tone_ratio=round(chord_tone_hits / max(1, total_harmony_notes), 3),
        avg_voice_leading_step=round(step_sum / max(1, step_count), 3),
        harmony_distinctness_ratio=round(distinct_steps / max(1, n_notes), 3),
        interval_variety_count=len(h1_intervals),
    )


def generate_harmonies(
    melody: MelodyData,
    analysis: AnalysisResult,
    config: Optional[HarmonyConfig] = None,
) -> HarmonyResult:
    """Run Joint Multi-Voice Dynamic Programming to generate K harmony tracks."""
    cfg = config or HarmonyConfig()
    if not (1 <= cfg.num_harmonies <= 4):
        raise ValueError("num_harmonies must be between 1 and 4.")
    if cfg.style not in STYLE_PRESETS:
        raise ValueError(f"Unsupported style '{cfg.style}'. Choose from {list(STYLE_PRESETS)}.")

    weights = STYLE_PRESETS[cfg.style]
    lead_min, lead_max = melody.pitch_range
    voice_specs = default_voice_specs(
        num_harmonies=cfg.num_harmonies,
        lead_min=lead_min,
        lead_max=lead_max,
        register_mode=cfg.register_mode,
    )

    # Apply custom user voice ranges if supplied
    if cfg.voice_ranges:
        updated: list[VoiceSpec] = []
        for idx, spec in enumerate(voice_specs):
            if idx < len(cfg.voice_ranges):
                lo, hi = cfg.voice_ranges[idx]
                updated.append(
                    VoiceSpec(
                        name=spec.name,
                        min_pitch=lo,
                        max_pitch=hi,
                        preferred_offset=spec.preferred_offset,
                        midi_program=spec.midi_program,
                    )
                )
            else:
                updated.append(spec)
        voice_specs = updated

    n_notes = len(melody.notes)
    beats_per_bar = analysis.beats_per_bar

    # Step 1: Generate top-M joint candidate voicings per melody note
    step_candidates: list[list[tuple[tuple[int, ...], float]]] = []
    for note in melody.notes:
        chord = _chord_at_beat(analysis.chords, note.start_beat)
        local_beat = note.start_beat % beats_per_bar
        is_strong = local_beat < 0.25 or abs(local_beat - beats_per_bar / 2.0) < 0.25
        cands = _build_joint_candidates(
            lead_pitch=note.pitch,
            chord=chord,
            scale_pcs=analysis.key.scale_pcs,
            voice_specs=voice_specs,
            weights=weights,
            register_mode=cfg.register_mode,
            is_strong_beat=is_strong,
            beam_width=cfg.beam_width,
        )
        step_candidates.append(cands)

    # Step 2: Joint Multi-Voice Viterbi Dynamic Programming
    dp_costs: list[list[float]] = []
    backptrs: list[list[int]] = []

    dp_costs.append([c_cost for _, c_cost in step_candidates[0]])
    backptrs.append([-1] * len(step_candidates[0]))

    for t in range(1, n_notes):
        prev_lead = melody.notes[t - 1].pitch
        curr_lead = melody.notes[t].pitch
        prev_cands = step_candidates[t - 1]
        curr_cands = step_candidates[t]

        curr_dp: list[float] = []
        curr_bp: list[int] = []

        for curr_idx, (curr_voicing, emit_cost) in enumerate(curr_cands):
            best_total = float("inf")
            best_prev = 0
            for prev_idx, (prev_voicing, _) in enumerate(prev_cands):
                trans_cost = transition_voicing_cost(
                    prev_lead=prev_lead,
                    curr_lead=curr_lead,
                    prev_voicing=prev_voicing,
                    curr_voicing=curr_voicing,
                    weights=weights,
                )
                total = dp_costs[t - 1][prev_idx] + trans_cost + emit_cost
                if total < best_total:
                    best_total = total
                    best_prev = prev_idx
            curr_dp.append(best_total)
            curr_bp.append(best_prev)

        dp_costs.append(curr_dp)
        backptrs.append(curr_bp)

    # Step 3: Backtrack optimal joint voicing path
    chosen_indices = [0] * n_notes
    chosen_indices[-1] = min(range(len(dp_costs[-1])), key=lambda i: dp_costs[-1][i])
    for t in range(n_notes - 2, -1, -1):
        chosen_indices[t] = backptrs[t + 1][chosen_indices[t + 1]]

    optimal_voicings = [step_candidates[t][chosen_indices[t]][0] for t in range(n_notes)]

    # Step 4: Construct VoiceTrack objects aligned with the Lead melody
    lead_track = VoiceTrack(
        name="Lead",
        role="lead",
        notes=list(melody.notes),
        min_pitch=lead_min,
        max_pitch=lead_max,
        midi_program=0,
    )

    harmony_tracks: list[VoiceTrack] = []
    for v_idx, spec in enumerate(voice_specs):
        v_notes: list[NoteEvent] = []
        for t, lead_note in enumerate(melody.notes):
            h_pitch = optimal_voicings[t][v_idx]
            h_vel = max(20, min(127, int(round(lead_note.velocity * cfg.harmony_velocity_scale))))
            v_notes.append(
                NoteEvent(
                    pitch=h_pitch,
                    start_time=lead_note.start_time,
                    duration=lead_note.duration,
                    velocity=h_vel,
                    start_beat=lead_note.start_beat,
                    duration_beats=lead_note.duration_beats,
                )
            )
        harmony_tracks.append(
            VoiceTrack(
                name=spec.name,
                role="harmony",
                notes=v_notes,
                min_pitch=spec.min_pitch,
                max_pitch=spec.max_pitch,
                midi_program=spec.midi_program,
            )
        )

    quality = evaluate_harmony_quality(
        melody=melody,
        harmony_tracks=harmony_tracks,
        analysis=analysis,
        voice_specs=voice_specs,
    )

    # Optional sustained backing-vocal phrasing: tie consecutive same-pitch harmony notes
    # (computed AFTER quality evaluation so per-step voice-leading metrics stay exact)
    if cfg.sustain_same_pitch:
        harmony_tracks = [_tie_same_pitch_notes(tr) for tr in harmony_tracks]

    return HarmonyResult(
        lead_track=lead_track,
        harmony_tracks=harmony_tracks,
        analysis=analysis,
        config=cfg,
        quality=quality,
    )


def _tie_same_pitch_notes(track: VoiceTrack, max_gap_sec: float = 0.25) -> VoiceTrack:
    """Merge consecutive identical-pitch notes within a phrase into smooth sustained lines."""
    if len(track.notes) <= 1:
        return track

    tied: list[NoteEvent] = [track.notes[0]]
    for note in track.notes[1:]:
        prev = tied[-1]
        gap_sec = note.start_time - prev.end_time
        if note.pitch == prev.pitch and gap_sec <= max_gap_sec:
            new_end_time = max(prev.end_time, note.end_time)
            new_end_beat = max(prev.end_beat, note.end_beat)
            tied[-1] = NoteEvent(
                pitch=prev.pitch,
                start_time=prev.start_time,
                duration=round(new_end_time - prev.start_time, 6),
                velocity=max(prev.velocity, note.velocity),
                start_beat=prev.start_beat,
                duration_beats=round(new_end_beat - prev.start_beat, 6),
            )
        else:
            tied.append(note)

    return VoiceTrack(
        name=track.name,
        role=track.role,
        notes=tied,
        min_pitch=track.min_pitch,
        max_pitch=track.max_pitch,
        midi_program=track.midi_program,
    )

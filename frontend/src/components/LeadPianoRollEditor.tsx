import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChordDTO, NoteDTO } from "../types";

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const ZOOM_LEVELS = [55, 90, 140]; // px per second

function midiToLabel(pitch: number): string {
  const octave = Math.floor(pitch / 12) - 1;
  return `${NOTE_NAMES[pitch % 12]}${octave}`;
}

function isBlackKey(pitch: number): boolean {
  return [1, 3, 6, 8, 10].includes(pitch % 12);
}

// Lightweight Web Audio chime so the user hears pitch changes instantly while dragging
let previewAudioCtx: AudioContext | null = null;
function playPreviewTone(midiPitch: number): void {
  try {
    if (!previewAudioCtx) {
      previewAudioCtx = new AudioContext();
    }
    if (previewAudioCtx.state === "suspended") {
      previewAudioCtx.resume();
    }
    const now = previewAudioCtx.currentTime;
    const osc = previewAudioCtx.createOscillator();
    const gain = previewAudioCtx.createGain();
    osc.type = "triangle";
    osc.frequency.value = 440 * Math.pow(2, (midiPitch - 69) / 12);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.16, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + 0.24);
    osc.connect(gain);
    gain.connect(previewAudioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.25);
  } catch {
    // ignore audio autoplay restrictions
  }
}

export interface EditableNote {
  id: number;
  pitch: number;
  start_time: number;
  duration: number;
  velocity: number;
}

interface LeadPianoRollEditorProps {
  initialNotes: NoteDTO[];
  chords: ChordDTO[];
  totalDurationSec: number;
  saving: boolean;
  onSave: (notes: { pitch: number; start_time: number; duration: number; velocity: number }[]) => void;
}

interface DragState {
  mode: "move" | "resize";
  noteId: number;
  startX: number;
  startY: number;
  origPitch: number;
  origStart: number;
  origDuration: number;
  lastAuditionedPitch: number;
}

export const LeadPianoRollEditor: React.FC<LeadPianoRollEditorProps> = ({
  initialNotes,
  chords,
  totalDurationSec,
  saving,
  onSave,
}) => {
  const [notes, setNotes] = useState<EditableNote[]>([]);
  const [history, setHistory] = useState<EditableNote[][]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [zoomIdx, setZoomIdx] = useState(1);
  const [cursorStyle, setCursorStyle] = useState<"default" | "grab" | "ew-resize">("default");

  const nextIdRef = useRef(1);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<DragState | null>(null);

  // Sync when a new melody or re-extracted melody arrives
  useEffect(() => {
    const mapped = initialNotes.map((n, i) => ({
      id: i + 1,
      pitch: n.pitch,
      start_time: n.start_time,
      duration: n.duration,
      velocity: n.velocity,
    }));
    nextIdRef.current = mapped.length + 10;
    setNotes(mapped);
    setHistory([]);
    setSelectedId(null);
    setDirty(false);
  }, [initialNotes]);

  const pxPerSec = ZOOM_LEVELS[zoomIdx];
  const dur = Math.max(4.0, totalDurationSec + 1.0, ...notes.map((n) => n.start_time + n.duration + 0.5));
  const leftPad = 56;
  const rightPad = 24;
  const topPad = 30;
  const bottomPad = 14;
  const cssW = Math.max(920, Math.ceil(leftPad + dur * pxPerSec + rightPad));
  const cssH = 300;
  const plotW = cssW - leftPad - rightPad;
  const plotH = cssH - topPad - bottomPad;

  const { minP, maxP, rowH } = useMemo(() => {
    const pitches = notes.map((n) => n.pitch);
    const lo = pitches.length ? Math.max(36, Math.min(...pitches) - 5) : 52;
    const hi = pitches.length ? Math.min(96, Math.max(...pitches) + 5) : 80;
    const span = Math.max(16, hi - lo + 1);
    return { minP: lo, maxP: lo + span - 1, rowH: plotH / span };
  }, [notes, plotH]);

  const pushHistory = useCallback((snapshot: EditableNote[]) => {
    setHistory((prev) => [...prev.slice(-24), snapshot.map((n) => ({ ...n }))]);
  }, []);

  const selectedNote = useMemo(
    () => notes.find((n) => n.id === selectedId) || null,
    [notes, selectedId]
  );

  // Render interactive editor canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Background
    ctx.fillStyle = "#09090d";
    ctx.fillRect(0, 0, cssW, cssH);

    // Pitch rows + piano key strip on left
    for (let p = minP; p <= maxP; p++) {
      const y = topPad + (maxP - p) * rowH;
      const black = isBlackKey(p);
      ctx.fillStyle = black ? "rgba(255,255,255,0.015)" : "rgba(255,255,255,0.032)";
      ctx.fillRect(leftPad, y, plotW, rowH);

      // Left keyboard rail
      ctx.fillStyle = black ? "#18181f" : "#262630";
      ctx.fillRect(0, y, leftPad - 2, rowH - 0.5);

      const isC = p % 12 === 0;
      ctx.strokeStyle = isC ? "rgba(255,255,255,0.14)" : "rgba(255,255,255,0.04)";
      ctx.beginPath();
      ctx.moveTo(leftPad, y);
      ctx.lineTo(cssW - rightPad, y);
      ctx.stroke();

      if (isC || p === minP || p === maxP || p === selectedNote?.pitch) {
        ctx.fillStyle =
          p === selectedNote?.pitch ? "#f5d08a" : isC ? "rgba(245,245,247,0.75)" : "rgba(134,134,139,0.5)";
        ctx.font = '500 10px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
        ctx.fillText(midiToLabel(p), 8, y + Math.min(rowH - 2, rowH * 0.72));
      }
    }

    // Time grid (every 1s) & chord headers
    for (let s = 0; s <= Math.ceil(dur); s++) {
      const x = leftPad + (s / dur) * plotW;
      ctx.strokeStyle = "rgba(255,255,255,0.05)";
      ctx.beginPath();
      ctx.moveTo(x, topPad);
      ctx.lineTo(x, cssH - bottomPad);
      ctx.stroke();
    }

    let lastLblX = -100;
    chords.forEach((ch) => {
      const x = leftPad + (ch.start_time / dur) * plotW;
      ctx.strokeStyle = "rgba(255,255,255,0.12)";
      ctx.beginPath();
      ctx.moveTo(x, topPad);
      ctx.lineTo(x, cssH - bottomPad);
      ctx.stroke();
      if (x >= lastLblX + 10) {
        ctx.fillStyle = "rgba(245,245,247,0.82)";
        ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
        ctx.fillText(ch.symbol, x + 6, 19);
        lastLblX = x + 6 + ctx.measureText(ch.symbol).width + 12;
      }
    });

    // Draw editable lead notes
    for (const n of notes) {
      const x = leftPad + (n.start_time / dur) * plotW;
      const w = Math.max(8, (n.duration / dur) * plotW - 1);
      const y = topPad + (maxP - n.pitch) * rowH + 1;
      const h = Math.max(6, rowH - 2);
      const isSel = n.id === selectedId;

      ctx.save();
      ctx.fillStyle = isSel ? "#ffffff" : "#f5d08a";
      ctx.shadowColor = isSel ? "rgba(255,255,255,0.55)" : "rgba(245,208,138,0.28)";
      ctx.shadowBlur = isSel ? 12 : 4;
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, Math.min(4, h / 2));
      ctx.fill();

      // Right resize handle indicator
      ctx.fillStyle = isSel ? "rgba(0,0,0,0.45)" : "rgba(0,0,0,0.25)";
      ctx.fillRect(x + w - 3, y + 2, 2, Math.max(2, h - 4));
      ctx.restore();
    }

    ctx.restore();
  }, [notes, chords, dur, cssW, cssH, plotW, minP, maxP, rowH, selectedId, selectedNote]);

  // Helper: convert mouse event to canvas CSS coordinates
  const getCanvasCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  // Hit-test note under (x, y)
  const hitTestNote = (x: number, y: number): { note: EditableNote; edge: boolean } | null => {
    for (let i = notes.length - 1; i >= 0; i--) {
      const n = notes[i];
      const nx = leftPad + (n.start_time / dur) * plotW;
      const nw = Math.max(8, (n.duration / dur) * plotW - 1);
      const ny = topPad + (maxP - n.pitch) * rowH;
      const nh = Math.max(8, rowH);
      if (x >= nx - 2 && x <= nx + nw + 3 && y >= ny - 2 && y <= ny + nh + 2) {
        const nearRightEdge = x >= nx + nw - 7;
        return { note: n, edge: nearRightEdge };
      }
    }
    return null;
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { x, y } = getCanvasCoords(e);
    const hit = hitTestNote(x, y);
    if (!hit) {
      setSelectedId(null);
      return;
    }
    setSelectedId(hit.note.id);
    playPreviewTone(hit.note.pitch);
    pushHistory(notes);
    dragRef.current = {
      mode: hit.edge ? "resize" : "move",
      noteId: hit.note.id,
      startX: x,
      startY: y,
      origPitch: hit.note.pitch,
      origStart: hit.note.start_time,
      origDuration: hit.note.duration,
      lastAuditionedPitch: hit.note.pitch,
    };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { x, y } = getCanvasCoords(e);
    const drag = dragRef.current;

    if (!drag) {
      const hit = hitTestNote(x, y);
      setCursorStyle(hit ? (hit.edge ? "ew-resize" : "grab") : "default");
      return;
    }

    const dx = x - drag.startX;
    const dy = y - drag.startY;
    const dtSec = (dx / plotW) * dur;

    if (drag.mode === "resize") {
      const nextDur = Math.max(0.06, Math.round((drag.origDuration + dtSec) * 100) / 100);
      setNotes((prev) =>
        prev.map((n) => (n.id === drag.noteId ? { ...n, duration: nextDur } : n))
      );
      setDirty(true);
    } else {
      const dPitch = Math.round(-dy / rowH);
      const nextPitch = Math.max(24, Math.min(108, drag.origPitch + dPitch));
      const nextStart = Math.max(0, Math.round((drag.origStart + dtSec) * 100) / 100);
      if (nextPitch !== drag.lastAuditionedPitch) {
        playPreviewTone(nextPitch);
        drag.lastAuditionedPitch = nextPitch;
      }
      setNotes((prev) =>
        prev.map((n) =>
          n.id === drag.noteId ? { ...n, pitch: nextPitch, start_time: nextStart } : n
        )
      );
      setDirty(true);
    }
  };

  const handleMouseUp = () => {
    dragRef.current = null;
  };

  const handleDoubleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { x, y } = getCanvasCoords(e);
    if (x < leftPad || y < topPad || y > cssH - bottomPad) return;
    if (hitTestNote(x, y)) return;

    const pitch = Math.max(24, Math.min(108, Math.round(maxP - (y - topPad) / rowH)));
    const startSec = Math.max(0, Math.round(((x - leftPad) / plotW) * dur * 100) / 100);
    const newNote: EditableNote = {
      id: nextIdRef.current++,
      pitch,
      start_time: startSec,
      duration: 0.35,
      velocity: 90,
    };
    pushHistory(notes);
    setNotes((prev) => [...prev, newNote].sort((a, b) => a.start_time - b.start_time));
    setSelectedId(newNote.id);
    setDirty(true);
    playPreviewTone(pitch);
  };

  const nudgeSelectedPitch = (delta: number) => {
    if (!selectedNote) return;
    const nextPitch = Math.max(24, Math.min(108, selectedNote.pitch + delta));
    pushHistory(notes);
    setNotes((prev) =>
      prev.map((n) => (n.id === selectedNote.id ? { ...n, pitch: nextPitch } : n))
    );
    setDirty(true);
    playPreviewTone(nextPitch);
  };

  const deleteSelected = () => {
    if (!selectedNote || notes.length <= 1) return;
    pushHistory(notes);
    setNotes((prev) => prev.filter((n) => n.id !== selectedNote.id));
    setSelectedId(null);
    setDirty(true);
  };

  const handleUndo = () => {
    if (history.length === 0) return;
    const last = history[history.length - 1];
    setHistory((prev) => prev.slice(0, -1));
    setNotes(last);
    setDirty(true);
  };

  // Keyboard shortcuts when editor is focused
  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!selectedNote) return;
    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      deleteSelected();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      nudgeSelectedPitch(1);
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      nudgeSelectedPitch(-1);
    }
  };

  const handleApply = () => {
    onSave(
      notes.map((n) => ({
        pitch: n.pitch,
        start_time: n.start_time,
        duration: n.duration,
        velocity: n.velocity,
      }))
    );
    setDirty(false);
  };

  return (
    <div className="editor-shell" tabIndex={0} onKeyDown={handleKeyDown}>
      <div className="editor-toolbar">
        <div className="editor-left-tools">
          {selectedNote ? (
            <>
              <span className="selected-pill">
                {midiToLabel(selectedNote.pitch)} · {selectedNote.start_time.toFixed(2)}s ·{" "}
                {selectedNote.duration.toFixed(2)}s
              </span>
              <button
                type="button"
                className="zoom-btn"
                title="Pitch +1 semitone (↑)"
                onClick={() => nudgeSelectedPitch(1)}
              >
                ↑
              </button>
              <button
                type="button"
                className="zoom-btn"
                title="Pitch -1 semitone (↓)"
                onClick={() => nudgeSelectedPitch(-1)}
              >
                ↓
              </button>
              <button
                type="button"
                className="btn-danger-sm"
                disabled={notes.length <= 1}
                onClick={deleteSelected}
              >
                Delete
              </button>
            </>
          ) : (
            <span className="editor-hint">
              Drag notes to move pitch/time · Drag right edge to resize · Double-click grid to add
            </span>
          )}
        </div>

        <div className="editor-right-tools">
          <button
            type="button"
            className="btn-apple-glass sm"
            disabled={history.length === 0}
            onClick={handleUndo}
          >
            Undo
          </button>
          <button
            type="button"
            className="zoom-btn"
            disabled={zoomIdx === 0}
            onClick={() => setZoomIdx((z) => Math.max(0, z - 1))}
          >
            −
          </button>
          <button
            type="button"
            className="zoom-btn"
            disabled={zoomIdx === ZOOM_LEVELS.length - 1}
            onClick={() => setZoomIdx((z) => Math.min(ZOOM_LEVELS.length - 1, z + 1))}
          >
            +
          </button>
          <button
            type="button"
            className={dirty ? "btn-apple-white sm" : "btn-apple-glass sm"}
            disabled={!dirty || saving}
            onClick={handleApply}
          >
            {saving ? "Saving..." : dirty ? "Apply Edits & Update Preview" : "Saved"}
          </button>
        </div>
      </div>

      <div className="piano-roll-scroll">
        <canvas
          ref={canvasRef}
          className="piano-roll-canvas"
          style={{ cursor: cursorStyle }}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onDoubleClick={handleDoubleClick}
        />
      </div>
    </div>
  );
};

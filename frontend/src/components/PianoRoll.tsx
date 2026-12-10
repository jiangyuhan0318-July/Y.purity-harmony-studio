import React, { useEffect, useRef, useState } from "react";
import type { ChordDTO, TrackDTO } from "../types";

// Apple-inspired refined luminous palette: Champagne Gold, Ice Blue, Soft Iris, Mint, Coral
const TRACK_COLORS = [
  { fill: "#f5d08a", glow: "rgba(245, 208, 138, 0.35)" },
  { fill: "#64d2ff", glow: "rgba(100, 210, 255, 0.30)" },
  { fill: "#bf5af2", glow: "rgba(191, 90, 242, 0.28)" },
  { fill: "#30d158", glow: "rgba(48, 209, 88, 0.28)" },
  { fill: "#ff6482", glow: "rgba(255, 100, 130, 0.28)" },
];

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const ZOOM_LEVELS = [45, 78, 120]; // pixels per second

function midiToLabel(pitch: number): string {
  const octave = Math.floor(pitch / 12) - 1;
  return `${NOTE_NAMES[pitch % 12]}${octave}`;
}

interface PianoRollProps {
  tracks: TrackDTO[];
  chords: ChordDTO[];
  totalDurationSec: number;
  currentTimeSec: number;
}

export const PianoRoll: React.FC<PianoRollProps> = ({
  tracks,
  chords,
  totalDurationSec,
  currentTimeSec,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [zoomIdx, setZoomIdx] = useState(1); // default 78 px/sec

  const pxPerSec = ZOOM_LEVELS[zoomIdx];
  const dur = Math.max(2.0, totalDurationSec);
  const leftPad = 52;
  const rightPad = 24;
  const cssW = Math.max(920, Math.ceil(leftPad + dur * pxPerSec + rightPad));
  const cssH = 280;

  // Auto-follow playhead smoothly during playback
  useEffect(() => {
    const container = scrollRef.current;
    if (!container || currentTimeSec <= 0) return;
    const playheadX = leftPad + currentTimeSec * pxPerSec;
    const viewLeft = container.scrollLeft;
    const viewRight = viewLeft + container.clientWidth;
    if (playheadX > viewRight - 140 || playheadX < viewLeft + 60) {
      container.scrollLeft = Math.max(0, playheadX - container.clientWidth * 0.3);
    }
  }, [currentTimeSec, pxPerSec]);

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

    // Subtle obsidian gradient surface
    const bgGrad = ctx.createLinearGradient(0, 0, 0, cssH);
    bgGrad.addColorStop(0, "#0b0b0f");
    bgGrad.addColorStop(1, "#060608");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, cssW, cssH);

    const allPitches = tracks.flatMap((t) => t.notes.map((n) => n.pitch));
    const minP = allPitches.length ? Math.min(...allPitches) - 3 : 48;
    const maxP = allPitches.length ? Math.max(...allPitches) + 3 : 84;
    const pitchSpan = Math.max(12, maxP - minP + 1);

    const topPad = 34;
    const bottomPad = 14;
    const plotW = cssW - leftPad - rightPad;
    const plotH = cssH - topPad - bottomPad;
    const rowH = plotH / pitchSpan;

    // Hairline pitch lanes
    for (let p = minP; p <= maxP; p++) {
      const y = topPad + (maxP - p) * rowH;
      const isC = p % 12 === 0;
      ctx.strokeStyle = isC ? "rgba(255, 255, 255, 0.12)" : "rgba(255, 255, 255, 0.035)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(leftPad, y);
      ctx.lineTo(cssW - rightPad, y);
      ctx.stroke();

      if (isC || p === minP || p === maxP) {
        ctx.fillStyle = isC ? "rgba(245, 245, 247, 0.58)" : "rgba(134, 134, 139, 0.45)";
        ctx.font = '500 10px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
        ctx.fillText(midiToLabel(p), 10, y + Math.max(8, rowH * 0.65));
      }
    }

    // Bar dividers & non-overlapping chord headers
    let lastLabelRight = -100;
    chords.forEach((ch) => {
      const x = leftPad + (ch.start_time / dur) * plotW;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
      ctx.beginPath();
      ctx.moveTo(x, topPad);
      ctx.lineTo(x, cssH - bottomPad);
      ctx.stroke();

      if (x >= lastLabelRight + 8) {
        ctx.fillStyle = "rgba(245, 245, 247, 0.90)";
        ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
        ctx.fillText(ch.symbol, x + 7, 21);
        const symW = ctx.measureText(ch.symbol).width;

        ctx.fillStyle = "rgba(134, 134, 139, 0.65)";
        ctx.font = '400 10px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
        const barTxt = `B${ch.bar_index + 1}`;
        ctx.fillText(barTxt, x + 7 + symW + 5, 21);
        lastLabelRight = x + 7 + symW + 5 + ctx.measureText(barTxt).width;
      }
    });

    // Note capsules (harmonies underneath, lead on top)
    for (let tIdx = tracks.length - 1; tIdx >= 0; tIdx--) {
      const tr = tracks[tIdx];
      const palette = TRACK_COLORS[tIdx % TRACK_COLORS.length];

      for (const n of tr.notes) {
        const x = leftPad + (n.start_time / dur) * plotW;
        const w = Math.max(6, (n.duration / dur) * plotW - 1.5);
        const y = topPad + (maxP - n.pitch) * rowH + 1;
        const h = Math.max(5.5, rowH - 2.2);
        const isActive =
          currentTimeSec > 0 &&
          currentTimeSec >= n.start_time &&
          currentTimeSec <= n.start_time + n.duration;

        ctx.save();
        ctx.shadowColor = palette.glow;
        ctx.shadowBlur = isActive ? 14 : tr.role === "lead" ? 6 : 3;
        ctx.fillStyle = palette.fill;
        ctx.globalAlpha = isActive ? 1.0 : tr.role === "lead" ? 0.95 : 0.78;
        ctx.beginPath();
        ctx.roundRect(x, y, w, h, Math.min(4, h / 2));
        ctx.fill();
        ctx.restore();
      }
    }

    // Crisp luminous playhead
    if (currentTimeSec > 0 && currentTimeSec <= dur) {
      const px = leftPad + (currentTimeSec / dur) * plotW;
      ctx.save();
      ctx.shadowColor = "rgba(255, 255, 255, 0.75)";
      ctx.shadowBlur = 10;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, topPad - 4);
      ctx.lineTo(px, cssH - bottomPad);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [tracks, chords, dur, cssW, cssH, currentTimeSec]);

  return (
    <div className="piano-roll-shell">
      <div className="piano-roll-toolbar">
        <div className="piano-roll-legend">
          {tracks.map((tr, i) => (
            <span key={tr.track_id} className="legend-chip">
              <span
                className="legend-dot"
                style={{ backgroundColor: TRACK_COLORS[i % TRACK_COLORS.length].fill }}
              />
              {tr.name}
            </span>
          ))}
        </div>
        <div className="zoom-controls">
          <span className="zoom-label">Timeline Zoom</span>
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
        </div>
      </div>

      <div ref={scrollRef} className="piano-roll-scroll">
        <canvas ref={canvasRef} className="piano-roll-canvas" />
      </div>
    </div>
  );
};

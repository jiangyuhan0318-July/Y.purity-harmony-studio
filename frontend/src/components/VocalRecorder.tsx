import React, { useEffect, useRef, useState } from "react";

export interface RecordedTake {
  id: number;
  label: string;
  file: File;
  url: string;
  durationSec: number;
}

interface VocalRecorderProps {
  busy: boolean;
  onAnalyzeTakes: (datasetName: string, files: File[]) => Promise<void>;
}

/** Encode mono Float32 PCM chunks into a standard 16-bit PCM WAV Blob. */
function encodeWavBlob(chunks: Float32Array[], sampleRate: number): Blob {
  const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
  const buffer = new ArrayBuffer(44 + totalLen * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + totalLen * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // Byte rate
  view.setUint16(32, 2, true); // Block align
  view.setUint16(34, 16, true); // Bits per sample
  writeStr(36, "data");
  view.setUint32(40, totalLen * 2, true);

  let offset = 44;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      const s = Math.max(-1, Math.min(1, chunk[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function formatClock(sec: number): string {
  const m = Math.floor(sec / 60)
    .toString()
    .padStart(2, "0");
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

export const VocalRecorder: React.FC<VocalRecorderProps> = ({ busy, onAnalyzeTakes }) => {
  const [recording, setRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [clipping, setClipping] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [profileName, setProfileName] = useState("my_voice_40k");
  const [takes, setTakes] = useState<RecordedTake[]>([]);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const barsRef = useRef<number[]>(new Array(96).fill(0.03));
  const startTimeRef = useRef<number>(0);
  const rafRef = useRef<number>(0);
  const takeIdRef = useRef<number>(1);

  const cleanupAudioNodes = () => {
    cancelAnimationFrame(rafRef.current);
    if (processorRef.current) {
      try {
        processorRef.current.disconnect();
      } catch {
        // ignore
      }
      processorRef.current = null;
    }
    if (analyserRef.current) {
      try {
        analyserRef.current.disconnect();
      } catch {
        // ignore
      }
      analyserRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  };

  useEffect(() => {
    return () => {
      cleanupAudioNodes();
      if (ctxRef.current) {
        ctxRef.current.close().catch(() => {});
      }
    };
  }, []);

  // Draw crisp Apple Voice Memos style scrolling level waveform
  const drawWaveform = (active: boolean) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 720;
    const cssH = 84;
    if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    // Center hairline
    ctx.strokeStyle = "rgba(134, 134, 139, 0.22)";
    ctx.beginPath();
    ctx.moveTo(0, cssH / 2);
    ctx.lineTo(cssW, cssH / 2);
    ctx.stroke();

    const bars = barsRef.current;
    const barCount = bars.length;
    const gap = cssW / barCount;
    const barW = Math.max(2, gap * 0.56);

    for (let i = 0; i < barCount; i++) {
      const amp = bars[i];
      const h = Math.max(3, amp * (cssH - 14));
      const x = i * gap + (gap - barW) / 2;
      const y = (cssH - h) / 2;
      ctx.fillStyle = active
        ? amp > 0.88
          ? "#ff3b30"
          : "#0071e3"
        : "rgba(134, 134, 139, 0.35)";
      ctx.beginPath();
      ctx.roundRect(x, y, barW, h, barW / 2);
      ctx.fill();
    }
    ctx.restore();
  };

  useEffect(() => {
    drawWaveform(false);
  }, []);

  const startRecording = async () => {
    setMicError(null);
    setClipping(false);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      });
      streamRef.current = stream;

      const audioCtx = new AudioContext();
      ctxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);

      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      analyserRef.current = analyser;

      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;
      chunksRef.current = [];

      // Keep silent sink node so ScriptProcessorNode stays active without mic feedback
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;

      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        chunksRef.current.push(new Float32Array(input));
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioCtx.destination);

      barsRef.current = new Array(96).fill(0.03);
      startTimeRef.current = performance.now();
      setElapsedSec(0);
      setRecording(true);

      const timeBuf = new Float32Array(analyser.fftSize);
      let frameCounter = 0;

      const tick = () => {
        if (!analyserRef.current) return;
        analyserRef.current.getFloatTimeDomainData(timeBuf);

        let sumSq = 0;
        let peak = 0;
        for (let i = 0; i < timeBuf.length; i++) {
          const v = Math.abs(timeBuf[i]);
          if (v > peak) peak = v;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / timeBuf.length);
        if (peak >= 0.96) setClipping(true);

        // Shift scrolling waveform every 2nd animation frame (~30 bars/sec)
        if (frameCounter % 2 === 0) {
          const visualAmp = Math.min(1, Math.pow(rms * 3.8, 0.72));
          barsRef.current.shift();
          barsRef.current.push(Math.max(0.04, visualAmp));
        }
        frameCounter++;

        setElapsedSec((performance.now() - startTimeRef.current) / 1000);
        drawWaveform(true);
        rafRef.current = requestAnimationFrame(tick);
      };

      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      setMicError(
        err instanceof Error
          ? `Microphone access failed: ${err.message}`
          : "Microphone access was denied."
      );
    }
  };

  const stopRecording = () => {
    if (!recording) return;
    const sr = ctxRef.current?.sampleRate || 44100;
    const captured = chunksRef.current;
    const dur = Math.max(0.1, (performance.now() - startTimeRef.current) / 1000);

    cleanupAudioNodes();
    if (ctxRef.current) {
      ctxRef.current.close().catch(() => {});
      ctxRef.current = null;
    }
    setRecording(false);
    drawWaveform(false);

    if (captured.length === 0) return;

    const blob = encodeWavBlob(captured, sr);
    const id = takeIdRef.current++;
    const file = new File([blob], `take_${String(id).padStart(2, "0")}.wav`, {
      type: "audio/wav",
    });
    const url = URL.createObjectURL(blob);

    setTakes((prev) => [
      ...prev,
      {
        id,
        label: `Take ${id}`,
        file,
        url,
        durationSec: Math.round(dur * 10) / 10,
      },
    ]);
  };

  const deleteTake = (id: number) => {
    setTakes((prev) => {
      const target = prev.find((t) => t.id === id);
      if (target) URL.revokeObjectURL(target.url);
      return prev.filter((t) => t.id !== id);
    });
  };

  const handleRerecordLast = () => {
    if (takes.length > 0) {
      deleteTake(takes[takes.length - 1].id);
    }
    startRecording();
  };

  const handleSubmitTakes = async () => {
    if (takes.length === 0) return;
    await onAnalyzeTakes(
      profileName.trim() || "my_voice_40k",
      takes.map((t) => t.file)
    );
  };

  const totalTakeSec = takes.reduce((acc, t) => acc + t.durationSec, 0);

  return (
    <div className="recorder-box">
      <div className="recorder-top">
        <div className="recorder-controls">
          {!recording ? (
            <button
              type="button"
              className="btn-record"
              disabled={busy}
              onClick={startRecording}
            >
              <span className="rec-dot" />
              Start Recording
            </button>
          ) : (
            <button type="button" className="btn-record active" onClick={stopRecording}>
              <span className="rec-square" />
              Stop ({formatClock(elapsedSec)})
            </button>
          )}

          {!recording && takes.length > 0 && (
            <button
              type="button"
              className="btn-outline-pill sm"
              disabled={busy}
              onClick={handleRerecordLast}
            >
              Re-record Last Take
            </button>
          )}
        </div>

        <div className="recorder-status">
          {clipping && <span className="clip-warn">Mic clipping detected — step back slightly</span>}
          <span className="rec-timer">
            {recording ? `LIVE · ${formatClock(elapsedSec)}` : `${takes.length} take(s) · ${totalTakeSec.toFixed(1)}s`}
          </span>
        </div>
      </div>

      {micError && <div className="notice error">{micError}</div>}

      <div className="waveform-frame">
        <canvas ref={canvasRef} className="waveform-canvas" />
      </div>

      {takes.length > 0 && (
        <div className="takes-panel">
          <div className="takes-list">
            {takes.map((t) => (
              <div key={t.id} className="take-row">
                <div className="take-meta">
                  <strong>{t.label}</strong>
                  <span>{t.durationSec.toFixed(1)}s · Uncompressed WAV</span>
                </div>
                <audio controls src={t.url} className="take-audio" />
                <button
                  type="button"
                  className="btn-danger-sm"
                  disabled={busy}
                  onClick={() => deleteTake(t.id)}
                >
                  Delete
                </button>
              </div>
            ))}
          </div>

          <div className="takes-submit-bar">
            <input
              className="apple-input"
              type="text"
              placeholder="Singer Profile / Model Name"
              value={profileName}
              onChange={(e) => setProfileName(e.target.value)}
            />
            <button
              type="button"
              className="btn-primary-pill sm"
              disabled={busy || recording}
              onClick={handleSubmitTakes}
            >
              {busy ? "Analyzing Range..." : "Analyze Range & Prepare Dataset (.zip)"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

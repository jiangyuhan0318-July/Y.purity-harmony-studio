/**
 * Sample-accurate multi-track Web Audio API player.
 * Loads pre-rendered track WAVs into AudioBuffers and schedules all
 * AudioBufferSourceNodes at the exact same AudioContext timestamp.
 */

export interface TrackMixerState {
  volume: number; // 0.0 .. 1.5
  muted: boolean;
  solo: boolean;
}

export class MultiTrackPlayer {
  private ctx: AudioContext | null = null;
  private buffers: AudioBuffer[] = [];
  private sources: AudioBufferSourceNode[] = [];
  private gains: GainNode[] = [];
  private mixer: TrackMixerState[] = [];
  private isPlaying = false;
  private startCtxTime = 0;
  private durationSec = 0;
  private rafId: number | null = null;
  private onProgress?: (sec: number, playing: boolean) => void;

  async loadTracks(
    wavUrls: string[],
    initialMixer: TrackMixerState[],
    onProgress?: (sec: number, playing: boolean) => void
  ): Promise<number> {
    this.stop();
    this.onProgress = onProgress;
    if (!this.ctx) {
      this.ctx = new AudioContext();
    }

    const decoded: AudioBuffer[] = [];
    for (const url of wavUrls) {
      const resp = await fetch(`${url}?t=${Date.now()}`);
      const arr = await resp.arrayBuffer();
      const buf = await this.ctx.decodeAudioData(arr);
      decoded.push(buf);
    }

    this.buffers = decoded;
    this.mixer = initialMixer.map((m) => ({ ...m }));
    this.durationSec = decoded.reduce((acc, b) => Math.max(acc, b.duration), 0);
    return this.durationSec;
  }

  private effectiveGain(idx: number): number {
    const anySolo = this.mixer.some((m) => m.solo);
    const st = this.mixer[idx];
    if (!st) return 0;
    if (st.muted) return 0;
    if (anySolo && !st.solo) return 0;
    return st.volume;
  }

  updateMixer(nextMixer: TrackMixerState[]): void {
    this.mixer = nextMixer.map((m) => ({ ...m }));
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    this.gains.forEach((gainNode, idx) => {
      gainNode.gain.setTargetAtTime(this.effectiveGain(idx), now, 0.015);
    });
  }

  async play(): Promise<void> {
    if (!this.ctx || this.buffers.length === 0) return;
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
    this.stop();

    const startAt = this.ctx.currentTime + 0.04;
    this.startCtxTime = startAt;
    this.sources = [];
    this.gains = [];

    this.buffers.forEach((buf, idx) => {
      const src = this.ctx!.createBufferSource();
      src.buffer = buf;
      const gain = this.ctx!.createGain();
      gain.gain.value = this.effectiveGain(idx);
      src.connect(gain);
      gain.connect(this.ctx!.destination);
      src.start(startAt);
      this.sources.push(src);
      this.gains.push(gain);
    });

    this.isPlaying = true;
    const tick = () => {
      if (!this.isPlaying || !this.ctx) return;
      const elapsed = Math.max(0, this.ctx.currentTime - this.startCtxTime);
      if (elapsed >= this.durationSec) {
        this.stop();
        this.onProgress?.(0, false);
        return;
      }
      this.onProgress?.(elapsed, true);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop(): void {
    this.isPlaying = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    for (const src of this.sources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // already stopped
      }
    }
    for (const g of this.gains) {
      try {
        g.disconnect();
      } catch {
        // ignore
      }
    }
    this.sources = [];
    this.gains = [];
    this.onProgress?.(0, false);
  }
}

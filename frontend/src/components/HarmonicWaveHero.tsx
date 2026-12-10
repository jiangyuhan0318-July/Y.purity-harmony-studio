import React, { useEffect, useRef } from "react";

interface HarmonicWaveHeroProps {
  theme: "light" | "dark";
}

/**
 * Mouse-reactive 60fps acoustic harmonic ribbon canvas inspired by Apple's
 * Spatial Audio & AirPods product pages. Three intertwined harmonic waves
 * (Lead + Harmony 1 + Harmony 2) smoothly bend and ripple toward the cursor
 * with spring-damped inertia and subtle scroll parallax.
 */
export const HarmonicWaveHero: React.FC<HarmonicWaveHeroProps> = ({ theme }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mouseRef = useRef({ x: 0.5, y: 0.5, tx: 0.5, ty: 0.5, active: false });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let time = 0;

    const resize = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = parent.clientWidth;
      const h = parent.clientHeight;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener("resize", resize);

    const onMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      mouseRef.current.tx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      mouseRef.current.ty = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      mouseRef.current.active = true;
    };

    const onLeave = () => {
      mouseRef.current.tx = 0.5;
      mouseRef.current.ty = 0.5;
      mouseRef.current.active = false;
    };

    window.addEventListener("mousemove", onMove, { passive: true });
    window.addEventListener("mouseleave", onLeave);

    const waves =
      theme === "light"
        ? [
            { freq: 1.6, amp: 34, speed: 0.011, color: "rgba(0, 113, 227, 0.28)", width: 2.2, phase: 0 },
            { freq: 2.1, amp: 24, speed: 0.015, color: "rgba(29, 29, 31, 0.16)", width: 1.6, phase: 1.8 },
            { freq: 1.25, amp: 42, speed: 0.008, color: "rgba(110, 110, 115, 0.18)", width: 1.3, phase: 3.4 },
            { freq: 2.6, amp: 16, speed: 0.018, color: "rgba(0, 113, 227, 0.14)", width: 1.1, phase: 4.9 },
          ]
        : [
            { freq: 1.6, amp: 34, speed: 0.011, color: "rgba(245, 245, 247, 0.34)", width: 2.1, phase: 0 },
            { freq: 2.1, amp: 24, speed: 0.015, color: "rgba(41, 151, 255, 0.32)", width: 1.6, phase: 1.8 },
            { freq: 1.25, amp: 42, speed: 0.008, color: "rgba(180, 180, 190, 0.18)", width: 1.3, phase: 3.4 },
            { freq: 2.6, amp: 16, speed: 0.018, color: "rgba(245, 208, 138, 0.22)", width: 1.1, phase: 4.9 },
          ];

    const render = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const w = parent.clientWidth;
      const h = parent.clientHeight;

      // Smooth spring-like damping toward target cursor position
      const m = mouseRef.current;
      m.x += (m.tx - m.x) * 0.06;
      m.y += (m.ty - m.y) * 0.06;

      ctx.clearRect(0, 0, w, h);

      const scrollShift = Math.min(80, window.scrollY * 0.12);
      const centerY = h * 0.56 - scrollShift * 0.35;
      const cursorX = m.x * w;
      const cursorY = m.y * h;

      waves.forEach((wv, idx) => {
        ctx.beginPath();
        const step = 6;
        for (let x = 0; x <= w + step; x += step) {
          const nx = x / w;
          // Edge taper so waves fade cleanly into margins
          const taper = Math.sin(nx * Math.PI);
          // Distance-based cursor magnetic lift
          const dx = x - cursorX;
          const influence = Math.exp(-(dx * dx) / (w * w * 0.055));
          const cursorPull = (cursorY - centerY) * 0.22 * influence * (1 - idx * 0.14);

          const y =
            centerY +
            (idx - 1.5) * 14 +
            Math.sin(nx * Math.PI * 2 * wv.freq + time * wv.speed * 60 + wv.phase) *
              wv.amp *
              taper +
            Math.cos(nx * Math.PI * 3.2 - time * 0.45 + idx) * (wv.amp * 0.32) * taper +
            cursorPull;

          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = wv.color;
        ctx.lineWidth = wv.width;
        ctx.lineCap = "round";
        ctx.stroke();
      });

      time += 0.016;
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseleave", onLeave);
    };
  }, [theme]);

  return <canvas ref={canvasRef} className="hero-wave-canvas" aria-hidden="true" />;
};

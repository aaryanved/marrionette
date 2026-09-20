import { useEffect, useRef, useState } from 'react';
import { SimulationRuntime, type RuntimeStats } from '../runtime.js';

interface Props {
  onStats: (stats: RuntimeStats) => void;
  onRuntime: (runtime: SimulationRuntime | null) => void;
}

/**
 * The centerpiece: the simulated robot under real physics.
 *
 * Phase 2 runs the simulation with no control at all, so the robot falls from
 * its home pose. That is the point — the physics and the renderer have to be
 * right before any control logic is layered on top of them.
 */
export function Stage({ onStats, onRuntime }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const runtime = new SimulationRuntime();
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const onThemeChange = () => runtime.setTheme(media.matches);
    media.addEventListener('change', onThemeChange);

    const offStats = runtime.onStats(onStats);
    onRuntime(runtime);

    runtime.start(canvas, media.matches).catch((cause: unknown) => {
      setError(cause instanceof Error ? cause.message : 'Simulation failed to start.');
    });

    return () => {
      media.removeEventListener('change', onThemeChange);
      offStats();
      onRuntime(null);
      runtime.stop();
    };
  }, [onStats, onRuntime]);

  return (
    <>
      <canvas ref={canvasRef} className="stage__canvas" />
      {error ? <p className="stage__error">{error}</p> : null}
    </>
  );
}

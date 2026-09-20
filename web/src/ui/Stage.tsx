import { useEffect, useRef, useState } from 'react';
import type { PoseStream } from '../pose/poseStream.js';
import { SimulationRuntime, type RuntimeStats } from '../runtime.js';

interface Props {
  stream: PoseStream;
  onStats: (stats: RuntimeStats) => void;
  onRuntime: (runtime: SimulationRuntime | null) => void;
}

/**
 * The centerpiece: the simulated robot under real physics.
 *
 * The robot is driven kinematically from the retargeted pose while the
 * control stages are being built: joint angles are written straight into the
 * simulation state and the root is pinned, so what is on screen is the
 * retargeting result and nothing else.
 */
export function Stage({ stream, onStats, onRuntime }: Props) {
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

    runtime.start(canvas, media.matches, stream).catch((cause: unknown) => {
      setError(cause instanceof Error ? cause.message : 'Simulation failed to start.');
    });

    return () => {
      media.removeEventListener('change', onThemeChange);
      offStats();
      onRuntime(null);
      runtime.stop();
    };
  }, [stream, onStats, onRuntime]);

  return (
    <>
      <canvas ref={canvasRef} className="stage__canvas" />
      {error ? <p className="stage__error">{error}</p> : null}
    </>
  );
}

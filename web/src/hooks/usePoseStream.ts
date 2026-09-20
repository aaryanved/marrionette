import { useEffect, useMemo, useRef, useState } from 'react';
import { PoseStream } from '../pose/poseStream.js';
import type { CameraStatus, PoseFrame, PoseSourceKind } from '../types.js';

export interface PoseStreamBinding {
  stream: PoseStream;
  status: CameraStatus;
  source: PoseSourceKind | null;
}

/**
 * Create the pose stream once per mount and expose only low-frequency state
 * to React. Per-frame data is delivered through stream.onFrame so that pose
 * updates never trigger a re-render.
 */
export function usePoseStream(): PoseStreamBinding {
  const stream = useMemo(() => new PoseStream(), []);
  const [status, setStatus] = useState<CameraStatus>({ state: 'idle' });
  const [source, setSource] = useState<PoseSourceKind | null>(null);

  useEffect(() => {
    const offStatus = stream.onStatus(setStatus);
    const offSource = stream.onSourceChange(setSource);
    void stream.startFallback();
    return () => {
      offStatus();
      offSource();
      stream.dispose();
    };
  }, [stream]);

  return { stream, status, source };
}

export interface PoseStats {
  fps: number;
  inferenceMs: number;
  confidence: number;
  state: PoseFrame['quality']['state'];
}

/** Sample the pose stream into React state at a readable rate. */
export function usePoseStats(stream: PoseStream, intervalMs = 400): PoseStats {
  const [stats, setStats] = useState<PoseStats>({
    fps: 0,
    inferenceMs: 0,
    confidence: 0,
    state: 'lost',
  });
  const accumulator = useRef({ frames: 0, inference: 0, confidence: 0, since: performance.now() });

  useEffect(() => {
    const acc = accumulator.current;
    const off = stream.onFrame((frame) => {
      acc.frames += 1;
      acc.inference += frame.inferenceMs;
      acc.confidence = frame.quality.confidence;
      const elapsed = performance.now() - acc.since;
      if (elapsed >= intervalMs) {
        setStats({
          fps: (acc.frames * 1000) / elapsed,
          inferenceMs: acc.inference / Math.max(1, acc.frames),
          confidence: acc.confidence,
          state: frame.quality.state,
        });
        acc.frames = 0;
        acc.inference = 0;
        acc.since = performance.now();
      }
    });
    return off;
  }, [stream, intervalMs]);

  return stats;
}

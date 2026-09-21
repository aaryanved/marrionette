import { useCallback, useRef, useState } from 'react';
import type { SimulationRuntime } from '../runtime.js';

interface Props {
  runtime: SimulationRuntime | null;
  disabled: boolean;
}

/** Directions around the robot, clockwise from straight ahead. */
const DIRECTIONS = [
  { label: '↑', deg: 0 },
  { label: '→', deg: -90 },
  { label: '↓', deg: 180 },
  { label: '←', deg: 90 },
] as const;

const MIN_N = 50;
const MAX_N = 400;
const DEFAULT_N = 150;

/** One push at a time, and a moment to see what happened. */
const COOLDOWN_MS = 1500;

export function PushControl({ runtime, disabled }: Props) {
  const [magnitude, setMagnitude] = useState(DEFAULT_N);
  const [cooling, setCooling] = useState(false);
  const timer = useRef<number | null>(null);

  const push = useCallback(
    (directionDeg: number) => {
      if (!runtime || cooling) return;
      if (!runtime.push({ directionDeg, magnitudeN: magnitude })) return;

      setCooling(true);
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCooling(false), COOLDOWN_MS);
    },
    [runtime, magnitude, cooling],
  );

  const blocked = disabled || !runtime || cooling;

  return (
    <div className="push">
      <div className="push__pad" data-cooling={cooling}>
        {DIRECTIONS.map(({ label, deg }) => (
          <button
            key={deg}
            type="button"
            className="push__direction"
            style={{ gridArea: areaFor(deg) }}
            onClick={() => push(deg)}
            disabled={blocked}
            aria-label={`Push ${nameFor(deg)}, ${magnitude} newtons`}
          >
            {label}
          </button>
        ))}
        <span className="push__label" style={{ gridArea: 'c' }}>
          Push
        </span>
      </div>
      <label className="push__force">
        <input
          type="range"
          min={MIN_N}
          max={MAX_N}
          step={25}
          value={magnitude}
          onChange={(event) => setMagnitude(Number(event.target.value))}
          aria-label="Push force in newtons"
        />
        <output>{magnitude} N</output>
      </label>
    </div>
  );
}

function areaFor(deg: number): string {
  if (deg === 0) return 'n';
  if (deg === 180) return 's';
  return deg === 90 ? 'w' : 'e';
}

function nameFor(deg: number): string {
  if (deg === 0) return 'forwards';
  if (deg === 180) return 'backwards';
  return deg === 90 ? 'left' : 'right';
}

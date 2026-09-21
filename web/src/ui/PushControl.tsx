import { useCallback, useEffect, useRef, useState } from 'react';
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

/** Arrow keys map to the same directions as the pad. */
const KEY_DIRECTIONS: Record<string, number> = {
  ArrowUp: 0,
  ArrowRight: -90,
  ArrowDown: 180,
  ArrowLeft: 90,
};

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

  // Arrow keys push, space resets. A demo somebody is going to poke at
  // should not require aiming at a 34-pixel button.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && /^(INPUT|SELECT|TEXTAREA)$/.test(target.tagName)) return;

      const direction = KEY_DIRECTIONS[event.key];
      if (direction === undefined) return;
      event.preventDefault();
      push(direction);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [push]);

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
      <label className="push__force" title="Arrow keys push in that direction">
        <input
          type="range"
          min={MIN_N}
          max={MAX_N}
          step={25}
          value={magnitude}
          onChange={(event) => setMagnitude(Number(event.target.value))}
          // Hand focus back once the value is settled, so the arrow keys go
          // back to pushing the robot rather than nudging this slider.
          onPointerUp={(event) => event.currentTarget.blur()}
          onKeyUp={(event) => {
            if (event.key === 'Enter') event.currentTarget.blur();
          }}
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

import { useEffect, useRef } from 'react';
import { LANDMARK, POSE_BONES, type Landmark } from '@marionette/retarget';
import type { PoseStream } from '../pose/poseStream.js';

interface Props {
  stream: PoseStream;
}

/**
 * The centerpiece surface.
 *
 * Phase 1 draws the tracked figure at full size against the stage floor; the
 * three.js robot renderer takes this surface over in phase 2. Keeping the
 * subject here from the start means the page has a real focal point and the
 * layout does not shift underneath the renderer when it lands.
 */
export function Stage({ stream }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    return stream.onFrame((frame) => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.round(canvas.clientWidth * dpr);
      const height = Math.round(canvas.clientHeight * dpr);
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      render(ctx, frame.landmarks, frame.aspect, frame.source === 'camera');
    });
  }, [stream]);

  return <canvas ref={canvasRef} className="stage__canvas" />;
}

const VISIBILITY_FLOOR = 0.4;

/** Horizon as a fraction of stage height; the figure stands on it. */
const HORIZON = 0.66;

function render(
  ctx: CanvasRenderingContext2D,
  landmarks: readonly Landmark[],
  sourceAspect: number,
  mirrored: boolean,
): void {
  const { width, height } = ctx.canvas;
  ctx.clearRect(0, 0, width, height);
  drawFloor(ctx, width, height);
  if (landmarks.length === 0) return;

  // Work in an isotropic space: landmark x is normalized against frame width
  // and y against frame height, so x has to be rescaled by the frame aspect
  // before anything measures a length or draws a limb.
  const visible = landmarks.filter((l) => l.visibility >= VISIBILITY_FLOOR);
  if (visible.length < 4) return;

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const l of visible) {
    const x = l.x * sourceAspect;
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, l.y);
    maxY = Math.max(maxY, l.y);
  }

  const figureHeight = Math.max(maxY - minY, 1e-3);
  const figureWidth = Math.max(maxX - minX, 1e-3);
  // Stand the figure on the horizon, using most of the space above it.
  const available = Math.min(height * (HORIZON - 0.06), (width * 0.8) / (figureWidth / figureHeight));
  const scale = available / figureHeight;

  const centerX = (minX + maxX) / 2;
  const groundY = height * HORIZON;

  const px = (l: Landmark) =>
    width / 2 + (mirrored ? -1 : 1) * (l.x * sourceAspect - centerX) * scale;
  const py = (l: Landmark) => groundY - (maxY - l.y) * scale;

  drawContactShadow(ctx, width / 2, groundY, figureWidth * scale);

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = Math.max(3, available / 42);
  ctx.strokeStyle = 'rgba(78, 168, 222, 0.92)';

  for (const [a, b] of POSE_BONES) {
    const from = landmarks[a];
    const to = landmarks[b];
    if (!from || !to) continue;
    if (Math.min(from.visibility, to.visibility) < VISIBILITY_FLOOR) continue;
    ctx.beginPath();
    ctx.moveTo(px(from), py(from));
    ctx.lineTo(px(to), py(to));
    ctx.stroke();
  }

  const head = landmarks[LANDMARK.nose];
  if (head && head.visibility >= VISIBILITY_FLOOR) {
    ctx.fillStyle = 'rgba(78, 168, 222, 0.92)';
    ctx.beginPath();
    ctx.arc(px(head), py(head), Math.max(5, available / 26), 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawContactShadow(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  figureWidth: number,
): void {
  const rx = Math.max(24, figureWidth * 0.55);
  const gradient = ctx.createRadialGradient(x, y, 0, x, y, rx);
  gradient.addColorStop(0, 'rgba(0, 0, 0, 0.35)');
  gradient.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(1, 0.18);
  ctx.translate(-x, -y);
  ctx.fillStyle = gradient;
  ctx.beginPath();
  ctx.arc(x, y, rx, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawFloor(ctx: CanvasRenderingContext2D, width: number, height: number): void {
  const horizon = height * HORIZON;
  ctx.save();
  ctx.strokeStyle = 'rgba(128, 138, 152, 0.16)';
  ctx.lineWidth = 1;

  // Ground lines receding towards the horizon, spaced by a perspective curve.
  for (let i = 1; i <= 14; i += 1) {
    const t = i / 14;
    const y = horizon + (height - horizon) * (t * t);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  const spacing = width / 16;
  for (let i = -10; i <= 10; i += 1) {
    ctx.beginPath();
    ctx.moveTo(width / 2 + i * spacing * 0.35, horizon);
    ctx.lineTo(width / 2 + i * spacing * 2.6, height);
    ctx.stroke();
  }
  ctx.restore();
}

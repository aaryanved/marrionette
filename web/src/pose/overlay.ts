import { POSE_BONES, type Landmark, type TrackingState } from '@marionette/retarget';

const STATE_COLOR: Record<TrackingState, string> = {
  tracking: '#4ea8de',
  degraded: '#e0a458',
  lost: '#8c93a0',
};

const VISIBILITY_FLOOR = 0.4;

export interface Letterbox {
  offsetX: number;
  offsetY: number;
  width: number;
  height: number;
}

/**
 * Fit a source frame of the given aspect ratio inside a canvas without
 * distorting it, centred, matching CSS `object-fit: contain`.
 */
export function fitLetterbox(
  canvasWidth: number,
  canvasHeight: number,
  sourceAspect: number,
): Letterbox {
  const canvasAspect = canvasWidth / canvasHeight;
  const width = canvasAspect > sourceAspect ? canvasHeight * sourceAspect : canvasWidth;
  const height = canvasAspect > sourceAspect ? canvasHeight : canvasWidth / sourceAspect;
  return {
    width,
    height,
    offsetX: (canvasWidth - width) / 2,
    offsetY: (canvasHeight - height) / 2,
  };
}

export interface OverlayOptions {
  state: TrackingState;
  /** Mirror horizontally so the preview reads like a mirror, as users expect. */
  mirrored: boolean;
  /** Width / height of the source frame the landmarks were normalized against. */
  sourceAspect: number;
}

/**
 * Draw the landmark skeleton over the preview.
 *
 * The source frame is letterboxed into the canvas so a 16:9 clip and a 4:3
 * camera both land with correct proportions. Bones are dimmed rather than
 * hidden when visibility drops, so partial occlusion reads as uncertainty
 * instead of the limb vanishing.
 */
export function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: readonly Landmark[],
  options: OverlayOptions,
): void {
  const { width, height } = ctx.canvas;
  ctx.clearRect(0, 0, width, height);
  if (landmarks.length === 0) return;

  const { offsetX, offsetY, width: fitWidth, height: fitHeight } = fitLetterbox(
    width,
    height,
    options.sourceAspect,
  );

  const color = STATE_COLOR[options.state];
  const px = (l: Landmark) => offsetX + (options.mirrored ? 1 - l.x : l.x) * fitWidth;
  const py = (l: Landmark) => offsetY + l.y * fitHeight;

  ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(1.5, width / 220);

  for (const [a, b] of POSE_BONES) {
    const from = landmarks[a];
    const to = landmarks[b];
    if (!from || !to) continue;
    const confidence = Math.min(from.visibility, to.visibility);
    if (confidence < VISIBILITY_FLOOR) continue;
    ctx.globalAlpha = 0.25 + 0.75 * confidence;
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(px(from), py(from));
    ctx.lineTo(px(to), py(to));
    ctx.stroke();
  }

  const radius = Math.max(1.5, width / 260);
  for (const landmark of landmarks) {
    if (landmark.visibility < VISIBILITY_FLOOR) continue;
    ctx.globalAlpha = 0.3 + 0.7 * landmark.visibility;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(px(landmark), py(landmark), radius, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.globalAlpha = 1;
}

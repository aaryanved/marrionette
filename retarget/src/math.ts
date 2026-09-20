/** Minimal 3D math. Everything here is plain arrays so it crosses a worker
 * boundary without ceremony and shows up readably in test failures. */

export type Vec3 = readonly [number, number, number];

export const ZERO: Vec3 = [0, 0, 0];

export function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function length(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function normalize(a: Vec3, fallback: Vec3 = [0, 0, -1]): Vec3 {
  const len = length(a);
  if (len < 1e-9) return fallback;
  return [a[0] / len, a[1] / len, a[2] / len];
}

export function lerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

export function midpoint(a: Vec3, b: Vec3): Vec3 {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
}

/** Wrap an angle into (-pi, pi]. */
export function wrapPi(angle: number): number {
  const wrapped = ((angle + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  return wrapped === -Math.PI ? Math.PI : wrapped;
}

/**
 * Shift an angle by whole turns to land inside [low, high] if any equivalent
 * angle does. Joints whose range spans more than a full turn — H1's shoulder
 * yaw covers 5.75 rad — have reachable angles outside (-pi, pi], so wrapping
 * to the principal branch alone would report them as out of range.
 *
 * If no equivalent lands inside the range, the closest one is returned so the
 * caller can measure how far out it is.
 */
export function wrapIntoRange(angle: number, low: number, high: number): number {
  let best = angle;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (let turns = -2; turns <= 2; turns += 1) {
    const candidate = angle + turns * 2 * Math.PI;
    const distance = Math.max(0, low - candidate) + Math.max(0, candidate - high);
    if (distance < bestDistance - 1e-12) {
      bestDistance = distance;
      best = candidate;
    }
  }
  return best;
}

export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

/** Rotate a vector about the X axis, right-handed. */
export function rotX(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c];
}

/** Rotate a vector about the Y axis, right-handed. */
export function rotY(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
}

/** Rotate a vector about the Z axis, right-handed. */
export function rotZ(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
}

/** Rotate `v` about an arbitrary unit `axis` by `angle` (Rodrigues). */
export function rotateAbout(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const k = cross(axis, v);
  const d = dot(axis, v) * (1 - c);
  return [v[0] * c + k[0] * s + axis[0] * d, v[1] * c + k[1] * s + axis[1] * d, v[2] * c + k[2] * s + axis[2] * d];
}

/** Unsigned angle between two vectors, numerically safe near 0 and pi. */
export function angleBetween(a: Vec3, b: Vec3): number {
  const na = normalize(a);
  const nb = normalize(b);
  return Math.atan2(length(cross(na, nb)), dot(na, nb));
}

/**
 * Angle from `a` to `b` measured about `axis`, signed by the right-hand rule.
 * Both vectors are projected onto the plane perpendicular to the axis first.
 */
export function signedAngleAbout(a: Vec3, b: Vec3, axis: Vec3): number {
  const n = normalize(axis);
  const ap = sub(a, scale(n, dot(a, n)));
  const bp = sub(b, scale(n, dot(b, n)));
  if (length(ap) < 1e-9 || length(bp) < 1e-9) return 0;
  return Math.atan2(dot(cross(ap, bp), n), dot(ap, bp));
}

/** Quaternion in MuJoCo's order: w, x, y, z. */
export type Quat = readonly [number, number, number, number];

export const IDENTITY_QUAT: Quat = [1, 0, 0, 0];

export function quatMultiply(a: Quat, b: Quat): Quat {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

/** Rotate a vector by a quaternion. */
export function quatRotate(q: Quat, v: Vec3): Vec3 {
  // t = 2 * (q_vec x v); v' = v + q_w * t + q_vec x t
  const tx = 2 * (q[2] * v[2] - q[3] * v[1]);
  const ty = 2 * (q[3] * v[0] - q[1] * v[2]);
  const tz = 2 * (q[1] * v[1] - q[2] * v[0]);
  return [
    v[0] + q[0] * tx + q[2] * tz - q[3] * ty,
    v[1] + q[0] * ty + q[3] * tx - q[1] * tz,
    v[2] + q[0] * tz + q[1] * ty - q[2] * tx,
  ];
}

/** Quaternion for a rotation of `angle` about a unit `axis`. */
export function quatFromAxisAngle(axis: Vec3, angle: number): Quat {
  const half = angle / 2;
  const s = Math.sin(half);
  return [Math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s];
}

/**
 * An orthonormal basis expressed as three column vectors. `toLocal` maps a
 * world vector into the basis; `toWorld` maps back.
 */
export interface Basis {
  x: Vec3;
  y: Vec3;
  z: Vec3;
}

export function toLocal(basis: Basis, v: Vec3): Vec3 {
  return [dot(v, basis.x), dot(v, basis.y), dot(v, basis.z)];
}

export function toWorld(basis: Basis, v: Vec3): Vec3 {
  return [
    basis.x[0] * v[0] + basis.y[0] * v[1] + basis.z[0] * v[2],
    basis.x[1] * v[0] + basis.y[1] * v[1] + basis.z[1] * v[2],
    basis.x[2] * v[0] + basis.y[2] * v[1] + basis.z[2] * v[2],
  ];
}

/**
 * Build a right-handed orthonormal basis from a primary direction and a hint
 * for the second axis. Used to turn noisy landmark geometry into a stable
 * body frame.
 */
export function orthonormalBasis(forward: Vec3, upHint: Vec3): Basis {
  const z = normalize(upHint, [0, 0, 1]);
  let x = sub(forward, scale(z, dot(forward, z)));
  if (length(x) < 1e-6) {
    // Forward is parallel to up; pick any perpendicular direction.
    x = Math.abs(z[0]) < 0.9 ? cross(z, [1, 0, 0]) : cross(z, [0, 1, 0]);
  }
  x = normalize(x, [1, 0, 0]);
  const y = cross(z, x);
  return { x, y, z };
}

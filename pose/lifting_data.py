"""Turn 3D mocap poses into (2D, 3D) training pairs.

There are no paired images here and none are needed: the 2D half of each pair
is produced by projecting a 3D pose through a randomized virtual camera. That
is what makes a registration-free dataset like CMU usable for lifting — the
camera is the augmentation, so one stored set of 3D poses supports unlimited
viewpoints.

Conventions
-----------
World (CMU): y up, metres.
Camera: x right, y down, z away from the camera. This is the same convention
MediaPipe uses for its world landmarks, so the model's output drops straight
into the retargeting engine without another axis swap.
2D input: projected pixels, re-centred on the hip midpoint and divided by the
projected torso length. That removes image scale, image position and the
person's size in pixels, which are exactly the things the model must not
depend on.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from pose.joints import JOINT_NAMES, LEFT_HIP, LEFT_SHOULDER, NUM_JOINTS, RIGHT_HIP, RIGHT_SHOULDER

WORLD_UP = np.array([0.0, 1.0, 0.0])

# Left/right mirror permutation, for flip augmentation.
def _mirror_indices() -> np.ndarray:
    index = {name: i for i, name in enumerate(JOINT_NAMES)}
    order = []
    for name in JOINT_NAMES:
        if name.startswith("left"):
            order.append(index["right" + name[4:]])
        elif name.startswith("right"):
            order.append(index["left" + name[5:]])
        else:
            order.append(index[name])
    return np.array(order)


MIRROR = _mirror_indices()


@dataclasses.dataclass
class CameraRanges:
    """Sampling ranges for the virtual camera."""

    azimuth: tuple[float, float] = (0.0, 2.0 * np.pi)
    # Cameras in the wild sit near eye height and look slightly down.
    elevation_deg: tuple[float, float] = (-10.0, 30.0)
    roll_deg: tuple[float, float] = (-8.0, 8.0)
    distance_m: tuple[float, float] = (1.8, 4.5)
    focal_px: tuple[float, float] = (600.0, 1400.0)
    # Where the camera aims, relative to the hips, in metres.
    target_jitter_m: float = 0.25


def sample_cameras(count: int, rng: np.random.Generator, ranges: CameraRanges):
    azimuth = rng.uniform(*ranges.azimuth, size=count)
    elevation = np.deg2rad(rng.uniform(*ranges.elevation_deg, size=count))
    roll = np.deg2rad(rng.uniform(*ranges.roll_deg, size=count))
    distance = rng.uniform(*ranges.distance_m, size=count)
    focal = rng.uniform(*ranges.focal_px, size=count)
    target = rng.normal(0.0, ranges.target_jitter_m, size=(count, 3))
    # Keep the aim point near hip height rather than wandering vertically.
    target[:, 1] *= 0.5
    return azimuth, elevation, roll, distance, focal, target


def camera_basis(
    azimuth: np.ndarray, elevation: np.ndarray, roll: np.ndarray, distance: np.ndarray,
    target: np.ndarray,
):
    """Rotation matrices (world to camera) and camera positions."""
    offset = np.stack(
        [
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
            np.cos(elevation) * np.cos(azimuth),
        ],
        axis=-1,
    )
    position = target + offset * distance[:, None]

    forward = target - position
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)

    right = np.cross(forward, WORLD_UP)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    down = np.cross(forward, right)

    # Roll the camera about its own optical axis.
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    rolled_right = right * c + down * s
    rolled_down = -right * s + down * c

    rotation = np.stack([rolled_right, rolled_down, forward], axis=1)
    return rotation, position


def project(
    poses: np.ndarray,
    rng: np.random.Generator,
    ranges: CameraRanges = CameraRanges(),
    noise_px: float = 0.0,
    flip_probability: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project root-relative 3D poses through random cameras.

    Args:
        poses: (N, J, 3) root-relative world poses, metres, y up.
        noise_px: standard deviation of pixel noise added to the 2D input,
            standing in for the jitter a real landmark detector produces.

    Returns:
        (N, J*2) normalized 2D inputs and (N, J*3) camera-frame 3D targets.
    """
    count = len(poses)
    azimuth, elevation, roll, distance, focal, target = sample_cameras(count, rng, ranges)
    rotation, position = camera_basis(azimuth, elevation, roll, distance, target)

    if flip_probability > 0:
        flip = rng.random(count) < flip_probability
        if flip.any():
            poses = poses.copy()
            mirrored = poses[flip][:, MIRROR, :]
            mirrored[..., 0] *= -1
            poses[flip] = mirrored

    # Camera-frame positions. The 3D target keeps the rotation but not the
    # translation: the model predicts a pose, not a distance.
    oriented = np.einsum("nij,nkj->nki", rotation, poses)
    camera_points = oriented + np.einsum("nij,nj->ni", rotation, -position)[:, None, :]

    depth = np.clip(camera_points[..., 2], 0.3, None)
    pixels = camera_points[..., :2] / depth[..., None] * focal[:, None, None]

    if noise_px > 0:
        pixels = pixels + rng.normal(0.0, noise_px, size=pixels.shape)

    return normalize_2d(pixels).reshape(count, -1).astype(np.float32), oriented.reshape(
        count, -1
    ).astype(np.float32)


def normalize_2d(pixels: np.ndarray) -> np.ndarray:
    """Centre on the hips and scale by the projected torso length.

    Any consistent, observable scale would do; the torso is the most stable
    one a pose detector gives, since it is rarely fully occluded and does not
    change length the way a limb's projection does.
    """
    hip = (pixels[..., LEFT_HIP, :] + pixels[..., RIGHT_HIP, :]) / 2
    shoulder = (pixels[..., LEFT_SHOULDER, :] + pixels[..., RIGHT_SHOULDER, :]) / 2
    scale = np.linalg.norm(shoulder - hip, axis=-1)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return (pixels - hip[..., None, :]) / scale[..., None, None]


def mpjpe_mm(predicted: np.ndarray, target: np.ndarray) -> float:
    """Mean per-joint position error in millimetres."""
    a = predicted.reshape(-1, NUM_JOINTS, 3)
    b = target.reshape(-1, NUM_JOINTS, 3)
    return float(np.linalg.norm(a - b, axis=-1).mean() * 1000.0)

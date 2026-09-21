"""An analytic balance controller, used to warm-start the policy.

PPO can learn to balance H1 from scratch, but it spends a very long time
discovering that the answer is a high-gain map from centre-of-mass error to
ankle and hip correction — and until it finds that, every episode ends in
under two seconds and there is little signal to learn from.

This is that map, written down. It is a textbook ankle-and-hip strategy:
push the centre of pressure towards where the centre of mass is going. It
holds the robot up indefinitely with no disturbances and handles small ones,
and it is hopeless at the large pushes the demo is about — which is exactly
the gap the learned policy is there to close.

The expert is not shipped. It exists to give behaviour cloning something to
imitate, so PPO starts from a policy that can stand rather than one that
cannot.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class ExpertGains:
    """Tuned by sweep against the shipped model; see PROGRESS.md."""

    ankle_position: float = 25.0
    ankle_velocity: float = 5.0
    hip_roll_position: float = 25.0
    hip_roll_velocity: float = 5.0


class BalanceExpert:
    """Produces a normalized residual action, like the policy it teaches."""

    def __init__(self, env, gains: ExpertGains | None = None):
        self.gains = gains or ExpertGains()
        names = env.joint_names
        self.ankles = [names.index("left_ankle"), names.index("right_ankle")]
        self.hip_rolls = [names.index("left_hip_roll"), names.index("right_hip_roll")]
        self.residual_scale = env.residual_scale

    def act(self, env) -> np.ndarray:
        """Correction in normalized action units, in [-1, 1]."""
        offset = env._support_offset()
        velocity = env._com_velocity()

        action = np.zeros(len(self.residual_scale))
        sagittal = self.gains.ankle_position * offset[0] + self.gains.ankle_velocity * velocity[0]
        lateral = (
            self.gains.hip_roll_position * offset[1]
            + self.gains.hip_roll_velocity * velocity[1]
        )

        for index in self.ankles:
            action[index] = sagittal / self.residual_scale[index]
        for index in self.hip_rolls:
            action[index] = lateral / self.residual_scale[index]

        return np.clip(action, -1.0, 1.0)

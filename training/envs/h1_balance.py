"""Balance and recovery environment for the H1 residual policy.

The controller the browser runs is PD tracking with a contact-aware
feed-forward term. It follows a reference beautifully and cannot balance: a
neutral H1 stance leaves the centre of mass about 12 mm inside the support
polygon, and holding joint angles does nothing to keep it there.

This environment trains the piece that fixes that. The policy does not
replace the controller — it outputs a residual on the reference the
controller is already tracking, so with a zero action the robot behaves
exactly as it does today. That keeps the learned part small, keeps the
untrained behaviour predictable, and means a policy failure degrades to the
baseline rather than to noise.

Everything the browser does is mirrored here: the same model binary, the
same PD gains from `control/gains.json`, the same feed-forward term, and
references produced by the same retargeting engine.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import mujoco
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
MODEL_PATH = REPO / "web" / "public" / "physics" / "h1.mjb"
GAINS_PATH = REPO / "control" / "gains.json"
JOINT_MAP_PATH = REPO / "retarget" / "src" / "generated" / "h1.json"

# The policy runs at 50 Hz and physics at 500 Hz, so ten solver steps per
# decision. Matching the browser's control cadence matters: a policy trained
# at a different rate is a policy trained on different dynamics.
PHYSICS_STEPS_PER_ACTION = 10

# Low-pass coefficient for the constraint feed-forward term, per physics
# step. Mirrors DEFAULT_PD_OPTIONS.constraintSmoothing in control/src/pd.ts.
CONSTRAINT_SMOOTHING = 0.02

# Classical balance, mirroring control/src/balance.ts. The policy is a
# residual on top of this, not a replacement for it: a baseline that can
# already stand is what makes "residual" mean anything.
BALANCE_ANKLE_POSITION = 25.0
BALANCE_ANKLE_VELOCITY = 5.0
BALANCE_HIP_ROLL_POSITION = 25.0
BALANCE_HIP_ROLL_VELOCITY = 5.0
BALANCE_LIMIT = 0.5

# The support rig, mirroring control/src/supportRig.ts.
RIG_UPRIGHT_STIFFNESS = 200.0
RIG_UPRIGHT_DAMPING = 20.0
RIG_UPRIGHT_LIMIT = 150.0
RIG_CATCH_STIFFNESS = 800.0
RIG_CATCH_DAMPING = 80.0
RIG_CATCH_LIMIT_BW = 0.25
RIG_DEADBAND = 0.08

PELVIS_BODY = "pelvis"
FOOT_SITES = ("left_foot", "right_foot")
TORSO_BODY = "torso_link"

# Joints whose tracking the reward cares about most. The legs are the
# policy's to use for balance; the upper body is what a person watching the
# demo is actually looking at.
UPPER_BODY_PREFIXES = ("torso", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow")

# The reference the legs track: a fixed, slightly-flexed stance rather than
# the person's own leg motion.
#
# This is a product decision as much as a control one. A webcam sees someone
# standing in a room; their legs shift weight and take small steps that a
# robot with its feet planted cannot reproduce, and replaying those joint
# angles walks the centre of mass straight out of the support polygon. An
# analytic balance controller that holds the robot up indefinitely against a
# neutral reference falls in two seconds against a retargeted one.
#
# So the arms follow the person and the legs balance. See
# docs/decisions/0012-legs-balance-arms-follow.md.
NEUTRAL_LEG_POSE = {
    "hip_yaw": 0.0,
    "hip_roll": 0.0,
    "hip_pitch": 0.0,
    "knee": 0.1,
    "ankle": -0.1,
}


@dataclasses.dataclass
class DomainRandomization:
    """Ranges resampled at every reset.

    A policy trained on one exact robot learns that robot's quirks. These
    ranges are wide enough to stop that without being so wide that the task
    becomes unlearnable.
    """

    mass_scale: tuple[float, float] = (0.85, 1.15)
    friction_scale: tuple[float, float] = (0.7, 1.4)
    actuator_scale: tuple[float, float] = (0.8, 1.2)
    # Initial joint and velocity jitter, so the policy never sees the same
    # start twice.
    joint_noise_rad: float = 0.03
    velocity_noise: float = 0.05


@dataclasses.dataclass
class PushSchedule:
    """Procedurally generated disturbances.

    Magnitudes are in newtons applied to the torso for `duration_s`. The
    upper end is deliberately past what the policy can survive: a recovery
    rate that is 100% everywhere is a rate measured over too narrow a range
    to mean anything.
    """

    enabled: bool = True
    # Training stays inside what a 51 kg robot can plausibly survive. The
    # evaluation sweep goes to 500 N precisely because that is past the
    # point of recovery: a success rate that is 100% everywhere has been
    # measured over too narrow a range to mean anything.
    magnitude_n: tuple[float, float] = (0.0, 260.0)
    duration_s: float = 0.15
    # Expected pushes per second of episode.
    rate_hz: float = 0.3


@dataclasses.dataclass
class EnvConfig:
    episode_seconds: float = 20.0
    # How far the policy may move each joint away from the reference, in
    # radians.
    #
    # These are small on purpose. The classical balance term already holds
    # the robot up, so the residual's job is fine correction, not gross
    # motion: give it 0.8 rad of leg authority and its exploration noise
    # alone is enough to walk a marginally-stable system off its feet, which
    # is exactly what the first runs did. Authority is still not uniform —
    # the legs balance, the arms are what a viewer is watching.
    residual_scale_legs: float = 0.25
    residual_scale_waist: float = 0.12
    residual_scale_arms: float = 0.08
    # Replace the reference's leg angles with NEUTRAL_LEG_POSE.
    neutral_legs: bool = True
    # Run the support rig. Off is the unassisted-balance ablation.
    support_rig: bool = True
    randomization: DomainRandomization = dataclasses.field(default_factory=DomainRandomization)
    pushes: PushSchedule = dataclasses.field(default_factory=PushSchedule)
    # Reward weights.
    w_track_upper: float = 0.8
    w_track_lower: float = 0.1
    w_upright: float = 0.8
    w_com: float = 0.8
    w_survive: float = 1.0
    # Large enough to matter. The residual is a correction, not a style: a
    # policy left free to make big ones wanders into them, and the first
    # runs grew their mean squared action from 0.007 to 0.37 while getting
    # steadily worse at staying upright.
    w_action: float = 0.5
    # What the policy is actually for, now that a classical controller holds
    # the robot up: needing less help. Rewarding survival alone asks it to
    # improve on something the baseline already does, which leaves it
    # nothing to optimise but noise.
    w_assist: float = 1.2
    w_torque: float = 0.002
    # Termination.
    min_pelvis_height: float = 0.5
    min_upright: float = 0.3


class ReferenceLibrary:
    """Retargeted reference motions, kept as whole clips."""

    def __init__(self, directory: pathlib.Path, stem: str = "angles"):
        manifest = json.loads((directory / f"{stem}.json").read_text())
        blob = np.fromfile(directory / manifest["blob"], dtype=np.float32)
        self.joint_names: list[str] = manifest["jointNames"]
        self.fps: int = manifest["fps"]
        self.angles = blob.reshape(-1, len(self.joint_names))
        self.clips = [(c["start"], c["end"]) for c in manifest["clips"]]

    def sample_with_offset(
        self, rng: np.random.Generator, frames: int
    ) -> tuple[np.ndarray, int | None]:
        """Like `sample`, but also reports where in the library it came from.

        The benchmarks need this to line a window up with the per-frame
        end-effector targets the retargeter exported alongside the angles.
        """
        long_enough = [c for c in self.clips if c[1] - c[0] >= frames]
        if long_enough:
            start, end = long_enough[int(rng.integers(len(long_enough)))]
            offset = int(rng.integers(start, end - frames + 1))
            return self.angles[offset : offset + frames], offset

        start, end = max(self.clips, key=lambda c: c[1] - c[0])
        window = self.angles[start:end]
        pad = np.repeat(window[-1:], max(0, frames - len(window)), axis=0)
        return np.concatenate([window, pad], axis=0)[:frames], None

    def sample(self, rng: np.random.Generator, frames: int) -> np.ndarray:
        """A window of `frames` reference poses from a random clip.

        Windows never straddle a clip boundary: the motion either side of a
        cut is unrelated, and a reference that teleports is a reference the
        robot cannot track.
        """
        long_enough = [c for c in self.clips if c[1] - c[0] >= frames]
        if long_enough:
            start, end = long_enough[int(rng.integers(len(long_enough)))]
            offset = int(rng.integers(start, end - frames + 1))
            return self.angles[offset : offset + frames]

        # No clip is long enough for an episode: take the longest and hold
        # its final pose for the remainder.
        start, end = max(self.clips, key=lambda c: c[1] - c[0])
        window = self.angles[start:end]
        pad = np.repeat(window[-1:], max(0, frames - len(window)), axis=0)
        return np.concatenate([window, pad], axis=0)[:frames]


class H1BalanceEnv:
    def __init__(
        self,
        reference: ReferenceLibrary,
        config: EnvConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.config = config or EnvConfig()
        self.reference = reference
        self.rng = np.random.default_rng(seed)

        self.model = mujoco.MjModel.from_binary_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)

        joint_map = json.loads(JOINT_MAP_PATH.read_text())
        self.joint_names = [j["name"] for j in joint_map["joints"]]
        if self.joint_names != reference.joint_names:
            raise ValueError("reference joint order does not match the robot")

        self.qpos_adr = np.array([j["qposAdr"] for j in joint_map["joints"]])
        self.dof_adr = np.array([j["dofAdr"] for j in joint_map["joints"]])
        self.joint_range = np.array([j["range"] for j in joint_map["joints"]])
        self.torque_limit = np.array([j["torqueLimit"] for j in joint_map["joints"]])

        gains = json.loads(GAINS_PATH.read_text())["joints"]
        self.kp = np.array([gains[name]["kp"] for name in self.joint_names])
        self.kd = np.array([gains[name]["kd"] for name in self.joint_names])

        self.upper_body = np.array(
            [name.startswith(UPPER_BODY_PREFIXES) for name in self.joint_names]
        )

        self.neutral_reference = np.zeros(len(self.joint_names))
        self.leg_joints = np.zeros(len(self.joint_names), dtype=bool)
        for i, name in enumerate(self.joint_names):
            for suffix, value in NEUTRAL_LEG_POSE.items():
                if name.endswith(suffix):
                    self.neutral_reference[i] = value
                    self.leg_joints[i] = True
                    break

        config = self.config
        self.residual_scale = np.array(
            [
                config.residual_scale_waist
                if name == "torso"
                else config.residual_scale_arms
                if name.startswith(UPPER_BODY_PREFIXES)
                else config.residual_scale_legs
                for name in self.joint_names
            ]
        )

        self.ankle_indices = [i for i, n in enumerate(self.joint_names) if n.endswith("ankle")]
        self.hip_roll_indices = [
            i for i, n in enumerate(self.joint_names) if n.endswith("hip_roll")
        ]

        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY)
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, TORSO_BODY)
        self.foot_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name) for name in FOOT_SITES
        ]

        self.base_body_mass = self.model.body_mass.copy()
        self.base_geom_friction = self.model.geom_friction.copy()

        self.action_size = len(self.joint_names)
        self.steps_per_episode = int(self.config.episode_seconds * self.reference.fps)
        self.control_decimation = max(
            1, int(round(self.reference.fps / (1 / (self.model.opt.timestep * PHYSICS_STEPS_PER_ACTION))))
        )

        self._window = np.zeros((self.steps_per_episode + 2, self.action_size))
        self._previous_action = np.zeros(self.action_size)
        self._step = 0
        self._actuator_scale = 1.0
        self._push_force = np.zeros(3)
        self._smoothed_constraint = np.zeros(self.action_size)
        self._previous_com = np.zeros(3)
        self._balance_com = np.zeros(3)
        self._assist_force = 0.0
        self._assist_torque = 0.0
        self._window_offset: int | None = None
        self._push_steps_left = 0
        self._pending_push: float | None = None

        self.observation_size = len(self._observe())

    # ------------------------------------------------------------------ #

    def reset(self, push_magnitude: float | None = None, push_angle: float | None = None):
        """Start a new episode.

        `push_magnitude` and `push_angle` force a specific disturbance, which
        is how the evaluation sweep asks for one push of a known size rather
        than the random schedule used in training.
        """
        cfg = self.config
        rng = self.rng

        mass_scale = rng.uniform(*cfg.randomization.mass_scale)
        friction_scale = rng.uniform(*cfg.randomization.friction_scale)
        self._actuator_scale = rng.uniform(*cfg.randomization.actuator_scale)

        self.model.body_mass[:] = self.base_body_mass * mass_scale
        self.model.geom_friction[:] = self.base_geom_friction * friction_scale

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        self._window[:] = 0
        window, self._window_offset = self.reference.sample_with_offset(
            rng, self.steps_per_episode + 2
        )
        window = window.copy()
        if cfg.neutral_legs:
            window[:, self.leg_joints] = self.neutral_reference[self.leg_joints]
        self._window[:] = window

        # Start standing in the first reference pose rather than the model's
        # keyframe, so the episode does not begin with a transient the policy
        # has to absorb before it can do anything useful.
        self.data.qpos[self.qpos_adr] = np.clip(
            window[0] + rng.normal(0, cfg.randomization.joint_noise_rad, self.action_size),
            self.joint_range[:, 0],
            self.joint_range[:, 1],
        )
        self.data.qvel[:] = rng.normal(0, cfg.randomization.velocity_noise, self.model.nv)
        self.data.qvel[:6] *= 0.5
        mujoco.mj_forward(self.model, self.data)
        self._settle_on_ground()
        self._previous_com[:] = self.data.subtree_com[0]
        self._balance_com = self.data.subtree_com[0].copy()

        self._previous_action[:] = 0
        self._smoothed_constraint[:] = 0
        self._step = 0
        self._push_steps_left = 0
        self._push_force[:] = 0
        self._pending_push = None

        if push_magnitude is not None:
            angle = push_angle if push_angle is not None else float(rng.uniform(0, 2 * np.pi))
            self._pending_push = (push_magnitude, angle)

        return self._observe()

    def _settle_on_ground(self) -> None:
        """Drop the root so the lowest foot site rests on the floor."""
        lowest = min(self.data.site_xpos[i][2] for i in self.foot_site_ids)
        self.data.qpos[2] -= lowest - 0.02
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ #

    def step(self, action: np.ndarray):
        cfg = self.config
        action = np.clip(action, -1.0, 1.0)
        reference = self._window[self._step]
        target = np.clip(
            reference + action * self.residual_scale,
            self.joint_range[:, 0],
            self.joint_range[:, 1],
        )

        self._maybe_schedule_push()

        torque_sum = 0.0
        for _ in range(PHYSICS_STEPS_PER_ACTION):
            # Classical balance is recomputed every physics step, exactly as
            # the browser does it. At the policy's 50 Hz the same gains are
            # unstable.
            stepped = self._with_balance(target)
            torque = self._pd_torque(stepped)
            self.data.ctrl[:] = torque
            self.data.xfrc_applied[:] = 0
            self._apply_support()
            self._apply_push()
            mujoco.mj_step(self.model, self.data)
            torque_sum += float(np.mean(np.square(torque / self.torque_limit)))

        self._step += 1
        observation = self._observe()
        self._previous_com[:] = self.data.subtree_com[0]
        reward, terms = self._reward(reference, action, torque_sum / PHYSICS_STEPS_PER_ACTION)

        fell = self._fell()
        done = fell or self._step >= self.steps_per_episode
        self._previous_action[:] = action

        info = {"fell": fell, **terms}
        return observation, reward, done, info

    def _with_balance(self, target: np.ndarray) -> np.ndarray:
        """Add the classical centre-of-mass correction to a joint target."""
        offset = self._support_offset_world()
        velocity = self._com_velocity_world()

        sagittal = float(
            np.clip(
                BALANCE_ANKLE_POSITION * offset[0] + BALANCE_ANKLE_VELOCITY * velocity[0],
                -BALANCE_LIMIT,
                BALANCE_LIMIT,
            )
        )
        lateral = float(
            np.clip(
                BALANCE_HIP_ROLL_POSITION * offset[1]
                + BALANCE_HIP_ROLL_VELOCITY * velocity[1],
                -BALANCE_LIMIT,
                BALANCE_LIMIT,
            )
        )

        out = target.copy()
        out[self.ankle_indices] += sagittal
        out[self.hip_roll_indices] += lateral
        return np.clip(out, self.joint_range[:, 0], self.joint_range[:, 1])

    def _support_offset_world(self) -> np.ndarray:
        feet = np.mean([self.data.site_xpos[i] for i in self.foot_site_ids], axis=0)
        return (self.data.subtree_com[0] - feet)[:2]

    def _com_velocity_world(self) -> np.ndarray:
        return ((self.data.subtree_com[0] - self._balance_com) / self.model.opt.timestep)[:2]

    def _apply_support(self) -> None:
        """The support rig: holds the pelvis upright, catches large excursions.

        Mirrors control/src/supportRig.ts. H1 cannot stay upright with its
        feet planted while its arms follow a person, so it is on a rig and
        the page says so.
        """
        if not self.config.support_rig:
            self._balance_com = self.data.subtree_com[0].copy()
            return

        rotation = self.data.xmat[self.pelvis_id].reshape(3, 3)
        up = rotation @ np.array([0.0, 0.0, 1.0])
        torque = RIG_UPRIGHT_STIFFNESS * np.cross(up, np.array([0.0, 0.0, 1.0]))
        torque -= RIG_UPRIGHT_DAMPING * self.data.qvel[3:6]
        torque[2] = 0.0
        magnitude = float(np.linalg.norm(torque))
        if magnitude > RIG_UPRIGHT_LIMIT:
            torque *= RIG_UPRIGHT_LIMIT / magnitude

        offset = self._support_offset_world()
        velocity = self._com_velocity_world()
        self._balance_com = self.data.subtree_com[0].copy()

        self._assist_torque = float(np.linalg.norm(torque))

        force = np.zeros(3)
        excursion = float(np.linalg.norm(offset))
        if excursion > RIG_DEADBAND:
            unit = offset / excursion
            force[:2] = -(
                RIG_CATCH_STIFFNESS * (excursion - RIG_DEADBAND) * unit
                + RIG_CATCH_DAMPING * velocity
            )
            limit = RIG_CATCH_LIMIT_BW * float(self.model.body_mass.sum()) * 9.81
            magnitude = float(np.linalg.norm(force[:2]))
            if magnitude > limit:
                force[:2] *= limit / magnitude

        self._assist_force = float(np.linalg.norm(force[:2]))
        self.data.xfrc_applied[self.pelvis_id, :3] += force
        self.data.xfrc_applied[self.pelvis_id, 3:6] += torque

    def _pd_torque(self, target: np.ndarray) -> np.ndarray:
        """Exactly the law in control/src/pd.ts, including the filter.

        The constraint term is low-passed because it is a result of the
        torques, not an input to them: fed straight back it closes an
        undamped loop and the robot bounces itself off the floor.
        """
        position = self.data.qpos[self.qpos_adr]
        velocity = self.data.qvel[self.dof_adr]
        self._smoothed_constraint += CONSTRAINT_SMOOTHING * (
            self.data.qfrc_constraint[self.dof_adr] - self._smoothed_constraint
        )
        feedforward = self.data.qfrc_bias[self.dof_adr] - self._smoothed_constraint
        torque = (
            self.kp * self._actuator_scale * (target - position)
            - self.kd * self._actuator_scale * velocity
            + feedforward
        )
        return np.clip(torque, -self.torque_limit, self.torque_limit)

    # ------------------------------------------------------------------ #

    def _maybe_schedule_push(self) -> None:
        cfg = self.config.pushes
        if self._pending_push is not None:
            # A scripted push lands a second in, once the robot has settled.
            if self._step == int(self.reference.fps):
                magnitude, angle = self._pending_push
                self._start_push(magnitude, angle)
                self._pending_push = None
            return

        if not cfg.enabled or self._push_steps_left > 0:
            return
        if self.rng.random() < cfg.rate_hz / self.reference.fps:
            self._start_push(
                float(self.rng.uniform(*cfg.magnitude_n)),
                float(self.rng.uniform(0, 2 * np.pi)),
            )

    def _start_push(self, magnitude: float, angle: float) -> None:
        self._push_force[:] = [magnitude * np.cos(angle), magnitude * np.sin(angle), 0.0]
        self._push_steps_left = int(self.config.pushes.duration_s / self.model.opt.timestep)

    def _apply_push(self) -> None:
        if self._push_steps_left > 0:
            self.data.xfrc_applied[self.torso_id, :3] += self._push_force
            self._push_steps_left -= 1

    # ------------------------------------------------------------------ #

    def _projected_gravity(self) -> np.ndarray:
        rotation = self.data.xmat[self.pelvis_id].reshape(3, 3)
        return rotation.T @ np.array([0.0, 0.0, -1.0])

    def _support_offset(self) -> np.ndarray:
        """Centre of mass minus the midpoint of the feet, in the base frame."""
        feet = np.mean([self.data.site_xpos[i] for i in self.foot_site_ids], axis=0)
        com = self.data.subtree_com[0]
        rotation = self.data.xmat[self.pelvis_id].reshape(3, 3)
        return (rotation.T @ (com - feet))[:2]

    def _com_velocity(self) -> np.ndarray:
        """Horizontal centre-of-mass velocity in the base frame.

        Where the centre of mass is going matters more than where it is: an
        inverted pendulum with a 0.31 s time constant is already lost by the
        time position alone says so.
        """
        rotation = self.data.xmat[self.pelvis_id].reshape(3, 3)
        velocity = (self.data.subtree_com[0] - self._previous_com) / (
            self.model.opt.timestep * PHYSICS_STEPS_PER_ACTION
        )
        return (rotation.T @ velocity)[:2]

    def _foot_contacts(self) -> np.ndarray:
        heights = np.array([self.data.site_xpos[i][2] for i in self.foot_site_ids])
        return (heights < 0.06).astype(np.float64)

    def _observe(self) -> np.ndarray:
        step = min(self._step, len(self._window) - 2)
        reference = self._window[step]
        next_reference = self._window[step + 1]
        return np.concatenate(
            [
                self._projected_gravity(),
                self.data.qvel[3:6],
                self.data.qvel[0:3],
                self.data.qpos[self.qpos_adr],
                self.data.qvel[self.dof_adr] * 0.1,
                reference,
                (next_reference - reference) * self.reference.fps * 0.1,
                self._support_offset(),
                self._com_velocity(),
                self._foot_contacts(),
                self._previous_action,
            ]
        )

    # ------------------------------------------------------------------ #

    def _fell(self) -> bool:
        height = self.data.xpos[self.pelvis_id][2]
        upright = -self._projected_gravity()[2]
        return bool(height < self.config.min_pelvis_height or upright < self.config.min_upright)

    def _reward(self, reference: np.ndarray, action: np.ndarray, torque_cost: float):
        cfg = self.config
        error = self.data.qpos[self.qpos_adr] - reference

        upper = float(np.mean(np.square(error[self.upper_body])))
        # For the legs this is a mild pull back towards the neutral stance,
        # not an instruction to copy the person: the policy needs room to use
        # them for balance.
        lower = float(np.mean(np.square(error[~self.upper_body])))
        track_upper = np.exp(-12.0 * upper)
        track_lower = np.exp(-4.0 * lower)

        upright = float(np.clip(-self._projected_gravity()[2], 0.0, 1.0))

        # Distance from the centre of mass to the middle of the feet, in the
        # horizontal plane. H1's support polygon is roughly 0.18 m long and
        # 0.25 m wide, so 0.08 m is a meaningful scale for "drifting".
        offset = float(np.linalg.norm(self._support_offset()))
        com_margin = np.exp(-(offset / 0.08) ** 2)

        residual = float(np.mean(np.square(action)))

        # How hard the rig is working, normalised by its own caps. Zero when
        # the robot is coping on its own, one when the rig is saturated.
        assist = min(
            1.0,
            self._assist_force / (RIG_CATCH_LIMIT_BW * float(self.model.body_mass.sum()) * 9.81)
            + self._assist_torque / RIG_UPRIGHT_LIMIT,
        )

        reward = (
            cfg.w_track_upper * track_upper
            + cfg.w_track_lower * track_lower
            + cfg.w_upright * upright
            + cfg.w_com * com_margin
            + cfg.w_survive
            - cfg.w_action * residual
            - cfg.w_torque * torque_cost
            - cfg.w_assist * assist
        )

        return float(reward), {
            "track_upper": float(track_upper),
            "track_lower": float(track_lower),
            "upright": upright,
            "com_margin": float(com_margin),
            "com_offset": offset,
            "residual": residual,
            "assist": assist,
        }

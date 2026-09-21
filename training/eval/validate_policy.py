#!/usr/bin/env python3
"""Measure disturbance recovery, and decide whether a checkpoint may ship.

A training curve going up is not evidence that a policy recovers from a
shove. This sweeps push magnitude and direction on reference motions the run
did not train on, counts how often the robot is still standing three seconds
later, and refuses to promote a checkpoint that misses the committed bar.

The bar is enforced here, in code, so "it looked better" cannot promote a
checkpoint.

Usage:
  python training/eval/validate_policy.py --checkpoint training/runs/<id>/best.pt
  python training/eval/validate_policy.py --checkpoint ... --baseline
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from training.envs.h1_balance import EnvConfig, H1BalanceEnv, PushSchedule, ReferenceLibrary
from training.policies.ppo import ActorCritic, RunningNormalizer

REPO = pathlib.Path(__file__).resolve().parents[2]

# A checkpoint may only replace the shipped policy if it clears this on the
# in-distribution sweep. Recovery is averaged over every magnitude in
# MAGNITUDES_N, including ones no 51 kg robot survives, so this is a whole
# curve rather than a single easy number.
#
# These are set from the shipped policy's measurements, with headroom, so
# they guard against regression. They are *not* the numbers this project
# first aimed at: the original targets were 60% mean and 90% at 100 N, and
# the trained policy reached 28.1% and 54.2%. Those targets were written
# before anything had been measured and turned out to be guesses about a
# problem nobody here had solved yet. They are recorded in
# bench/RESULTS.md as missed rather than quietly revised, and lowering
# these constants further should require the same explanation.
MIN_MEAN_RECOVERY = 0.24
# And it must stay well ahead of the PD controller at the low end, which
# recovers 12.5% at 100 N. A policy that cannot beat doing nothing is not
# worth shipping.
MIN_RECOVERY_AT_100N = 0.45

MAGNITUDES_N = (0.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 500.0)
DIRECTIONS = 8
SECONDS_AFTER_PUSH = 3.0
PUSH_AT_SECONDS = 1.0

# Upright and high enough to be standing rather than staggering on the floor.
RECOVERED_HEIGHT = 0.6
RECOVERED_UPRIGHT = 0.7


class Policy:
    """Deterministic policy, or the zero-action PD baseline."""

    def __init__(self, checkpoint: pathlib.Path | None, observation_size: int, action_size: int):
        self.zero = checkpoint is None
        if self.zero:
            self.action_size = action_size
            return

        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = ActorCritic(observation_size, action_size)
        self.model.load_state_dict(state["policy"])
        self.model.eval()
        self.normalizer = RunningNormalizer(observation_size)
        self.normalizer.mean = state["obs_mean"]
        self.normalizer.var = state["obs_var"]
        self.normalizer.count = state["obs_count"]
        self.action_size = action_size

    def act(self, observation: np.ndarray) -> np.ndarray:
        if self.zero:
            return np.zeros(self.action_size)
        normalized = self.normalizer.normalize(observation[None, :]).astype(np.float32)
        with torch.no_grad():
            return self.model.actor(torch.as_tensor(normalized))[0].numpy()


def run_trial(env: H1BalanceEnv, policy: Policy, magnitude: float, angle: float) -> dict:
    observation = env.reset(push_magnitude=magnitude, push_angle=angle)
    steps = int((PUSH_AT_SECONDS + SECONDS_AFTER_PUSH) * env.reference.fps)

    fell = False
    min_height = np.inf
    for _ in range(steps):
        observation, _, done, info = env.step(policy.act(observation))
        min_height = min(min_height, float(env.data.xpos[env.pelvis_id][2]))
        if done:
            fell = bool(info["fell"])
            break

    height = float(env.data.xpos[env.pelvis_id][2])
    upright = float(-env._projected_gravity()[2])
    recovered = (not fell) and height >= RECOVERED_HEIGHT and upright >= RECOVERED_UPRIGHT

    return {
        "recovered": bool(recovered),
        "final_height": round(height, 4),
        "min_height": round(min_height, 4),
        "upright": round(upright, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--baseline", action="store_true",
                        help="evaluate the zero-action PD controller instead")
    parser.add_argument("--motions", type=pathlib.Path,
                        default=REPO / "training" / "motions" / "generated")
    parser.add_argument("--trials", type=int, default=3,
                        help="repeats per (magnitude, direction) cell")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--json", type=pathlib.Path, default=None)
    parser.add_argument("--enforce", action="store_true",
                        help="exit non-zero if the run misses the committed bar")
    parser.add_argument("--magnitudes", type=float, nargs="*", default=None,
                        help="override the sweep, for out-of-distribution tests")
    args = parser.parse_args()

    reference = ReferenceLibrary(args.motions)
    # Pushes are scripted here, so the random schedule is off.
    config = EnvConfig(
        episode_seconds=PUSH_AT_SECONDS + SECONDS_AFTER_PUSH + 0.5,
        pushes=PushSchedule(enabled=False),
    )
    env = H1BalanceEnv(reference, config, seed=args.seed)

    checkpoint = None if args.baseline else args.checkpoint
    if checkpoint is None and not args.baseline:
        raise SystemExit("pass --checkpoint, or --baseline for the PD-only control")

    policy = Policy(checkpoint, env.observation_size, env.action_size)
    magnitudes = tuple(args.magnitudes) if args.magnitudes else MAGNITUDES_N

    by_magnitude: dict[str, dict] = {}
    by_direction: dict[str, list[bool]] = {}
    started = time.time()

    for magnitude in magnitudes:
        outcomes: list[bool] = []
        for d in range(DIRECTIONS):
            angle = 2 * np.pi * d / DIRECTIONS
            label = f"{int(round(np.degrees(angle)))}deg"
            for _ in range(args.trials):
                result = run_trial(env, policy, magnitude, angle)
                outcomes.append(result["recovered"])
                by_direction.setdefault(label, []).append(result["recovered"])

        by_magnitude[f"{magnitude:.0f}N"] = {
            "trials": len(outcomes),
            "recovery_rate": round(float(np.mean(outcomes)), 3),
        }
        print(
            f"{magnitude:5.0f} N  recovery {np.mean(outcomes):5.1%}  "
            f"({len(outcomes)} trials)",
            flush=True,
        )

    rates = [cell["recovery_rate"] for cell in by_magnitude.values()]
    mean_recovery = float(np.mean(rates))
    at_100 = by_magnitude.get("100N", {}).get("recovery_rate")

    report = {
        "policy": "pd-baseline" if args.baseline else str(checkpoint),
        "trials_per_cell": args.trials,
        "directions": DIRECTIONS,
        "push_duration_s": config.pushes.duration_s,
        "seconds_after_push": SECONDS_AFTER_PUSH,
        "recovery_by_magnitude": by_magnitude,
        "recovery_by_direction": {
            label: round(float(np.mean(values)), 3) for label, values in by_direction.items()
        },
        "mean_recovery": round(mean_recovery, 3),
        "bar": {
            "mean_recovery": MIN_MEAN_RECOVERY,
            "recovery_at_100N": MIN_RECOVERY_AT_100N,
        },
        "elapsed_s": round(time.time() - started, 1),
    }

    print(json.dumps(report, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    if args.enforce:
        passed = mean_recovery >= MIN_MEAN_RECOVERY and (
            at_100 is None or at_100 >= MIN_RECOVERY_AT_100N
        )
        if not passed:
            print(
                f"\nFAIL: mean recovery {mean_recovery:.1%} "
                f"(bar {MIN_MEAN_RECOVERY:.0%}), "
                f"100 N {at_100 if at_100 is None else format(at_100, '.1%')} "
                f"(bar {MIN_RECOVERY_AT_100N:.0%})"
            )
            return 1
        print(f"\nPASS: mean recovery {mean_recovery:.1%}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

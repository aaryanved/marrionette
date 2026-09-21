#!/usr/bin/env python3
"""Benchmarks 2, 4, 5 and 6: disturbance recovery.

Four questions, one sweep harness:

2. How often does the robot recover, by push magnitude and direction?
4. What does the learned residual add over the PD controller alone?
5. Does it hold up outside the magnitudes it was trained on?
6. What happens when the physics rate is throttled below its budget?

Every arm is the same trial: settle, push the torso for 150 ms, and ask
three seconds later whether the robot is still standing. Recovery is not
"did not fall instantly" — it is upright, above 0.6 m, three seconds on.

Usage:
  python bench/recovery.py --checkpoint training/runs/<id>/best.pt \\
      --json bench/results/recovery.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import training.envs.h1_balance as balance  # noqa: E402
from training.envs.h1_balance import EnvConfig, H1BalanceEnv, PushSchedule, ReferenceLibrary  # noqa: E402
from training.eval.validate_policy import (  # noqa: E402
    DIRECTIONS,
    MAGNITUDES_N,
    PUSH_AT_SECONDS,
    SECONDS_AFTER_PUSH,
    Policy,
    run_trial,
)

REPO = pathlib.Path(__file__).resolve().parent.parent

# Beyond anything training saw, for the generalization arm.
OUT_OF_DISTRIBUTION_N = (600.0, 750.0, 900.0)

# Physics rates for the frame-budget stress arm, as multiples of the
# shipped 2 ms timestep.
THROTTLED_TIMESTEPS = (0.002, 0.004, 0.008)


def sweep(env, policy, magnitudes, trials: int) -> dict:
    by_magnitude = {}
    by_direction: dict[str, list[bool]] = {}

    for magnitude in magnitudes:
        outcomes = []
        for d in range(DIRECTIONS):
            angle = 2 * np.pi * d / DIRECTIONS
            label = f"{int(round(np.degrees(angle)))}deg"
            for _ in range(trials):
                result = run_trial(env, policy, magnitude, angle)
                outcomes.append(result["recovered"])
                by_direction.setdefault(label, []).append(result["recovered"])
        by_magnitude[f"{magnitude:.0f}N"] = round(float(np.mean(outcomes)), 3)

    rates = list(by_magnitude.values())
    return {
        "recovery_by_magnitude": by_magnitude,
        "recovery_by_direction": {
            label: round(float(np.mean(values)), 3) for label, values in by_direction.items()
        },
        "mean_recovery": round(float(np.mean(rates)), 3),
        "trials": trials * DIRECTIONS * len(magnitudes),
    }


def make_env(motions: pathlib.Path, seed: int, timestep: float | None = None) -> H1BalanceEnv:
    config = EnvConfig(
        episode_seconds=PUSH_AT_SECONDS + SECONDS_AFTER_PUSH + 0.5,
        pushes=PushSchedule(enabled=False),
    )
    env = H1BalanceEnv(ReferenceLibrary(motions), config, seed=seed)
    if timestep is not None:
        env.model.opt.timestep = timestep
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--motions", type=pathlib.Path,
                        default=REPO / "training" / "motions" / "generated")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--json", type=pathlib.Path, default=None)
    args = parser.parse_args()

    started = time.time()
    report: dict = {"benchmark": "disturbance-recovery", "trials_per_cell": args.trials}

    env = make_env(args.motions, args.seed)
    trained = Policy(args.checkpoint, env.observation_size, env.action_size)
    baseline = Policy(None, env.observation_size, env.action_size)

    print("benchmark 2 + 4: recovery by magnitude, residual against PD alone")
    report["residual"] = sweep(env, trained, MAGNITUDES_N, args.trials)
    report["pd_only"] = sweep(env, baseline, MAGNITUDES_N, args.trials)
    for label in ("residual", "pd_only"):
        print(f"  {label:9s} mean {report[label]['mean_recovery']:.1%}  "
              + "  ".join(f"{k} {v:.0%}" for k, v in
                          report[label]["recovery_by_magnitude"].items()))

    print("\nbenchmark 5: magnitudes outside the training distribution")
    report["out_of_distribution"] = sweep(env, trained, OUT_OF_DISTRIBUTION_N, args.trials)
    report["out_of_distribution"]["training_max_n"] = PushSchedule().magnitude_n[1]
    print("  " + "  ".join(
        f"{k} {v:.0%}" for k, v in
        report["out_of_distribution"]["recovery_by_magnitude"].items()))

    print("\nbenchmark 6: recovery as the physics rate is throttled")
    throttled = {}
    for timestep in THROTTLED_TIMESTEPS:
        stressed = make_env(args.motions, args.seed, timestep)
        policy = Policy(args.checkpoint, stressed.observation_size, stressed.action_size)
        result = sweep(stressed, policy, (100.0, 200.0, 300.0), args.trials)
        throttled[f"{1 / timestep:.0f}Hz"] = result["mean_recovery"]
        print(f"  {1 / timestep:4.0f} Hz  mean {result['mean_recovery']:.1%}")
    report["throttled_physics"] = throttled

    report["elapsed_s"] = round(time.time() - started, 1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

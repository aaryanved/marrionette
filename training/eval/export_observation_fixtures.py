#!/usr/bin/env python3
"""Pin the browser's observation builder to the training environment's.

The policy's observation layout is a contract between two languages. Get it
wrong and nothing crashes: the network still runs, still returns numbers in
range, and is simply describing a different robot. These fixtures turn that
into a test failure.

Each fixture records the raw simulator state the browser has access to,
alongside the observation vector this environment built from it.

Usage: python training/eval/export_observation_fixtures.py
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from training.envs.h1_balance import EnvConfig, H1BalanceEnv, PushSchedule, ReferenceLibrary

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "control" / "tests" / "fixtures" / "observation.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=pathlib.Path,
                        default=REPO / "training" / "motions" / "generated")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=31337)
    args = parser.parse_args()

    reference = ReferenceLibrary(args.motions)
    env = H1BalanceEnv(
        reference,
        EnvConfig(episode_seconds=4.0, pushes=PushSchedule(enabled=True)),
        seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)

    fixtures = []
    env.reset()

    for i in range(args.samples):
        action = rng.uniform(-1, 1, env.action_size) * (0.6 if i % 3 else 0.0)

        # The observation is built inside step(), before the environment
        # rolls its "previous" state forward. Capture those inputs first or
        # the fixture is off by one control step.
        previous_action = env._previous_action.copy()
        previous_com = env._previous_com.copy()

        observation, _, done, _ = env.step(action)

        fixtures.append(
            {
                "pelvisRotation": env.data.xmat[env.pelvis_id].tolist(),
                "qpos": env.data.qpos.tolist(),
                "qvel": env.data.qvel.tolist(),
                "centreOfMass": env.data.subtree_com[0].tolist(),
                "previousCentreOfMass": previous_com.tolist(),
                "footPositions": np.concatenate(
                    [env.data.site_xpos[i] for i in env.foot_site_ids]
                ).tolist(),
                "reference": env._window[min(env._step, len(env._window) - 2)].tolist(),
                "nextReference": env._window[
                    min(env._step, len(env._window) - 2) + 1
                ].tolist(),
                "previousAction": previous_action.tolist(),
                "expected": observation.tolist(),
            }
        )

        if done:
            env.reset()

    payload = {
        "generator": "training/eval/export_observation_fixtures.py",
        "observationSize": env.observation_size,
        "qposAdr": env.qpos_adr.tolist(),
        "dofAdr": env.dof_adr.tolist(),
        "referenceFps": reference.fps,
        "residualScale": env.residual_scale.tolist(),
        "neutralReference": [
            float(v) if leg else None
            for v, leg in zip(env.neutral_reference, env.leg_joints)
        ],
        "jointNames": env.joint_names,
        "controlDt": env.model.opt.timestep * 10,
        "fixtures": fixtures,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload) + "\n")
    print(f"wrote {OUT.relative_to(REPO)} with {len(fixtures)} fixtures "
          f"(observation size {env.observation_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

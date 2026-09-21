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
    observation = env.reset()

    for i in range(args.samples):
        step = min(env._step, len(env._window) - 2)
        fixtures.append(
            {
                "pelvisRotation": env.data.xmat[env.pelvis_id].tolist(),
                "qpos": env.data.qpos.tolist(),
                "qvel": env.data.qvel.tolist(),
                "centreOfMass": env.data.subtree_com[0].tolist(),
                "footPositions": np.concatenate(
                    [env.data.site_xpos[i] for i in env.foot_site_ids]
                ).tolist(),
                "reference": env._window[step].tolist(),
                "nextReference": env._window[step + 1].tolist(),
                "previousAction": env._previous_action.tolist(),
                "expected": observation.tolist(),
            }
        )

        action = rng.uniform(-1, 1, env.action_size) * (0.6 if i % 3 else 0.0)
        observation, _, done, _ = env.step(action)
        if done:
            observation = env.reset()

    payload = {
        "generator": "training/eval/export_observation_fixtures.py",
        "observationSize": env.observation_size,
        "qposAdr": env.qpos_adr.tolist(),
        "dofAdr": env.dof_adr.tolist(),
        "referenceFps": reference.fps,
        "fixtures": fixtures,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload) + "\n")
    print(f"wrote {OUT.relative_to(REPO)} with {len(fixtures)} fixtures "
          f"(observation size {env.observation_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

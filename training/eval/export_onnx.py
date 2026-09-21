#!/usr/bin/env python3
"""Export a trained policy to ONNX for the browser.

Observation normalization is baked into the graph. A policy whose normalizer
does not travel with it produces confident nonsense the moment it runs
somewhere else, and "remember to normalize the same way" is not a contract
worth relying on across two languages.

The exported graph is deterministic: it returns the distribution's mean, not
a sample. Exploration noise belongs in training.

Usage:
  python training/eval/export_onnx.py --checkpoint training/runs/<id>/best.pt
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch
from torch import nn

from training.policies.ppo import ActorCritic

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "web" / "public" / "models" / "balance.onnx"


class DeployedPolicy(nn.Module):
    """Normalizer plus actor, as one graph."""

    def __init__(self, actor: nn.Module, mean: np.ndarray, var: np.ndarray):
        super().__init__()
        self.actor = actor
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(np.sqrt(var + 1e-8), dtype=torch.float32))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized = torch.clamp((observation - self.mean) / self.scale, -10.0, 10.0)
        # The environment clips actions to [-1, 1] before scaling them into
        # residual radians; doing it here means the browser cannot forget to.
        return torch.clamp(self.actor(normalized), -1.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--metrics", type=pathlib.Path, default=None,
                        help="validation report to record alongside the model")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mean = np.asarray(state["obs_mean"], dtype=np.float64)
    var = np.asarray(state["obs_var"], dtype=np.float64)
    observation_size = len(mean)

    # Infer the action size from the actor's last layer.
    action_size = state["policy"]["actor.4.bias"].shape[0]

    policy = ActorCritic(observation_size, action_size)
    policy.load_state_dict(state["policy"])
    policy.eval()

    deployed = DeployedPolicy(policy.actor, mean, var).eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        deployed,
        (torch.zeros(1, observation_size),),
        str(args.out),
        input_names=["observation"],
        output_names=["residual"],
        dynamic_axes={"observation": {0: "batch"}, "residual": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    meta = {
        "checkpoint": str(args.checkpoint),
        "observation_size": observation_size,
        "action_size": action_size,
        "bytes": args.out.stat().st_size,
        "record": state.get("record"),
    }
    if args.metrics and args.metrics.exists():
        meta["validation"] = json.loads(args.metrics.read_text())

    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"exported {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

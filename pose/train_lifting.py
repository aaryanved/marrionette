#!/usr/bin/env python3
"""Train the 2D-to-3D lifting model and export it to ONNX.

Trains on 3D poses from the CMU Motion Capture Database, with the 2D half of
each pair generated on the fly by projecting through randomized virtual
cameras. Validation uses a held-out set of *subjects*, not a random split of
frames: consecutive mocap frames are near-duplicates, so a frame-level split
would report a number that has nothing to do with generalization.

The exported model is only written if it beats the committed quality bar, so
a bad run cannot silently replace a good checkpoint.

Usage:
  python pose/train_lifting.py --dataset pose/data/cmu3d.npz --epochs 40
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pose.joints import JOINT_NAMES, NUM_JOINTS  # noqa: E402
from pose.lifting_data import CameraRanges, mpjpe_mm, project  # noqa: E402
from pose.model import LiftingNet  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "web" / "public" / "models" / "lifting.onnx"
METRICS_OUT = REPO / "pose" / "lifting-metrics.json"

# A new checkpoint may only replace the shipped one if it clears this bar.
#
# Set from the first run that trained to convergence, which reached 74.8 mm,
# with headroom so the bar guards against regressions rather than being
# something a run has to scrape past. Lowering it is a deliberate act: it
# should follow a model that is genuinely better, not precede one.
MAX_VALIDATION_MPJPE_MM = 85.0

# Every tenth subject is held out. Subject identity, not frame index, is what
# a lifting model must generalize across.
VALIDATION_MODULUS = 10


def device_for(preference: str) -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_dataset(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    poses = data["poses"].astype(np.float32)
    subject = data["subject"]
    stored = [str(n) for n in data["joint_names"]]
    if stored != JOINT_NAMES:
        raise SystemExit(f"dataset joint order does not match pose/joints.py: {stored}")
    return poses, subject


def make_validation_set(
    poses: np.ndarray, rng: np.random.Generator, noise_px: float
) -> tuple[torch.Tensor, np.ndarray]:
    """A fixed validation set, so every epoch is scored on the same cameras."""
    inputs, targets = project(poses, rng, noise_px=noise_px)
    return torch.from_numpy(inputs), targets


def evaluate(model: nn.Module, inputs: torch.Tensor, targets: np.ndarray, device) -> float:
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(inputs), 8192):
            batch = inputs[start : start + 8192].to(device)
            predictions.append(model(batch).cpu().numpy())
    return mpjpe_mm(np.concatenate(predictions), targets)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--noise-px", type=float, default=6.0)
    parser.add_argument("--flip-probability", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--max-mpjpe",
        type=float,
        default=MAX_VALIDATION_MPJPE_MM,
        help="quality bar the run must clear before the model is exported",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = device_for(args.device)

    poses, subject = load_dataset(args.dataset)
    is_validation = (subject % VALIDATION_MODULUS) == 0
    train_poses = poses[~is_validation]
    validation_poses = poses[is_validation]

    print(
        f"{len(train_poses)} training poses from {len(set(subject[~is_validation].tolist()))} "
        f"subjects; {len(validation_poses)} validation poses from "
        f"{len(set(subject[is_validation].tolist()))} held-out subjects",
        flush=True,
    )

    # Cap the validation set so scoring stays quick; it is already large.
    if len(validation_poses) > 40000:
        keep = rng.choice(len(validation_poses), 40000, replace=False)
        validation_poses = validation_poses[keep]
    validation_inputs, validation_targets = make_validation_set(
        validation_poses, np.random.default_rng(12345), args.noise_px
    )

    model = LiftingNet(width=args.width, blocks=args.blocks, dropout=args.dropout).to(device)
    print(f"model has {model.parameter_count:,} parameters", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train_poses) // args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.15
    )
    criterion = nn.MSELoss()

    best = float("inf")
    best_state = None
    history = []
    started = time.time()

    for epoch in range(args.epochs):
        # Fresh camera angles every epoch: the same 3D pose seen from a new
        # viewpoint is a genuinely new training example.
        order = rng.permutation(len(train_poses))
        epoch_inputs, epoch_targets = project(
            train_poses[order],
            rng,
            ranges=CameraRanges(),
            noise_px=args.noise_px,
            flip_probability=args.flip_probability,
        )
        inputs = torch.from_numpy(epoch_inputs)
        targets = torch.from_numpy(epoch_targets)

        model.train()
        running = 0.0
        for step in range(steps_per_epoch):
            start = step * args.batch_size
            batch_x = inputs[start : start + args.batch_size].to(device)
            batch_y = targets[start : start + args.batch_size].to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            schedule.step()
            running += loss.item()

        validation = evaluate(model, validation_inputs, validation_targets, device)
        history.append({"epoch": epoch + 1, "train_mse": running / steps_per_epoch,
                        "validation_mpjpe_mm": validation})
        if validation < best:
            best = validation
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"epoch {epoch + 1:3d}/{args.epochs}  "
            f"train mse {running / steps_per_epoch:.5f}  "
            f"val MPJPE {validation:6.1f} mm  best {best:6.1f}  "
            f"{time.time() - started:.0f}s",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"\nbest validation MPJPE: {best:.1f} mm (bar is {args.max_mpjpe:.1f} mm)")
    if best > args.max_mpjpe:
        print("FAIL: run did not clear the quality bar; nothing exported")
        return 1

    export_onnx(model, args.out, device)
    metrics = {
        "validation_mpjpe_mm": round(best, 2),
        "quality_bar_mm": args.max_mpjpe,
        "parameters": model.parameter_count,
        "joints": JOINT_NAMES,
        "input": {"name": "keypoints2d", "shape": ["batch", NUM_JOINTS * 2]},
        "output": {"name": "pose3d", "shape": ["batch", NUM_JOINTS * 3]},
        "training": {
            "dataset": str(args.dataset.name),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "noise_px": args.noise_px,
            "validation_subject_modulus": VALIDATION_MODULUS,
            "seed": args.seed,
        },
        "history": history,
    }
    METRICS_OUT.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {METRICS_OUT.relative_to(REPO)}")
    return 0


def export_onnx(model: nn.Module, out: pathlib.Path, device) -> None:
    model.eval().to("cpu")
    dummy = torch.zeros(1, NUM_JOINTS * 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(out),
        input_names=["keypoints2d"],
        output_names=["pose3d"],
        dynamic_axes={"keypoints2d": {0: "batch"}, "pose3d": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    size_mb = out.stat().st_size / 1e6
    print(f"exported {out} ({size_mb:.2f} MB)")
    model.to(device)


if __name__ == "__main__":
    raise SystemExit(main())

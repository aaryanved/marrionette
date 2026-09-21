#!/usr/bin/env python3
"""Train the residual balance policy with PPO.

The policy does not replace the PD controller. It outputs a residual on the
reference the controller is already tracking, so a zero action reproduces
today's behaviour exactly and a policy failure degrades to the baseline
rather than to noise.

Runs on a laptop. MuJoCo's rigid-body solver does not need a GPU cluster;
what it needs is cores, so environments are spread across worker processes.

Usage:
  python training/train_balance.py --motions training/motions/generated \
      --steps 4000000 --workers 8
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import time

import numpy as np
import torch

from training.envs.h1_balance import EnvConfig, H1BalanceEnv, ReferenceLibrary
from training.envs.vector import SubprocVectorEnv
from training.policies.ppo import ActorCritic, PPO, PPOConfig, RunningNormalizer, compute_gae

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RUN_DIR = REPO / "training" / "runs"


@dataclasses.dataclass
class WorkerSpec:
    """Environment factory sent to a worker process.

    A dataclass rather than a closure because `spawn` pickles this, and a
    closure defined inside a function is not picklable.
    """

    motions: pathlib.Path
    count: int
    seed: int
    episode_seconds: float

    def __call__(self) -> list[H1BalanceEnv]:
        reference = ReferenceLibrary(self.motions)
        config = EnvConfig(episode_seconds=self.episode_seconds)
        return [
            H1BalanceEnv(reference, config, seed=self.seed * 1000 + i)
            for i in range(self.count)
        ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=pathlib.Path, required=True)
    parser.add_argument("--steps", type=int, default=4_000_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--steps-per-env", type=int, default=128)
    parser.add_argument("--episode-seconds", type=float, default=8.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", type=pathlib.Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--resume", type=pathlib.Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)

    envs = SubprocVectorEnv(
        [
            WorkerSpec(args.motions, args.envs_per_worker, args.seed + w, args.episode_seconds)
            for w in range(args.workers)
        ]
    )

    device = torch.device("cpu")
    config = PPOConfig(steps_per_env=args.steps_per_env, learning_rate=args.learning_rate)
    policy = ActorCritic(envs.observation_size, envs.action_size,
                         initial_log_std=config.initial_log_std).to(device)
    normalizer = RunningNormalizer(envs.observation_size)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint["policy"])
        normalizer.mean = checkpoint["obs_mean"]
        normalizer.var = checkpoint["obs_var"]
        normalizer.count = checkpoint["obs_count"]
        print(f"resumed from {args.resume}")

    trainer = PPO(policy, config, device)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_path = args.run_dir / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id}: {envs.num_envs} envs, obs {envs.observation_size}, "
          f"act {envs.action_size}")

    observations = envs.reset()
    batch = config.steps_per_env * envs.num_envs
    iterations = max(1, args.steps // batch)

    episode_returns = np.zeros(envs.num_envs)
    episode_lengths = np.zeros(envs.num_envs)
    recent_returns: list[float] = []
    recent_lengths: list[float] = []
    recent_falls: list[float] = []
    history = []
    started = time.time()
    best_score = -np.inf

    for iteration in range(1, iterations + 1):
        obs_buffer = np.zeros((config.steps_per_env, envs.num_envs, envs.observation_size),
                              dtype=np.float32)
        act_buffer = np.zeros((config.steps_per_env, envs.num_envs, envs.action_size),
                              dtype=np.float32)
        logp_buffer = np.zeros((config.steps_per_env, envs.num_envs), dtype=np.float32)
        rew_buffer = np.zeros((config.steps_per_env, envs.num_envs), dtype=np.float32)
        done_buffer = np.zeros((config.steps_per_env, envs.num_envs), dtype=np.float32)
        val_buffer = np.zeros((config.steps_per_env, envs.num_envs), dtype=np.float32)

        info_terms: dict[str, list[float]] = {}

        for step in range(config.steps_per_env):
            normalizer.update(observations)
            normalized = normalizer.normalize(observations).astype(np.float32)
            obs_buffer[step] = normalized

            with torch.no_grad():
                tensor = torch.as_tensor(normalized, device=device)
                actions, log_probs, values = policy.act(tensor)

            act_buffer[step] = actions.cpu().numpy()
            logp_buffer[step] = log_probs.cpu().numpy()
            val_buffer[step] = values.cpu().numpy()

            observations, rewards, dones, infos = envs.step(act_buffer[step])
            rew_buffer[step] = rewards
            done_buffer[step] = dones

            # Bootstrap through time-limit truncations: those episodes did
            # not fail, and treating them as terminal teaches the critic that
            # lasting the full eight seconds is worth nothing.
            truncated = [i for i, info in enumerate(infos) if info.get("truncated")]
            if truncated:
                with torch.no_grad():
                    terminal = np.array(
                        [normalizer.normalize(infos[i]["terminal_observation"][None, :])[0]
                         for i in truncated],
                        dtype=np.float32,
                    )
                    values = policy.critic(
                        torch.as_tensor(terminal, device=device)
                    ).squeeze(-1).cpu().numpy()
                for slot, value in zip(truncated, np.atleast_1d(values)):
                    rew_buffer[step, slot] += config.gamma * float(value)

            episode_returns += rewards
            episode_lengths += 1
            for i, (done, info) in enumerate(zip(dones, infos)):
                for key in ("track_upper", "upright", "com_offset", "residual", "assist"):
                    info_terms.setdefault(key, []).append(info[key])
                if done:
                    recent_returns.append(episode_returns[i])
                    recent_lengths.append(episode_lengths[i])
                    recent_falls.append(1.0 if info["fell"] else 0.0)
                    episode_returns[i] = 0.0
                    episode_lengths[i] = 0.0

        with torch.no_grad():
            last_values = policy.critic(
                torch.as_tensor(normalizer.normalize(observations).astype(np.float32),
                                device=device)
            ).squeeze(-1).cpu().numpy()

        advantages, returns = compute_gae(
            rew_buffer, val_buffer, done_buffer, last_values, config.gamma, config.gae_lambda
        )
        stats = trainer.update(obs_buffer, act_buffer, logp_buffer, advantages, returns)

        recent_returns = recent_returns[-200:]
        recent_lengths = recent_lengths[-200:]
        recent_falls = recent_falls[-200:]

        elapsed = time.time() - started
        total_steps = iteration * batch
        mean_return = float(np.mean(recent_returns)) if recent_returns else 0.0
        mean_length = float(np.mean(recent_lengths)) if recent_lengths else 0.0
        fall_rate = float(np.mean(recent_falls)) if recent_falls else 1.0
        survival = 1.0 - fall_rate

        record = {
            "iteration": iteration,
            "steps": total_steps,
            "return": round(mean_return, 2),
            "episode_length": round(mean_length, 1),
            "survival_rate": round(survival, 3),
            **{k: round(float(np.mean(v)), 4) for k, v in info_terms.items()},
            **{k: round(v, 5) for k, v in stats.items()},
        }
        history.append(record)

        print(
            f"it {iteration:4d}  steps {total_steps / 1e6:5.2f}M  "
            f"return {mean_return:7.1f}  len {mean_length:5.1f}  "
            f"survive {survival:5.1%}  upright {record.get('upright', 0):.3f}  "
            f"com {record.get('com_offset', 0):.3f}  assist {record.get('assist', 0):.3f}  "
            f"{total_steps / max(elapsed, 1e-6):6.0f} steps/s",
            flush=True,
        )

        # Promote on survival first, then on return: a policy that stays
        # upright longer is the one this project needs, and return can be
        # inflated by tracking reward while falling over.
        score = survival * 1000 + mean_return
        if iteration >= 5 and score > best_score:
            best_score = score
            save(run_path / "best.pt", policy, normalizer, record, args)

        if iteration % 25 == 0 or iteration == iterations:
            save(run_path / "latest.pt", policy, normalizer, record, args)
            (run_path / "history.json").write_text(json.dumps(history, indent=1) + "\n")

    envs.close()
    (run_path / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    print(f"\nrun complete: {run_path}")
    return 0


def save(path: pathlib.Path, policy, normalizer, record, args) -> None:
    torch.save(
        {
            "policy": policy.state_dict(),
            "obs_mean": normalizer.mean,
            "obs_var": normalizer.var,
            "obs_count": normalizer.count,
            "record": record,
            "args": vars(args) | {"motions": str(args.motions), "run_dir": str(args.run_dir),
                                  "resume": str(args.resume) if args.resume else None},
        },
        path,
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Run several environments in parallel worker processes.

MuJoCo steps fast but Python does not, and PPO spends most of its wall clock
inside `env.step`. One process per core, each holding a few environments,
turns that into the machine's real throughput. This is the plain
subprocess-vector-env pattern rather than a dependency on a large RL
framework: the whole thing is one file and prints its own numbers.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Callable

import numpy as np


def _worker(remote, parent_remote, make_envs: Callable[[], list], seed_base: int) -> None:
    parent_remote.close()
    envs = make_envs()
    observations = [env.reset() for env in envs]

    try:
        while True:
            command, payload = remote.recv()

            if command == "step":
                results = []
                for i, (env, action) in enumerate(zip(envs, payload)):
                    observation, reward, done, info = env.step(action)
                    if done:
                        # An episode that ran out of time has not failed, and
                        # zeroing its bootstrap would teach the value function
                        # that surviving to the end is worth nothing. Report
                        # the terminal observation so the trainer can
                        # bootstrap through a truncation.
                        info = {
                            **info,
                            "terminal_observation": observation,
                            "truncated": not info["fell"],
                        }
                        observation = env.reset()
                    observations[i] = observation
                    results.append((observation, reward, done, info))
                remote.send(results)

            elif command == "reset":
                for i, env in enumerate(envs):
                    observations[i] = env.reset(**(payload or {}))
                remote.send(list(observations))

            elif command == "spec":
                remote.send((envs[0].observation_size, envs[0].action_size, len(envs)))

            elif command == "close":
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class SubprocVectorEnv:
    def __init__(self, make_envs: list[Callable[[], list]]):
        context = mp.get_context("spawn")
        self.remotes, work_remotes = zip(*[context.Pipe() for _ in make_envs])
        self.processes = []

        for index, (work_remote, remote, factory) in enumerate(
            zip(work_remotes, self.remotes, make_envs)
        ):
            process = context.Process(
                target=_worker, args=(work_remote, remote, factory, index), daemon=True
            )
            process.start()
            work_remote.close()
            self.processes.append(process)

        self.remotes[0].send(("spec", None))
        observation_size, action_size, per_worker = self.remotes[0].recv()
        self.observation_size = observation_size
        self.action_size = action_size
        self.per_worker = per_worker
        self.num_envs = per_worker * len(self.remotes)

    def reset(self, **kwargs) -> np.ndarray:
        for remote in self.remotes:
            remote.send(("reset", kwargs or None))
        return np.array([obs for remote in self.remotes for obs in remote.recv()])

    def step(self, actions: np.ndarray):
        chunks = np.split(actions, len(self.remotes))
        for remote, chunk in zip(self.remotes, chunks):
            remote.send(("step", chunk))

        observations, rewards, dones, infos = [], [], [], []
        for remote in self.remotes:
            for observation, reward, done, info in remote.recv():
                observations.append(observation)
                rewards.append(reward)
                dones.append(done)
                infos.append(info)

        return np.array(observations), np.array(rewards), np.array(dones), infos

    def close(self) -> None:
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5)

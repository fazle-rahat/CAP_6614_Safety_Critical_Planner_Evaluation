"""Replays precomputed trajectories (e.g. AutoVLA generated with vLLM) through the devkit's run_pdm_score.

replay_path: npz with tokens (N,), proposals (N, K, 8, 3), own_score (N, K), chosen (N,)
The executed trajectory is proposals[chosen]; dump_driver.py (AGENT=replay) also scores the other proposals.
No sensors are loaded; requires_scene gives access to the scene token.
"""
from typing import Dict, List

import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, Trajectory


class ReplayAgent(AbstractAgent):
    def __init__(self, trajectory_sampling: TrajectorySampling, replay_path: str):
        super().__init__(requires_scene=True)   # the base __init__ sets the instance attribute
        self._trajectory_sampling = trajectory_sampling
        self._replay_path = replay_path
        self.last: Dict = {}

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        d = np.load(self._replay_path, allow_pickle=False)
        self._index = {t: i for i, t in enumerate(d["tokens"].tolist())}
        self._proposals, self._own, self._chosen = d["proposals"], d["own_score"], d["chosen"]

    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig.build_no_sensors()

    def compute_trajectory(self, agent_input: AgentInput, scene: Scene) -> Trajectory:
        i = self._index[scene.scene_metadata.initial_token]
        props = self._proposals[i]
        self.last = {"proposals": props, "own_score": self._own[i], "chosen": int(self._chosen[i])}
        return Trajectory(props[int(self._chosen[i])].astype(np.float32), self._trajectory_sampling)

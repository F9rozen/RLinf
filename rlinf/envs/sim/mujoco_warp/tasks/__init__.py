# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tasks a ``MujocoWarpEnv`` can run, selected by ``task_name``."""

from __future__ import annotations

from typing import Any

from rlinf.envs.sim.mujoco_warp.task import TaskWrapper
from rlinf.envs.sim.mujoco_warp.tasks.locomotion import TASK_SPECS, LocomotionTask

__all__ = ["TASK_NAMES", "make_task"]

R2_RUBIKS_CUBE = "r2_rubiks_cube"

TASK_NAMES: tuple[str, ...] = (*TASK_SPECS, R2_RUBIKS_CUBE)


def make_task(task_name: str, seed: int, task_cfg: dict[str, Any]) -> TaskWrapper:
    """Build the task named ``task_name``.

    Args:
        task_name: One of :data:`TASK_NAMES`.
        seed: Seed mixed into deterministic reset noise.
        task_cfg: Task-specific settings; locomotion tasks take none.

    Returns:
        The task.
    """
    if task_name in TASK_SPECS:
        if task_cfg:
            raise ValueError(
                f"Locomotion task {task_name!r} takes no task_cfg, got {task_cfg}."
            )
        return LocomotionTask(TASK_SPECS[task_name], seed=seed)
    if task_name == R2_RUBIKS_CUBE:
        from rlinf.envs.sim.mujoco_warp.tasks.r2_rubiks_cube import (
            R2RubiksCubeConfig,
            R2RubiksCubeTask,
        )

        return R2RubiksCubeTask(R2RubiksCubeConfig(**task_cfg), seed=seed)
    raise ValueError(
        f"Unknown mujoco_warp task {task_name!r}. Available tasks: {list(TASK_NAMES)}"
    )

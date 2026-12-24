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

"""Robbyant R2 real-world Rubik's cube solving environment and vision stack."""

from __future__ import annotations

from rlinf.robotics.parts.arms.r2 import R2RobotState

from .base import R2Env, R2EnvConfig
from .cube import CubeStepStats, R2CubeFault, R2CubeReal, R2CubeRealConfig
from .cube_state import CubeState, invert_moves, parse_moves
from .llm_planner import CloudLLMConfig, LLMCubePlanner, PlanResult
from .move_compiler import CompiledOp, MoveToArmCompiler
from .reach import R2ReachConfig, R2ReachEnv
from .vision import (
    CUBE_SYMMETRY_TFS,
    ONBOARD_CAMERAS,
    R2EnvFoundationPose,
    R2VisionConfig,
    align_head_to_model,
    canonicalize_cube_rotation,
    fit_rgbd,
)

TASKS: dict = {}

__all__ = [
    "CUBE_SYMMETRY_TFS",
    "ONBOARD_CAMERAS",
    "TASKS",
    "CloudLLMConfig",
    "CompiledOp",
    "CubeState",
    "CubeStepStats",
    "LLMCubePlanner",
    "MoveToArmCompiler",
    "PlanResult",
    "R2CubeFault",
    "R2CubeReal",
    "R2CubeRealConfig",
    "R2Env",
    "R2EnvConfig",
    "R2EnvFoundationPose",
    "R2ReachConfig",
    "R2ReachEnv",
    "R2RobotState",
    "R2VisionConfig",
    "align_head_to_model",
    "canonicalize_cube_rotation",
    "fit_rgbd",
    "invert_moves",
    "parse_moves",
]

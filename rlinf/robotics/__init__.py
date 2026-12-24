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

"""Public API for R2 robot parts, composition, placement, and discovery."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .adapters import (
        LegacyObservationAdapter,
        VectorActionAdapter,
        VectorActionBinding,
    )
    from .discovery import (
        RobotAutoConfig,
        RobotConfig,
        RobotDiscovery,
        RobotInfo,
        RobotRegistration,
        build_robot,
        register_robot,
    )
    from .parts import (
        Action,
        CommandBatch,
        Connection,
        ControllablePart,
        FaultLevel,
        Features,
        HealthStatus,
        JointGroupSpec,
        JointStream,
        MotionProfile,
        Observation,
        PartGroup,
        RobotPart,
        SetpointStreamer,
    )
    from .parts.arms import ARM_STATE_FIELDS, Arm, ArmState, BaseArm
    from .parts.cameras import BaseCamera, Camera, CameraInfo
    from .parts.end_effectors import BaseGripper, BaseHand, EndEffector
    from .parts.mobility import MobileBase
    from .parts.views import MethodArm, MethodCamera, MethodEndEffector
    from .robot import Robot
    from .robots import R2Config, R2Robot

_MODULE_GROUPS: dict[str, tuple[str, ...]] = {
    ".parts": (
        "Action",
        "CommandBatch",
        "Connection",
        "ControllablePart",
        "FaultLevel",
        "Features",
        "HealthStatus",
        "JointGroupSpec",
        "JointStream",
        "MotionProfile",
        "Observation",
        "PartGroup",
        "RobotPart",
        "SetpointStreamer",
    ),
    ".parts.arms": ("ARM_STATE_FIELDS", "Arm", "ArmState", "BaseArm"),
    ".parts.cameras": ("BaseCamera", "Camera", "CameraInfo"),
    ".parts.end_effectors": ("BaseGripper", "BaseHand", "EndEffector"),
    ".parts.mobility": ("MobileBase",),
    ".robot": ("Robot",),
    ".parts.views": ("MethodArm", "MethodCamera", "MethodEndEffector"),
    ".robots": ("R2Config", "R2Robot"),
    ".adapters": (
        "LegacyObservationAdapter",
        "VectorActionAdapter",
        "VectorActionBinding",
    ),
    ".discovery": (
        "RobotAutoConfig",
        "RobotConfig",
        "RobotDiscovery",
        "RobotInfo",
        "RobotRegistration",
        "build_robot",
        "register_robot",
    ),
}

_MODULE_BY_NAME: dict[str, str] = {
    name: module for module, names in _MODULE_GROUPS.items() for name in names
}

__all__ = sorted(_MODULE_BY_NAME.keys())

_DISCOVERY_NAMES = frozenset(_MODULE_GROUPS[".discovery"])


def __getattr__(name: str) -> Any:
    module_name = _MODULE_BY_NAME.get(name)
    if module_name is None:
        raise AttributeError(name)
    module = import_module(module_name, __name__)
    if name in _DISCOVERY_NAMES:
        import_module(".robots", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value

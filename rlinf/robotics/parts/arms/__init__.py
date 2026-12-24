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

"""Arm interfaces and R2 hardware backend."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .base import ARM_STATE_FIELDS, Arm, ArmState, BaseArm
    from .r2 import (
        R2Arm,
        R2Camera,
        R2Connection,
        R2HandView,
        R2IKConfig,
        R2IKResult,
        R2KinematicsAdapter,
        R2MobileBase,
        R2RobotState,
    )

_MODULE_BY_NAME: dict[str, str] = {
    "ARM_STATE_FIELDS": ".base",
    "Arm": ".base",
    "ArmState": ".base",
    "BaseArm": ".base",
    "R2Arm": ".r2",
    "R2Camera": ".r2",
    "R2Connection": ".r2",
    "R2HandView": ".r2",
    "R2IKConfig": ".r2",
    "R2IKResult": ".r2",
    "R2KinematicsAdapter": ".r2",
    "R2MobileBase": ".r2",
    "R2RobotState": ".r2",
}

__all__ = sorted(_MODULE_BY_NAME.keys())


def load_drivers() -> None:
    """Import registered arm modules."""
    for module_name in sorted(set(_MODULE_BY_NAME.values())):
        import_module(module_name, __name__)


def __getattr__(name: str) -> Any:
    module_name = _MODULE_BY_NAME.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value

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

"""Real-world R2 robot environments."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .env import RealWorldEnv

__all__ = ["RealWorldEnv", "load_tasks"]

_ROBOT_PACKAGES = (".r2",)
_loaded = False


def load_tasks() -> None:
    """Import R2 real-world package."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    for module in _ROBOT_PACKAGES:
        importlib.import_module(module, __name__)
    env_module = importlib.import_module(".env", __name__)
    env_module.RealWorldEnv.realworld_setup()


def __getattr__(name: str) -> Any:
    if name != "RealWorldEnv":
        raise AttributeError(name)
    load_tasks()
    value = importlib.import_module(".env", __name__).RealWorldEnv
    globals()[name] = value
    return value

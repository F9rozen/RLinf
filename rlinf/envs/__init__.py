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

"""Real-world R2 environments."""

from enum import Enum


class SupportedEnvType(Enum):
    REAL = "real"


def get_env_cls(env_type: str, env_cfg=None):
    del env_cfg
    if SupportedEnvType(env_type) == SupportedEnvType.REAL:
        from rlinf.envs.real import RealWorldEnv

        return RealWorldEnv
    raise NotImplementedError(f"Environment type {env_type} not implemented")

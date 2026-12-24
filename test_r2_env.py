#!/usr/bin/env python3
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

"""Root entrypoint forwarding to ``toolkits.realworld_check.test_r2_env``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_TARGET = str(Path(_REPO_ROOT) / "toolkits" / "realworld_check" / "test_r2_env.py")

if __name__ == "__main__" and os.environ.get("_RLINF_R2_BOOTSTRAPPED") != "1":
    offline = any(f in ("-h", "--help", "--mock", "--dry-run") for f in sys.argv[1:])
    need_boot = False
    try:
        import gymnasium  # noqa: F401

        if not offline:
            import rframe  # noqa: F401
            from r2_motion_msgs.msg import TCP

            TCP.__import_type_support__()
    except Exception:
        need_boot = True
    if need_boot and os.path.isfile("/opt/robby/r-types/setup.bash"):
        py_bin = sys.executable
        try:
            import gymnasium  # noqa: F401
        except ImportError:
            if os.path.isfile("/home/robot/RLinf-r2-old/.venv/bin/python"):
                py_bin = "/home/robot/RLinf-r2-old/.venv/bin/python"
        boot = (
            "set +u\n"
            "[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash\n"
            "[ -f /opt/use_py310_for_humble.sh ] && source /opt/use_py310_for_humble.sh\n"
            "for f in /opt/robby/r-types-vendors/setup.bash /opt/robby/r-types/setup.bash; do\n"
            '    [ -f "$f" ] && source "$f"\n'
            "done\n"
            "unset PYTHONNOUSERSITE RMW_IMPLEMENTATION ROS_DOMAIN_ID\n"
            'export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-/opt/robbyant/dynamic_participant.xml}"\n'
            f'export PYTHONPATH="{_REPO_ROOT}${{PYTHONPATH:+:${{PYTHONPATH}}}}"\n'
            "export _RLINF_R2_BOOTSTRAPPED=1\n"
            'exec "$1" "$2" "${@:3}"\n'
        )
        os.execvp("bash", ["bash", "-c", boot, "r2_boot", py_bin, _TARGET, *sys.argv[1:]])

from toolkits.realworld_check.test_r2_env import (  # noqa: E402, F401
    HELP,
    _deferred_interrupts,
    _ensure_r2_ros2_runtime,
    _unlock_robot,
    main,
)

if __name__ == "__main__":
    main()

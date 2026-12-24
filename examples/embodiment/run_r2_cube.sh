#!/usr/bin/env bash
# R2 真机魔方统一入口脚本（所有阶段共用同一脚本，仅通过 --stage 与配置参数区分）
# 全部真机接口默认监听 ROS2 /robot_description 实时标定模型
#
# 常用示例：
#   bash examples/embodiment/run_r2_cube.sh --stage recover                            # 掉电/故障一键上电清错（不动臂）
#   bash examples/embodiment/run_r2_cube.sh --unlock --stage check                     # 连接前先解锁上电并检查状态（任意 --stage 均可叠加 --unlock）
#   bash examples/embodiment/run_r2_cube.sh --stage recover --status-only              # 只读查看系统状态
#   bash examples/embodiment/run_r2_cube.sh --stage check                              # 只读查看双臂 FK/TCP 偏差
#   bash examples/embodiment/run_r2_cube.sh --stage gripper                            # 夹爪开合标定扫描
#   bash examples/embodiment/run_r2_cube.sh --stage start                              # 双臂两段式就位（不闭合夹爪）
#   bash examples/embodiment/run_r2_cube.sh --stage handoff --save-video               # 双臂就位 -> 人递魔方 -> 夹持与6D定位
#   bash examples/embodiment/run_r2_cube.sh --stage vision_static --vision-samples 5   # 静态视觉稳定性评测（不动臂）
#   bash examples/embodiment/run_r2_cube.sh --stage recenter --already-holding         # 视觉滑移归中
#   bash examples/embodiment/run_r2_cube.sh --stage twist_top --already-holding --roundtrip --trials 3 --save-video
#   bash examples/embodiment/run_r2_cube.sh --stage twist_side --already-holding --roundtrip --trials 3 --save-video
#   bash examples/embodiment/run_r2_cube.sh --stage switch_holder --already-holding --roundtrip --save-video
#   bash examples/embodiment/run_r2_cube.sh --stage reorient_y --already-holding --save-video
#   bash examples/embodiment/run_r2_cube.sh --stage reorient_x --already-holding --roundtrip --save-video
#   bash examples/embodiment/run_r2_cube.sh --stage pickup --table-height 0.90 --save-video
#   bash examples/embodiment/run_r2_cube.sh --stage solve --scramble-steps 4 --save-video

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUNDLE_ROOT="${BUNDLE_ROOT:-/home/robot/r2_mujoco_rubiks_foundationpose_bundle}"
PYTHON_BIN="${PYTHON_BIN:-/home/robot/RLinf-r2-old/.venv/bin/python}"

set +u
[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash
[ -f /opt/use_py310_for_humble.sh ] && source /opt/use_py310_for_humble.sh
for setup_file in /opt/robby/r-types-vendors/setup.bash /opt/robby/r-types/setup.bash; do
    [ -f "$setup_file" ] && source "$setup_file"
done
set -u

unset PYTHONNOUSERSITE RMW_IMPLEMENTATION ROS_DOMAIN_ID R2_URDF_PATH
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-/opt/robbyant/dynamic_participant.xml}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export FOUNDATIONPOSE_DIR="${FOUNDATIONPOSE_DIR:-${BUNDLE_ROOT}/foundationpose_assets/FoundationPose}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/r2_cube_cli.py" "$@"

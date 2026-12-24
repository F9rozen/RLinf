# R2 Real-Robot Visual Rubik's Cube Solver (`RLinf-r2`)

Robbyant R2 真机三路本体 RGB-D + `NVlabs/FoundationPose` 6D 位姿感知 + 云端多模态大模型 / 群逆元规划 + 96 状态最少换手 DP 编译 + 双臂闭环魔方还原工程。

所有真机接口默认实时监听 ROS 2 `/robot_description` 标定模型，全部功能（故障上电恢复、标定、单原子评测、桌面抓取、完整还原）统一收敛到同一入口脚本 `examples/embodiment/run_r2_cube.sh`，仅通过 `--stage` 与配置项区分。

- 架构原理与端到端详细数据流文档：
  - Markdown 版：[R2_Real_Robot_Cube_Architecture_and_DataFlow.md](file:///home/robot/RLinf-r2/R2_Real_Robot_Cube_Architecture_and_DataFlow.md)
  - HTML 离线交互图表版：[R2_Real_Robot_Cube_Architecture_and_DataFlow.html](file:///home/robot/RLinf-r2/R2_Real_Robot_Cube_Architecture_and_DataFlow.html)

## 目录结构

```text
RLinf-r2/
├── R2_Real_Robot_Cube_Architecture_and_DataFlow.md    # 真机整体方案、坐标系、视觉/规划/控制详细数据流 (Markdown)
├── R2_Real_Robot_Cube_Architecture_and_DataFlow.html  # 单文件离线自包含 HTML5 版（内嵌矢量数据流图/时序图/MathML公式/实测HUD图）
├── examples/embodiment/
│   ├── run_r2_cube.sh               # 唯一统一启动入口（ROS2 Humble + RFrame + /robot_description）
│   └── r2_cube_cli.py               # 唯一统一 Python CLI（涵盖 recover / check / gripper / start / handoff / 各原子评测 / pickup / solve，支持 --unlock）
├── toolkits/realworld_check/
│   └── test_r2_env.py               # R2 真机交互式调试、连接前 --unlock 解锁与运行时故障恢复工具（根目录 test_r2_env.py 同步转发）
├── rlinf/
│   ├── envs/real/r2/
│   │   ├── base.py                  # R2Env 真机环境封装（支持 unlock_on_connect）
│   │   ├── reach.py                 # R2ReachEnv 关节到达环境
│   │   ├── vision.py                # 全身编码器 FK、/robot_description URDF 自遮挡滤波、FoundationPose 多摄融合、2x2 HUD
│   │   ├── cube.py                  # 真机双臂视觉闭环动作原语与运行时故障自恢复
│   │   ├── cube_state.py            # 3x3 魔方群状态与 Singmaster 变换
│   │   ├── llm_planner.py           # 云端多模态大模型求解器
│   │   └── move_compiler.py         # 96 状态最少换手动态规划编译器
│   ├── robotics/                    # R2 真机 RFrame / ROS2 驱动（unlock_r2_robot / deferred_interrupts / clear_errors）
│   ├── scheduler/                   # 轻量运行期依赖
│   └── utils/logging.py
└── tests/unit_tests/
    └── test_r2_cube_real.py         # 单元测试
```

## 统一脚本用法（`examples/embodiment/run_r2_cube.sh`）

### 1. 故障恢复与只读检查 / 标定
```bash
# 一键驱动上电 + 清错 + 轮询退出 FAULT(state!=4) + 使能 21 轴 + 切回 ServoJ（默认不动臂、不松爪）
bash examples/embodiment/run_r2_cube.sh --stage recover

# 任意阶段叠加 --unlock：连接前自动执行驱动上电 + 清错 + 21 轴使能（驱动掉电无 joint_states 时可直接恢复并进入任务）
bash examples/embodiment/run_r2_cube.sh --unlock --stage check
bash examples/embodiment/run_r2_cube.sh --unlock --stage solve --already-holding --save-video

# 交互式全机诊断与手动控制 / 解锁（兼容 python test_r2_env.py 与 -m 模块调用）
python -m toolkits.realworld_check.test_r2_env --unlock --no-move

# 只读查看控制器健康态与关节角
bash examples/embodiment/run_r2_cube.sh --stage recover --status-only

# 只读查看双臂 FK / TCP / 起始位偏差
bash examples/embodiment/run_r2_cube.sh --stage check

# 夹爪开合度扫描测试（1.00 -> 0.00，默认已启用自适应持续闭合直到夹紧，无需手动设固定开度）
bash examples/embodiment/run_r2_cube.sh --stage gripper

# 仅将双臂从当前姿态直接安全移动到起始位并张开双爪（不闭合）
bash examples/embodiment/run_r2_cube.sh --stage start
```

### 2. 人递魔方与单原子动作评测
```bash
# 双臂就位 -> 人工放魔方 -> 左爪自适应持续闭合直到夹紧（空夹自动重张重试）-> FoundationPose 定位
bash examples/embodiment/run_r2_cube.sh --stage handoff --save-video

# 静态视觉稳定性评测（不动臂）
bash examples/embodiment/run_r2_cube.sh --stage vision_static --vision-samples 5 --save-video

# 魔方已在左手时，追加 --already-holding 跳过重复递交：
bash examples/embodiment/run_r2_cube.sh --stage recenter      --already-holding --save-video
bash examples/embodiment/run_r2_cube.sh --stage twist_top     --already-holding --roundtrip --trials 3 --save-video
bash examples/embodiment/run_r2_cube.sh --stage twist_side    --already-holding --roundtrip --trials 3 --save-video
bash examples/embodiment/run_r2_cube.sh --stage switch_holder --already-holding --roundtrip --trials 3 --save-video
bash examples/embodiment/run_r2_cube.sh --stage reorient_y    --already-holding --save-video
bash examples/embodiment/run_r2_cube.sh --stage reorient_x    --already-holding --roundtrip --save-video
```

### 3. 桌面自主视觉拾取与完整自动还原
```bash
# 干跑规划与编译（不连真机）
bash examples/embodiment/run_r2_cube.sh --stage solve --dry-run --scramble-steps 4 --seed 42

# 桌面四阶段视觉拾取
bash examples/embodiment/run_r2_cube.sh --stage pickup --table-height 0.90 --save-video

# 从已夹住的魔方直接出发：真机端到端打乱并还原（离线逆序规划）
bash examples/embodiment/run_r2_cube.sh --stage solve \
  --already-holding --planner-mode inverse_oracle --scramble-steps 4 --seed 42 --save-video

# 从已夹住且已人工打乱的魔方直接还原（不重复执行打乱动作，--scramble-moves 指定打乱序列）
bash examples/embodiment/run_r2_cube.sh --stage solve \
  --already-holding --no-scramble --scramble-moves "R U R' U'" --planner-mode inverse_oracle --save-video

# 从已夹住的魔方直接出发：云端多模态大模型规划并闭环还原
bash examples/embodiment/run_r2_cube.sh --stage solve \
  --already-holding --planner-mode llm --stepwise \
  --api-base https://cloud.infini-ai.com/maas/v1/chat/completions \
  --api-key "$LLM_API_KEY" --model deepseek-v4.1-flash \
  --scramble-steps 4 --seed 42 --save-video
```

## 运行单元测试
```bash
PYTHONPATH=/home/robot/RLinf-r2 /home/robot/RLinf-r2-old/.venv/bin/python -m pytest tests/unit_tests/test_r2_cube_real.py -v
```

# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-23 08:15:10 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4295,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41848,
      -0.00627,
      1.15266
    ],
    "rpy_deg": [
      -10.81,
      -0.27,
      0.18
    ]
  },
  "shift_from_nominal_mm": 6.98,
  "wall_duration_s": 22.412,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261223_161431/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4295`，位置：`{'pos_m': [0.41901, -0.00556, 1.15548], 'rpy_deg': [-13.8, -0.01, -0.15]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-23 08:15:10 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 733.0,
    "median_depth_residual_mm": 1.85,
    "max_depth_residual_mm": 5.9
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4295,
      "pose_after": {
        "pos_m": [
          0.41901,
          -0.00556,
          1.15548
        ],
        "rpy_deg": [
          -13.8,
          -0.01,
          -0.15
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261223_161431/trial_01_after.png"
    }
  ]
}
```


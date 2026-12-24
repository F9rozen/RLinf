# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-23 07:35:29 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4267,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41928,
      0.00011,
      1.14235
    ],
    "rpy_deg": [
      12.38,
      -2.71,
      0.54
    ]
  },
  "shift_from_nominal_mm": 7.68,
  "wall_duration_s": 421.367,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261223_152810/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4267`，位置：`{'pos_m': [0.41902, 0.00155, 1.14843], 'rpy_deg': [-0.59, -1.46, -3.25]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-23 07:35:29 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1132.5,
    "median_depth_residual_mm": 3.4,
    "max_depth_residual_mm": 3.93
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4267,
      "pose_after": {
        "pos_m": [
          0.41902,
          0.00155,
          1.14843
        ],
        "rpy_deg": [
          -0.59,
          -1.46,
          -3.25
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261223_152810/trial_01_after.png"
    }
  ]
}
```


# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-22 08:06:29 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4271,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41971,
      -0.00259,
      1.15129
    ],
    "rpy_deg": [
      -2.79,
      2.6,
      -1.7
    ]
  },
  "shift_from_nominal_mm": 2.91,
  "wall_duration_s": 32.359,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261222_160542/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4271`，位置：`{'pos_m': [0.41952, -0.00396, 1.15081], 'rpy_deg': [0.62, -1.11, -1.13]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-22 08:06:29 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1059.5,
    "median_depth_residual_mm": 1.88,
    "max_depth_residual_mm": 1.93
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4271,
      "pose_after": {
        "pos_m": [
          0.41952,
          -0.00396,
          1.15081
        ],
        "rpy_deg": [
          0.62,
          -1.11,
          -1.13
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261222_160542/trial_01_after.png"
    }
  ]
}
```


# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-22 08:38:26 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4366,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41927,
      0.00356,
      1.14487
    ],
    "rpy_deg": [
      0.41,
      -0.15,
      0.42
    ]
  },
  "shift_from_nominal_mm": 6.29,
  "wall_duration_s": 12.851,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261222_163751/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4366`，位置：`{'pos_m': [0.41988, 0.00408, 1.14506], 'rpy_deg': [-0.9, -3.52, 1.35]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-22 08:38:26 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1034.2,
    "median_depth_residual_mm": 3.15,
    "max_depth_residual_mm": 3.19
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4366,
      "pose_after": {
        "pos_m": [
          0.41988,
          0.00408,
          1.14506
        ],
        "rpy_deg": [
          -0.9,
          -3.52,
          1.35
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261222_163751/trial_01_after.png"
    }
  ]
}
```


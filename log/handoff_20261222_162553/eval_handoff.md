# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-22 08:28:22 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4284,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41861,
      -0.00352,
      1.13636
    ],
    "rpy_deg": [
      1.16,
      -2.18,
      -1.05
    ]
  },
  "shift_from_nominal_mm": 14.15,
  "wall_duration_s": 134.463,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261222_162553/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4284`，位置：`{'pos_m': [0.41929, -0.00481, 1.13929], 'rpy_deg': [-4.77, -1.06, -0.16]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-22 08:28:22 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1222.5,
    "median_depth_residual_mm": 8.5,
    "max_depth_residual_mm": 10.82
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4284,
      "pose_after": {
        "pos_m": [
          0.41929,
          -0.00481,
          1.13929
        ],
        "rpy_deg": [
          -4.77,
          -1.06,
          -0.16
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261222_162553/trial_01_after.png"
    }
  ]
}
```


# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-23 08:41:50 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4278,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.42034,
      -0.00368,
      1.15549
    ],
    "rpy_deg": [
      -13.29,
      -0.28,
      0.66
    ]
  },
  "shift_from_nominal_mm": 6.62,
  "wall_duration_s": 11.536,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261223_164122/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4278`，位置：`{'pos_m': [0.42032, -0.00417, 1.15505], 'rpy_deg': [-13.4, 0.2, 0.85]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-23 08:41:50 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 687.4,
    "median_depth_residual_mm": 1.84,
    "max_depth_residual_mm": 8.09
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4278,
      "pose_after": {
        "pos_m": [
          0.42032,
          -0.00417,
          1.15505
        ],
        "rpy_deg": [
          -13.4,
          0.2,
          0.85
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261223_164122/trial_01_after.png"
    }
  ]
}
```


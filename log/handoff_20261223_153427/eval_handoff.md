# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-23 07:35:13 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.9805,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.42601,
      -0.05637,
      1.11449
    ],
    "rpy_deg": [
      10.54,
      2.07,
      5.89
    ]
  },
  "shift_from_nominal_mm": 66.9,
  "wall_duration_s": 31.554,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261223_153427/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.9805`，位置：`{'pos_m': [0.42007, -0.00689, 1.12486], 'rpy_deg': [10.44, 0.04, 0.14]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-23 07:35:13 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1287.4,
    "median_depth_residual_mm": 2.88,
    "max_depth_residual_mm": 4.49
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.9805,
      "pose_after": {
        "pos_m": [
          0.42007,
          -0.00689,
          1.12486
        ],
        "rpy_deg": [
          10.44,
          0.04,
          0.14
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261223_153427/trial_01_after.png"
    }
  ]
}
```


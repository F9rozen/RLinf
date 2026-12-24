# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-22 09:19:08 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.427,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41975,
      -0.00871,
      1.14162
    ],
    "rpy_deg": [
      -21.32,
      -5.21,
      2.14
    ]
  },
  "shift_from_nominal_mm": 12.09,
  "wall_duration_s": 28.881,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261222_171823/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.427`，位置：`{'pos_m': [0.42069, -0.00224, 1.13899], 'rpy_deg': [12.4, -2.98, 0.92]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-22 09:19:08 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1199.3,
    "median_depth_residual_mm": 13.89,
    "max_depth_residual_mm": 16.01
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.427,
      "pose_after": {
        "pos_m": [
          0.42069,
          -0.00224,
          1.13899
        ],
        "rpy_deg": [
          12.4,
          -2.98,
          0.92
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261222_171823/trial_01_after.png"
    }
  ]
}
```


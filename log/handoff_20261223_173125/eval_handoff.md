# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-23 09:31:57 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4306,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41824,
      0.00166,
      1.15431
    ],
    "rpy_deg": [
      -12.98,
      2.32,
      -0.81
    ]
  },
  "shift_from_nominal_mm": 4.94,
  "wall_duration_s": 14.211,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261223_173125/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4306`，位置：`{'pos_m': [0.41859, 0.00111, 1.15402], 'rpy_deg': [-12.66, 1.75, -1.15]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-23 09:31:57 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 823.0,
    "median_depth_residual_mm": 1.84,
    "max_depth_residual_mm": 2.22
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4306,
      "pose_after": {
        "pos_m": [
          0.41859,
          0.00111,
          1.15402
        ],
        "rpy_deg": [
          -12.66,
          1.75,
          -1.15
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261223_173125/trial_01_after.png"
    }
  ]
}
```


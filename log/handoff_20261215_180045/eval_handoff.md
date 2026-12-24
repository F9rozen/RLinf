# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-15 10:01:22 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.0074,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41777,
      -0.00269,
      1.14876
    ],
    "rpy_deg": [
      -10.92,
      1.04,
      -0.2
    ]
  },
  "shift_from_nominal_mm": 3.71,
  "wall_duration_s": 20.487,
  "hud_image": "/tmp/r2_cube_runs/handoff_20261215_180045/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.0074`，位置：`{'pos_m': [0.41642, -0.01391, 1.15367], 'rpy_deg': [-2.96, 2.27, -1.9]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-15 10:01:22 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 899.1,
    "median_depth_residual_mm": 3.05,
    "max_depth_residual_mm": 4.4
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.0074,
      "pose_after": {
        "pos_m": [
          0.41642,
          -0.01391,
          1.15367
        ],
        "rpy_deg": [
          -2.96,
          2.27,
          -1.9
        ]
      },
      "hud_after": "/tmp/r2_cube_runs/handoff_20261215_180045/trial_01_after.png"
    }
  ]
}
```


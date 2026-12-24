# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-15 08:42:39 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.3402,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.42127,
      -0.00974,
      1.1545
    ],
    "rpy_deg": [
      -15.91,
      2.59,
      3.99
    ]
  },
  "shift_from_nominal_mm": 10.8,
  "wall_duration_s": 30.717,
  "hud_image": "/tmp/r2_cube_runs/handoff_20261215_164153/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.3402`，位置：`{'pos_m': [0.42194, -0.00529, 1.15595], 'rpy_deg': [-18.04, 3.14, 3.47]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-15 08:42:39 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 795.4,
    "median_depth_residual_mm": 2.4,
    "max_depth_residual_mm": 2.92
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.3402,
      "pose_after": {
        "pos_m": [
          0.42194,
          -0.00529,
          1.15595
        ],
        "rpy_deg": [
          -18.04,
          3.14,
          3.47
        ]
      },
      "hud_after": "/tmp/r2_cube_runs/handoff_20261215_164153/trial_01_after.png"
    }
  ]
}
```


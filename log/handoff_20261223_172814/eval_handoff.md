# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-23 09:28:46 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4328,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41917,
      -0.00282,
      1.15367
    ],
    "rpy_deg": [
      -12.64,
      -0.14,
      -0.94
    ]
  },
  "shift_from_nominal_mm": 4.7,
  "wall_duration_s": 16.929,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261223_172814/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4328`，位置：`{'pos_m': [0.41944, -0.00314, 1.15207], 'rpy_deg': [-9.88, -1.01, -0.7]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-23 09:28:46 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 676.7,
    "median_depth_residual_mm": 1.6,
    "max_depth_residual_mm": 2.92
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4328,
      "pose_after": {
        "pos_m": [
          0.41944,
          -0.00314,
          1.15207
        ],
        "rpy_deg": [
          -9.88,
          -1.01,
          -0.7
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261223_172814/trial_01_after.png"
    }
  ]
}
```


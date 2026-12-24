# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-17 09:58:25 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4268,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41891,
      -0.00589,
      1.14517
    ],
    "rpy_deg": [
      -1.01,
      -1.22,
      0.32
    ]
  },
  "shift_from_nominal_mm": 7.69,
  "wall_duration_s": 32.513,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261217_175735/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4268`，位置：`{'pos_m': [0.41925, -0.00528, 1.14582], 'rpy_deg': [-2.16, -1.71, 0.98]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-17 09:58:25 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1059.9,
    "median_depth_residual_mm": 1.98,
    "max_depth_residual_mm": 3.97
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4268,
      "pose_after": {
        "pos_m": [
          0.41925,
          -0.00528,
          1.14582
        ],
        "rpy_deg": [
          -2.16,
          -1.71,
          0.98
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261217_175735/trial_01_after.png"
    }
  ]
}
```


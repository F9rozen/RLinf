# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-22 08:37:11 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4185,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41982,
      -0.02706,
      1.15736
    ],
    "rpy_deg": [
      5.55,
      1.96,
      6.22
    ]
  },
  "shift_from_nominal_mm": 28.04,
  "wall_duration_s": 14.636,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261222_163637/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4185`，位置：`{'pos_m': [0.4201, -0.02803, 1.15915], 'rpy_deg': [-0.74, 1.57, 2.54]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-22 08:37:11 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1046.2,
    "median_depth_residual_mm": 3.76,
    "max_depth_residual_mm": 4.18
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4185,
      "pose_after": {
        "pos_m": [
          0.4201,
          -0.02803,
          1.15915
        ],
        "rpy_deg": [
          -0.74,
          1.57,
          2.54
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261222_163637/trial_01_after.png"
    }
  ]
}
```


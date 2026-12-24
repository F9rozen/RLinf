# R2 真机原子动作评测报告：`handoff`

- **评测时间**：`2026-12-17 08:37:52 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`0.000 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.4261,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41687,
      0.00723,
      1.14305
    ],
    "rpy_deg": [
      3.14,
      -0.44,
      0.27
    ]
  },
  "shift_from_nominal_mm": 10.51,
  "wall_duration_s": 31.575,
  "hud_image": "/home/robot/RLinf-r2/log/handoff_20261217_163704/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

- 持握手：`left`，夹爪停靠开合度：`0.4261`，位置：`{'pos_m': [0.41451, 0.00649, 1.1452], 'rpy_deg': [2.23, 3.67, 1.0]}`

## 三、完整汇总指标 (JSON)

```json
{
  "action": "handoff",
  "timestamp_utc": "2026-12-17 08:37:52 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.0,
  "perception_metrics": {
    "num_queries": 2,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1157.0,
    "median_depth_residual_mm": 4.97,
    "max_depth_residual_mm": 17.9
  },
  "trials": [
    {
      "trial": 1,
      "action": "handoff",
      "success": true,
      "holder_after": "left",
      "grip_opening": 0.4261,
      "pose_after": {
        "pos_m": [
          0.41451,
          0.00649,
          1.1452
        ],
        "rpy_deg": [
          2.23,
          3.67,
          1.0
        ]
      },
      "hud_after": "/home/robot/RLinf-r2/log/handoff_20261217_163704/trial_01_after.png"
    }
  ]
}
```


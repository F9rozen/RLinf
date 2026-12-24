# R2 真机原子动作评测报告：`twist_top`

- **评测时间**：`2026-12-22 08:09:25 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`36.046 s`

## 二、逐次评测明细

| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `twist_top(-1), twist_top(+1)` | `PASS` | `left -> left` | `36.05` | `51` | `6` | `0.417` | `4.5 -> 2.63` | `ok` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "twist_top",
  "timestamp_utc": "2026-12-22 08:09:25 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 36.046,
  "perception_metrics": {
    "num_queries": 7,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 740.8,
    "median_depth_residual_mm": 1.81,
    "max_depth_residual_mm": 10.46
  },
  "trials": [
    {
      "trial": 1,
      "action": "twist_top",
      "sub_ops": [
        "twist_top(-1)",
        "twist_top(+1)"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "top",
      "park_after": "top",
      "wall_duration_s": 36.046,
      "control_steps": 51,
      "vision_queries": 6,
      "last_grip_opening": 0.4175,
      "pose_before": {
        "pos_m": [
          0.41961,
          -0.00444,
          1.14943
        ],
        "rpy_deg": [
          -0.95,
          0.63,
          -1.94
        ]
      },
      "pose_after": {
        "pos_m": [
          0.41984,
          0.00078,
          1.1525
        ],
        "rpy_deg": [
          2.32,
          1.81,
          -1.13
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 6.066,
        "delta_rot_deg": 3.555
      },
      "dist_to_nominal_before_mm": 4.5,
      "dist_to_nominal_after_mm": 2.63,
      "cube_solved_flag": true,
      "hud_before": "/home/robot/RLinf-r2/log/twist_top_20261222_160831/trial_01_before.png",
      "hud_after": "/home/robot/RLinf-r2/log/twist_top_20261222_160831/trial_01_after.png"
    }
  ]
}
```


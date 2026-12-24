# R2 真机原子动作评测报告：`twist_side`

- **评测时间**：`2026-12-15 08:27:30 UTC`
- **成功率**：**`0/1 (0.0%)`**
- **单次平均耗时**：`55.366 s`

## 二、逐次评测明细

| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `twist_side(-1), twist_side(+1)` | `FAIL` | `left -> left` | `55.37` | `31` | `6` | `0.421` | `7.66 -> 143.55` | `The right arm has no IK branch that tracks any symmetric twist arc (tried -90..0, 90..180, 0..90, 180..270 deg).` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "twist_side",
  "timestamp_utc": "2026-12-15 08:27:30 UTC",
  "trials_run": 1,
  "trials_succeeded": 0,
  "success_rate": 0.0,
  "mean_wall_duration_s": 55.366,
  "perception_metrics": {
    "num_queries": 7,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 643.1,
    "median_depth_residual_mm": 2.44,
    "max_depth_residual_mm": 6.58
  },
  "trials": [
    {
      "trial": 1,
      "action": "twist_side",
      "sub_ops": [
        "twist_side(-1)",
        "twist_side(+1)"
      ],
      "success": false,
      "error": "The right arm has no IK branch that tracks any symmetric twist arc (tried -90..0, 90..180, 0..90, 180..270 deg).",
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "top",
      "park_after": "side",
      "wall_duration_s": 55.366,
      "control_steps": 31,
      "vision_queries": 6,
      "last_grip_opening": 0.421,
      "pose_before": {
        "pos_m": [
          0.41987,
          -0.00734,
          1.15218
        ],
        "rpy_deg": [
          -12.66,
          -0.81,
          1.03
        ]
      },
      "pose_after": {
        "pos_m": [
          0.49132,
          -0.09722,
          1.2279
        ],
        "rpy_deg": [
          7.38,
          11.95,
          1.03
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 137.538,
        "delta_rot_deg": 23.721
      },
      "dist_to_nominal_before_mm": 7.66,
      "dist_to_nominal_after_mm": 143.55,
      "cube_solved_flag": false,
      "hud_before": "/tmp/r2_cube_runs/twist_side_20261215_162616/trial_01_before.png",
      "hud_after": "/tmp/r2_cube_runs/twist_side_20261215_162616/trial_01_after.png"
    }
  ]
}
```


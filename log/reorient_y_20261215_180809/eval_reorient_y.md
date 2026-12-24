# R2 真机原子动作评测报告：`reorient_y`

- **评测时间**：`2026-12-15 10:09:13 UTC`
- **成功率**：**`1/1 (100.0%)`**
- **单次平均耗时**：`41.965 s`

## 二、逐次评测明细

| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `reorient_handoff('y', +1)` | `PASS` | `left -> right` | `41.97` | `31` | `5` | `0.458` | `2.81 -> 0.66` | `ok` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "reorient_y",
  "timestamp_utc": "2026-12-15 10:09:13 UTC",
  "trials_run": 1,
  "trials_succeeded": 1,
  "success_rate": 1.0,
  "mean_wall_duration_s": 41.965,
  "perception_metrics": {
    "num_queries": 6,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 605.2,
    "median_depth_residual_mm": 2.23,
    "max_depth_residual_mm": 3.4
  },
  "trials": [
    {
      "trial": 1,
      "action": "reorient_y",
      "sub_ops": [
        "reorient_handoff('y', +1)"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "right",
      "park_before": "top",
      "park_after": "top",
      "wall_duration_s": 41.965,
      "control_steps": 31,
      "vision_queries": 5,
      "last_grip_opening": 0.4575,
      "pose_before": {
        "pos_m": [
          0.41896,
          0.0026,
          1.14978
        ],
        "rpy_deg": [
          -12.24,
          5.32,
          9.95
        ]
      },
      "pose_after": {
        "pos_m": [
          0.42065,
          2e-05,
          1.15013
        ],
        "rpy_deg": [
          1.78,
          -1.78,
          1.86
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 3.101,
        "delta_rot_deg": 17.856
      },
      "dist_to_nominal_before_mm": 2.81,
      "dist_to_nominal_after_mm": 0.66,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/reorient_y_20261215_180809/trial_01_before.png",
      "hud_after": "/tmp/r2_cube_runs/reorient_y_20261215_180809/trial_01_after.png"
    }
  ]
}
```


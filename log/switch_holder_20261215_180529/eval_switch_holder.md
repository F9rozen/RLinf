# R2 真机原子动作评测报告：`switch_holder`

- **评测时间**：`2026-12-15 10:07:39 UTC`
- **成功率**：**`3/3 (100.0%)`**
- **单次平均耗时**：`35.711 s`

## 二、逐次评测明细

| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `switch_holder(), switch_holder()` | `PASS` | `left -> left` | `43.23` | `37` | `8` | `0.008` | `1.52 -> 4.1` | `ok` |
| 2 | `switch_holder(), switch_holder()` | `PASS` | `left -> left` | `31.94` | `36` | `8` | `0.011` | `3.02 -> 1.43` | `ok` |
| 3 | `switch_holder(), switch_holder()` | `PASS` | `left -> left` | `31.97` | `36` | `8` | `0.015` | `2.12 -> 2.97` | `ok` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "switch_holder",
  "timestamp_utc": "2026-12-15 10:07:39 UTC",
  "trials_run": 3,
  "trials_succeeded": 3,
  "success_rate": 1.0,
  "mean_wall_duration_s": 35.711,
  "perception_metrics": {
    "num_queries": 25,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 531.6,
    "median_depth_residual_mm": 2.54,
    "max_depth_residual_mm": 4.81
  },
  "trials": [
    {
      "trial": 1,
      "action": "switch_holder",
      "sub_ops": [
        "switch_holder()",
        "switch_holder()"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "top",
      "park_after": "side",
      "wall_duration_s": 43.227,
      "control_steps": 37,
      "vision_queries": 8,
      "last_grip_opening": 0.0079,
      "pose_before": {
        "pos_m": [
          0.41993,
          0.00048,
          1.14856
        ],
        "rpy_deg": [
          -19.35,
          2.75,
          1.4
        ]
      },
      "pose_after": {
        "pos_m": [
          0.4213,
          -0.00185,
          1.15341
        ],
        "rpy_deg": [
          -14.38,
          0.27,
          4.03
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 5.557,
        "delta_rot_deg": 6.091
      },
      "dist_to_nominal_before_mm": 1.52,
      "dist_to_nominal_after_mm": 4.1,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/switch_holder_20261215_180529/trial_01_before.png",
      "hud_after": "/tmp/r2_cube_runs/switch_holder_20261215_180529/trial_01_after.png"
    },
    {
      "trial": 2,
      "action": "switch_holder",
      "sub_ops": [
        "switch_holder()",
        "switch_holder()"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "side",
      "park_after": "side",
      "wall_duration_s": 31.938,
      "control_steps": 36,
      "vision_queries": 8,
      "last_grip_opening": 0.0109,
      "pose_before": {
        "pos_m": [
          0.42157,
          -0.00122,
          1.15228
        ],
        "rpy_deg": [
          -15.7,
          0.13,
          4.61
        ]
      },
      "pose_after": {
        "pos_m": [
          0.42063,
          0.00124,
          1.15035
        ],
        "rpy_deg": [
          -12.53,
          1.19,
          6.06
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 3.26,
        "delta_rot_deg": 3.625
      },
      "dist_to_nominal_before_mm": 3.02,
      "dist_to_nominal_after_mm": 1.43,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/switch_holder_20261215_180529/trial_02_before.png",
      "hud_after": "/tmp/r2_cube_runs/switch_holder_20261215_180529/trial_02_after.png"
    },
    {
      "trial": 3,
      "action": "switch_holder",
      "sub_ops": [
        "switch_holder()",
        "switch_holder()"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "side",
      "park_after": "side",
      "wall_duration_s": 31.968,
      "control_steps": 36,
      "vision_queries": 8,
      "last_grip_opening": 0.0146,
      "pose_before": {
        "pos_m": [
          0.42067,
          0.00177,
          1.14905
        ],
        "rpy_deg": [
          -16.71,
          1.29,
          5.79
        ]
      },
      "pose_after": {
        "pos_m": [
          0.42012,
          0.00255,
          1.14848
        ],
        "rpy_deg": [
          -13.82,
          5.85,
          9.76
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 1.11,
        "delta_rot_deg": 6.596
      },
      "dist_to_nominal_before_mm": 2.12,
      "dist_to_nominal_after_mm": 2.97,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/switch_holder_20261215_180529/trial_03_before.png",
      "hud_after": "/tmp/r2_cube_runs/switch_holder_20261215_180529/trial_03_after.png"
    }
  ]
}
```


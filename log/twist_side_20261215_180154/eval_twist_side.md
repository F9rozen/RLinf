# R2 真机原子动作评测报告：`twist_side`

- **评测时间**：`2026-12-15 10:05:16 UTC`
- **成功率**：**`3/3 (100.0%)`**
- **单次平均耗时**：`58.624 s`

## 二、逐次评测明细

| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `twist_side(-1), twist_side(+1)` | `PASS` | `left -> left` | `62.95` | `57` | `8` | `0.419` | `8.86 -> 2.79` | `ok` |
| 2 | `twist_side(-1), twist_side(+1)` | `PASS` | `left -> left` | `56.53` | `57` | `8` | `0.418` | `2.38 -> 3.29` | `ok` |
| 3 | `twist_side(-1), twist_side(+1)` | `PASS` | `left -> left` | `56.39` | `57` | `8` | `0.419` | `3.51 -> 0.74` | `ok` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "twist_side",
  "timestamp_utc": "2026-12-15 10:05:16 UTC",
  "trials_run": 3,
  "trials_succeeded": 3,
  "success_rate": 1.0,
  "mean_wall_duration_s": 58.624,
  "perception_metrics": {
    "num_queries": 25,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 418.1,
    "median_depth_residual_mm": 2.62,
    "max_depth_residual_mm": 6.15
  },
  "trials": [
    {
      "trial": 1,
      "action": "twist_side",
      "sub_ops": [
        "twist_side(-1)",
        "twist_side(+1)"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "top",
      "park_after": "side",
      "wall_duration_s": 62.955,
      "control_steps": 57,
      "vision_queries": 8,
      "last_grip_opening": 0.4194,
      "pose_before": {
        "pos_m": [
          0.41775,
          -0.00852,
          1.15096
        ],
        "rpy_deg": [
          -10.16,
          0.87,
          -0.5
        ]
      },
      "pose_after": {
        "pos_m": [
          0.41753,
          0.00122,
          1.14956
        ],
        "rpy_deg": [
          -17.29,
          1.43,
          3.0
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 9.839,
        "delta_rot_deg": 8.021
      },
      "dist_to_nominal_before_mm": 8.86,
      "dist_to_nominal_after_mm": 2.79,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/twist_side_20261215_180154/trial_01_before.png",
      "hud_after": "/tmp/r2_cube_runs/twist_side_20261215_180154/trial_01_after.png"
    },
    {
      "trial": 2,
      "action": "twist_side",
      "sub_ops": [
        "twist_side(-1)",
        "twist_side(+1)"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "side",
      "park_after": "side",
      "wall_duration_s": 56.529,
      "control_steps": 57,
      "vision_queries": 8,
      "last_grip_opening": 0.4185,
      "pose_before": {
        "pos_m": [
          0.41816,
          0.00141,
          1.14946
        ],
        "rpy_deg": [
          -18.58,
          3.0,
          2.36
        ]
      },
      "pose_after": {
        "pos_m": [
          0.41842,
          -0.00195,
          1.15213
        ],
        "rpy_deg": [
          -20.79,
          3.84,
          1.05
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 4.3,
        "delta_rot_deg": 2.637
      },
      "dist_to_nominal_before_mm": 2.38,
      "dist_to_nominal_after_mm": 3.29,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/twist_side_20261215_180154/trial_02_before.png",
      "hud_after": "/tmp/r2_cube_runs/twist_side_20261215_180154/trial_02_after.png"
    },
    {
      "trial": 3,
      "action": "twist_side",
      "sub_ops": [
        "twist_side(-1)",
        "twist_side(+1)"
      ],
      "success": true,
      "error": null,
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "side",
      "park_after": "side",
      "wall_duration_s": 56.387,
      "control_steps": 57,
      "vision_queries": 8,
      "last_grip_opening": 0.4193,
      "pose_before": {
        "pos_m": [
          0.41962,
          -0.00303,
          1.15173
        ],
        "rpy_deg": [
          -18.72,
          1.97,
          2.25
        ]
      },
      "pose_after": {
        "pos_m": [
          0.42022,
          -0.00068,
          1.14982
        ],
        "rpy_deg": [
          -20.53,
          1.97,
          2.35
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 3.088,
        "delta_rot_deg": 1.814
      },
      "dist_to_nominal_before_mm": 3.51,
      "dist_to_nominal_after_mm": 0.74,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/twist_side_20261215_180154/trial_03_before.png",
      "hud_after": "/tmp/r2_cube_runs/twist_side_20261215_180154/trial_03_after.png"
    }
  ]
}
```


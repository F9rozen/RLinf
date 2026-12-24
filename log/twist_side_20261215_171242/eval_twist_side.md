# R2 真机原子动作评测报告：`twist_side`

- **评测时间**：`2026-12-15 09:14:51 UTC`
- **成功率**：**`1/2 (50.0%)`**
- **单次平均耗时**：`44.956 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.0062,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41549,
      0.0027,
      1.14518
    ],
    "rpy_deg": [
      -1.11,
      -0.98,
      0.54
    ]
  },
  "shift_from_nominal_mm": 7.13,
  "wall_duration_s": 20.352,
  "hud_image": "/tmp/r2_cube_runs/twist_side_20261215_171242/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `twist_side(-1), twist_side(+1)` | `PASS` | `left -> left` | `72.88` | `59` | `8` | `0.004` | `10.35 -> 160.66` | `ok` |
| 2 | `twist_side(-1)` | `FAIL` | `left -> left` | `17.03` | `3` | `3` | `0.006` | `143.85 -> 156.46` | `The right arm has no IK branch that tracks any symmetric twist arc (tried 0..-90, 180..90, 90..0, -90..-180 deg).` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "twist_side",
  "timestamp_utc": "2026-12-15 09:14:51 UTC",
  "trials_run": 2,
  "trials_succeeded": 1,
  "success_rate": 0.5,
  "mean_wall_duration_s": 44.956,
  "perception_metrics": {
    "num_queries": 12,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1012.9,
    "median_depth_residual_mm": 3.62,
    "max_depth_residual_mm": 7.59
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
      "wall_duration_s": 72.879,
      "control_steps": 59,
      "vision_queries": 8,
      "last_grip_opening": 0.0043,
      "pose_before": {
        "pos_m": [
          0.41755,
          0.0046,
          1.14106
        ],
        "rpy_deg": [
          7.09,
          -0.77,
          1.51
        ]
      },
      "pose_after": {
        "pos_m": [
          0.49871,
          -0.0975,
          1.25054
        ],
        "rpy_deg": [
          -42.88,
          1.91,
          4.18
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 170.29,
        "delta_rot_deg": 50.136
      },
      "dist_to_nominal_before_mm": 10.35,
      "dist_to_nominal_after_mm": 160.66,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/twist_side_20261215_171242/trial_01_before.png",
      "hud_after": "/tmp/r2_cube_runs/twist_side_20261215_171242/trial_01_after.png"
    },
    {
      "trial": 2,
      "action": "twist_side",
      "sub_ops": [
        "twist_side(-1)"
      ],
      "success": false,
      "error": "The right arm has no IK branch that tracks any symmetric twist arc (tried 0..-90, 180..90, 90..0, -90..-180 deg).",
      "holder_before": "left",
      "holder_after": "left",
      "park_before": "side",
      "park_after": "side",
      "wall_duration_s": 17.033,
      "control_steps": 3,
      "vision_queries": 3,
      "last_grip_opening": 0.0061,
      "pose_before": {
        "pos_m": [
          0.4972,
          -0.08002,
          1.24127
        ],
        "rpy_deg": [
          -49.95,
          -9.04,
          0.81
        ]
      },
      "pose_after": {
        "pos_m": [
          0.49869,
          -0.08695,
          1.25357
        ],
        "rpy_deg": [
          -42.95,
          10.09,
          -0.54
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 14.193,
        "delta_rot_deg": 20.415
      },
      "dist_to_nominal_before_mm": 143.85,
      "dist_to_nominal_after_mm": 156.46,
      "cube_solved_flag": true,
      "hud_before": "/tmp/r2_cube_runs/twist_side_20261215_171242/trial_02_before.png",
      "hud_after": "/tmp/r2_cube_runs/twist_side_20261215_171242/trial_02_after.png"
    }
  ]
}
```


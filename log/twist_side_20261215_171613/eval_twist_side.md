# R2 真机原子动作评测报告：`twist_side`

- **评测时间**：`2026-12-15 09:17:53 UTC`
- **成功率**：**`0/1 (0.0%)`**
- **单次平均耗时**：`56.117 s`

## 一、人递魔方初始交接记录

```json
{
  "holder": "left",
  "grip_opening": 0.0062,
  "pose_source": "foundationpose",
  "in_hand_pose": {
    "pos_m": [
      0.41635,
      -0.00404,
      1.14945
    ],
    "rpy_deg": [
      -0.22,
      1.31,
      -0.78
    ]
  },
  "shift_from_nominal_mm": 5.48,
  "wall_duration_s": 27.009,
  "hud_image": "/tmp/r2_cube_runs/twist_side_20261215_171613/00_handoff_in_hand_hud.png"
}
```

## 二、逐次评测明细

| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `twist_side(-1), twist_side(+1)` | `FAIL` | `left -> left` | `56.12` | `33` | `6` | `0.006` | `4.79 -> 138.84` | `The right arm has no IK branch that tracks any symmetric twist arc (tried -90..0, 90..180, 0..90, 180..270 deg).` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "twist_side",
  "timestamp_utc": "2026-12-15 09:17:53 UTC",
  "trials_run": 1,
  "trials_succeeded": 0,
  "success_rate": 0.0,
  "mean_wall_duration_s": 56.117,
  "perception_metrics": {
    "num_queries": 7,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 1030.4,
    "median_depth_residual_mm": 2.9,
    "max_depth_residual_mm": 3.46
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
      "wall_duration_s": 56.117,
      "control_steps": 33,
      "vision_queries": 6,
      "last_grip_opening": 0.0062,
      "pose_before": {
        "pos_m": [
          0.41624,
          -0.00212,
          1.14793
        ],
        "rpy_deg": [
          0.83,
          0.02,
          -1.16
        ]
      },
      "pose_after": {
        "pos_m": [
          0.48656,
          -0.08966,
          1.23251
        ],
        "rpy_deg": [
          -22.36,
          37.58,
          8.68
        ]
      },
      "pose_delta": {
        "delta_pos_mm": 140.578,
        "delta_rot_deg": 46.592
      },
      "dist_to_nominal_before_mm": 4.79,
      "dist_to_nominal_after_mm": 138.84,
      "cube_solved_flag": false,
      "hud_before": "/tmp/r2_cube_runs/twist_side_20261215_171613/trial_01_before.png",
      "hud_after": "/tmp/r2_cube_runs/twist_side_20261215_171613/trial_01_after.png"
    }
  ]
}
```


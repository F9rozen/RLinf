# R2 真机原子动作评测报告：`vision_static`

- **评测时间**：`2026-12-15 09:35:15 UTC`
- **成功率**：**`3/3 (100.0%)`**
- **单次平均耗时**：`0.703 s`

## 二、逐次评测明细

| 序号 | 激活相机 | 估计位置 `[x, y, z]` (m) | 姿态 RPY (deg) | 耗时 (ms) |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `head_camera, left_wrist_camera` | `[0.4412, 0.02044, 1.13415]` | `[-26.29, 0.15, 3.33]` | `1101.7` |
| 2 | `left_wrist_camera` | `[0.44058, 0.0193, 1.13311]` | `[-23.06, -0.87, -2.98]` | `589.9` |
| 3 | `head_camera, left_wrist_camera` | `[0.44088, 0.01676, 1.13261]` | `[-19.73, -0.32, 4.21]` | `418.2` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "vision_static",
  "timestamp_utc": "2026-12-15 09:35:15 UTC",
  "trials_run": 3,
  "trials_succeeded": 3,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.703,
  "perception_metrics": {
    "num_queries": 3,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 703.1,
    "median_depth_residual_mm": 3.5,
    "max_depth_residual_mm": 16.9
  },
  "trials": [
    {
      "trial": 1,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 1.102,
      "active_cameras": [
        "head_camera",
        "left_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.4412,
          0.02044,
          1.13415
        ],
        "rpy_deg": [
          -26.29,
          0.15,
          3.33
        ]
      },
      "latency_ms": 1101.7,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "register",
          "mask_pixels": 2809,
          "depth_residual_mm": 16.9,
          "range_m": 0.575,
          "weight": 0.06
        },
        {
          "camera": "left_wrist_camera",
          "mode": "register",
          "mask_pixels": 53741,
          "depth_residual_mm": 2.72,
          "range_m": 0.142,
          "weight": 22.79
        }
      ],
      "hud_after": "/tmp/r2_cube_runs/vision_side_park_fix_check2/vision_sample_01.png"
    },
    {
      "trial": 2,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 0.59,
      "active_cameras": [
        "left_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.44058,
          0.0193,
          1.13311
        ],
        "rpy_deg": [
          -23.06,
          -0.87,
          -2.98
        ]
      },
      "latency_ms": 589.9,
      "per_camera": [
        {
          "camera": "left_wrist_camera",
          "mode": "register",
          "mask_pixels": 57856,
          "depth_residual_mm": 2.36,
          "range_m": 0.143,
          "weight": 25.79
        }
      ],
      "hud_after": null
    },
    {
      "trial": 3,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 0.418,
      "active_cameras": [
        "head_camera",
        "left_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.44088,
          0.01676,
          1.13261
        ],
        "rpy_deg": [
          -19.73,
          -0.32,
          4.21
        ]
      },
      "latency_ms": 418.2,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "register",
          "mask_pixels": 2820,
          "depth_residual_mm": 14.68,
          "range_m": 0.573,
          "weight": 0.09
        },
        {
          "camera": "left_wrist_camera",
          "mode": "track",
          "mask_pixels": 57888,
          "depth_residual_mm": 3.5,
          "range_m": 0.146,
          "weight": 15.92
        }
      ],
      "hud_after": "/tmp/r2_cube_runs/vision_side_park_fix_check2/vision_sample_03.png"
    }
  ],
  "vision_stability": {
    "samples": 3,
    "mean_pos_m": [
      0.44089,
      0.01884,
      1.13329
    ],
    "pos_jitter_std_mm": 0.688,
    "pos_jitter_max_mm": 2.184,
    "rot_jitter_max_deg": 7.144,
    "mean_latency_ms": 703.3,
    "median_depth_residual_mm": 3.5
  }
}
```


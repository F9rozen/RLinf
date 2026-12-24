# R2 真机原子动作评测报告：`vision_static`

- **评测时间**：`2026-12-15 09:27:42 UTC`
- **成功率**：**`3/3 (100.0%)`**
- **单次平均耗时**：`0.655 s`

## 二、逐次评测明细

| 序号 | 激活相机 | 估计位置 `[x, y, z]` (m) | 姿态 RPY (deg) | 耗时 (ms) |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `left_wrist_camera` | `[0.43974, 0.02106, 1.13495]` | `[-27.27, 2.21, -1.27]` | `1120.7` |
| 2 | `head_camera, left_wrist_camera` | `[0.43959, 0.0165, 1.13416]` | `[-19.77, -0.06, 2.34]` | `427.1` |
| 3 | `head_camera, left_wrist_camera` | `[0.4408, 0.01921, 1.13315]` | `[-19.45, -0.41, 3.15]` | `417.7` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "vision_static",
  "timestamp_utc": "2026-12-15 09:27:42 UTC",
  "trials_run": 3,
  "trials_succeeded": 3,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.655,
  "perception_metrics": {
    "num_queries": 3,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 655.0,
    "median_depth_residual_mm": 3.09,
    "max_depth_residual_mm": 14.88
  },
  "trials": [
    {
      "trial": 1,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 1.121,
      "active_cameras": [
        "left_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.43974,
          0.02106,
          1.13495
        ],
        "rpy_deg": [
          -27.27,
          2.21,
          -1.27
        ]
      },
      "latency_ms": 1120.7,
      "per_camera": [
        {
          "camera": "left_wrist_camera",
          "mode": "register",
          "mask_pixels": 53039,
          "depth_residual_mm": 3.09,
          "range_m": 0.141,
          "weight": 19.97
        }
      ],
      "hud_after": "/tmp/r2_cube_runs/vision_side_park_fix_check/vision_sample_01.png"
    },
    {
      "trial": 2,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 0.427,
      "active_cameras": [
        "head_camera",
        "left_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.43959,
          0.0165,
          1.13416
        ],
        "rpy_deg": [
          -19.77,
          -0.06,
          2.34
        ]
      },
      "latency_ms": 427.1,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "register",
          "mask_pixels": 2141,
          "depth_residual_mm": 14.76,
          "range_m": 0.575,
          "weight": 0.08
        },
        {
          "camera": "left_wrist_camera",
          "mode": "track",
          "mask_pixels": 52952,
          "depth_residual_mm": 1.82,
          "range_m": 0.145,
          "weight": 31.14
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
          0.4408,
          0.01921,
          1.13315
        ],
        "rpy_deg": [
          -19.45,
          -0.41,
          3.15
        ]
      },
      "latency_ms": 417.7,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "register",
          "mask_pixels": 2122,
          "depth_residual_mm": 14.88,
          "range_m": 0.574,
          "weight": 0.08
        },
        {
          "camera": "left_wrist_camera",
          "mode": "track",
          "mask_pixels": 54149,
          "depth_residual_mm": 1.61,
          "range_m": 0.143,
          "weight": 34.46
        }
      ],
      "hud_after": "/tmp/r2_cube_runs/vision_side_park_fix_check/vision_sample_03.png"
    }
  ],
  "vision_stability": {
    "samples": 3,
    "mean_pos_m": [
      0.44004,
      0.01892,
      1.13409
    ],
    "pos_jitter_std_mm": 0.549,
    "pos_jitter_max_mm": 2.467,
    "rot_jitter_max_deg": 9.303,
    "mean_latency_ms": 655.2,
    "median_depth_residual_mm": 3.09
  }
}
```


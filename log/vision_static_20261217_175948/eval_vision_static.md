# R2 真机原子动作评测报告：`vision_static`

- **评测时间**：`2026-12-17 10:00:14 UTC`
- **成功率**：**`5/5 (100.0%)`**
- **单次平均耗时**：`2.048 s`

## 二、逐次评测明细

| 序号 | 激活相机 | 估计位置 `[x, y, z]` (m) | 姿态 RPY (deg) | 耗时 (ms) |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `right_wrist_camera` | `[0.41903, -0.00516, 1.14626]` | `[0.15, -1.0, 1.75]` | `5877.8` |
| 2 | `right_wrist_camera` | `[0.41979, -0.00571, 1.14449]` | `[-0.62, -1.78, 0.14]` | `1084.3` |
| 3 | `right_wrist_camera` | `[0.41957, -0.00604, 1.14511]` | `[-0.41, -1.14, 0.04]` | `1097.9` |
| 4 | `right_wrist_camera` | `[0.41985, -0.00547, 1.14502]` | `[-0.68, -1.38, 0.33]` | `1103.3` |
| 5 | `right_wrist_camera` | `[0.41961, -0.00567, 1.14585]` | `[-0.44, -1.74, 0.49]` | `1074.9` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "vision_static",
  "timestamp_utc": "2026-12-17 10:00:14 UTC",
  "trials_run": 5,
  "trials_succeeded": 5,
  "success_rate": 1.0,
  "mean_wall_duration_s": 2.048,
  "perception_metrics": {
    "num_queries": 5,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 2047.4,
    "median_depth_residual_mm": 1.89,
    "max_depth_residual_mm": 2.93
  },
  "trials": [
    {
      "trial": 1,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 5.878,
      "active_cameras": [
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41903,
          -0.00516,
          1.14626
        ],
        "rpy_deg": [
          0.15,
          -1.0,
          1.75
        ]
      },
      "fk_err_mm": 5.323,
      "inter_camera_spread_mm": 0.0,
      "latency_ms": 5877.8,
      "per_camera": [
        {
          "camera": "right_wrist_camera",
          "mode": "register",
          "mask_pixels": 11902,
          "depth_residual_mm": 1.77,
          "range_m": 0.243,
          "weight": 11.25,
          "pos_m": [
            0.41903,
            -0.00516,
            1.14626
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_175948/vision_sample_01.png"
    },
    {
      "trial": 2,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 1.084,
      "active_cameras": [
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41979,
          -0.00571,
          1.14449
        ],
        "rpy_deg": [
          -0.62,
          -1.78,
          0.14
        ]
      },
      "fk_err_mm": 6.885,
      "inter_camera_spread_mm": 0.0,
      "latency_ms": 1084.3,
      "per_camera": [
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 12254,
          "depth_residual_mm": 2.93,
          "range_m": 0.245,
          "weight": 7.02,
          "pos_m": [
            0.41979,
            -0.00571,
            1.14449
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_175948/vision_sample_02.png"
    },
    {
      "trial": 3,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 1.098,
      "active_cameras": [
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41957,
          -0.00604,
          1.14511
        ],
        "rpy_deg": [
          -0.41,
          -1.14,
          0.04
        ]
      },
      "fk_err_mm": 6.664,
      "inter_camera_spread_mm": 0.0,
      "latency_ms": 1097.9,
      "per_camera": [
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 12145,
          "depth_residual_mm": 1.89,
          "range_m": 0.245,
          "weight": 10.64,
          "pos_m": [
            0.41957,
            -0.00604,
            1.14511
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_175948/vision_sample_03.png"
    },
    {
      "trial": 4,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 1.103,
      "active_cameras": [
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41985,
          -0.00547,
          1.14502
        ],
        "rpy_deg": [
          -0.68,
          -1.38,
          0.33
        ]
      },
      "fk_err_mm": 6.324,
      "inter_camera_spread_mm": 0.0,
      "latency_ms": 1103.3,
      "per_camera": [
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 12056,
          "depth_residual_mm": 2.49,
          "range_m": 0.245,
          "weight": 8.39,
          "pos_m": [
            0.41985,
            -0.00547,
            1.14502
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_175948/vision_sample_04.png"
    },
    {
      "trial": 5,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 1.075,
      "active_cameras": [
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41961,
          -0.00567,
          1.14585
        ],
        "rpy_deg": [
          -0.44,
          -1.74,
          0.49
        ]
      },
      "fk_err_mm": 5.885,
      "inter_camera_spread_mm": 0.0,
      "latency_ms": 1074.9,
      "per_camera": [
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 12139,
          "depth_residual_mm": 1.59,
          "range_m": 0.244,
          "weight": 11.99,
          "pos_m": [
            0.41961,
            -0.00567,
            1.14585
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_175948/vision_sample_05.png"
    }
  ],
  "vision_stability": {
    "samples": 5,
    "holder": "left",
    "holder_fk_center_m": [
      0.42015,
      -0.00136,
      1.14982
    ],
    "nominal_center_m": [
      0.42,
      0.0,
      1.15
    ],
    "mean_pos_m": [
      0.41957,
      -0.00561,
      1.14534
    ],
    "fk_vs_vision_delta_mm": [
      -0.58,
      -4.25,
      -4.48
    ],
    "fk_vs_vision_norm_mm": 6.2,
    "nominal_vs_vision_norm_mm": 7.3,
    "mean_inter_camera_spread_mm": 0.0,
    "pos_jitter_std_mm": 0.275,
    "pos_jitter_max_mm": 1.152,
    "rot_jitter_max_deg": 1.962,
    "mean_latency_ms": 2047.6,
    "median_depth_residual_mm": 1.89,
    "latest_hud_jpg": "/home/robot/RLinf-r2/log/vision_static_20261217_175948/vision_hud.jpg"
  }
}
```


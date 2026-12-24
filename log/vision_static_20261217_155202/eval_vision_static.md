# R2 真机原子动作评测报告：`vision_static`

- **评测时间**：`2026-12-17 07:52:22 UTC`
- **成功率**：**`5/5 (100.0%)`**
- **单次平均耗时**：`0.898 s`
- **2×2 6D 视觉录像**：`/home/robot/RLinf-r2/log/vision_static_20261217_155202/eval_vision_static_hud.mp4`

## 二、逐次评测明细

| 序号 | 激活相机 | 估计位置 `[x, y, z]` (m) | 姿态 RPY (deg) | 耗时 (ms) |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `head_camera, right_wrist_camera` | `[0.41852, -0.00146, 1.14823]` | `[1.72, -2.06, -0.54]` | `1446.2` |
| 2 | `head_camera, right_wrist_camera` | `[0.41806, -0.00084, 1.1482]` | `[2.56, -2.16, -1.21]` | `699.1` |
| 3 | `head_camera, right_wrist_camera` | `[0.41811, -0.00156, 1.14859]` | `[0.47, -2.03, -0.96]` | `851.2` |
| 4 | `head_camera, right_wrist_camera` | `[0.41832, -0.00093, 1.1484]` | `[1.53, -2.04, -0.8]` | `830.4` |
| 5 | `head_camera, right_wrist_camera` | `[0.41804, -0.00133, 1.14819]` | `[1.38, -1.99, -1.01]` | `664.0` |

## 三、完整汇总指标 (JSON)

```json
{
  "action": "vision_static",
  "timestamp_utc": "2026-12-17 07:52:22 UTC",
  "trials_run": 5,
  "trials_succeeded": 5,
  "success_rate": 1.0,
  "mean_wall_duration_s": 0.898,
  "perception_metrics": {
    "num_queries": 5,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 885.4,
    "median_depth_residual_mm": 1.96,
    "max_depth_residual_mm": 7.16
  },
  "trials": [
    {
      "trial": 1,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 1.446,
      "active_cameras": [
        "head_camera",
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41852,
          -0.00146,
          1.14823
        ],
        "rpy_deg": [
          1.72,
          -2.06,
          -0.54
        ]
      },
      "fk_err_mm": 2.385,
      "inter_camera_spread_mm": 8.325,
      "latency_ms": 1446.2,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "register",
          "mask_pixels": 241,
          "depth_residual_mm": 4.98,
          "range_m": 0.539,
          "weight": 0.28,
          "pos_m": [
            0.41249,
            -0.00099,
            1.14279
          ]
        },
        {
          "camera": "right_wrist_camera",
          "mode": "register",
          "mask_pixels": 13876,
          "depth_residual_mm": 1.79,
          "range_m": 0.24,
          "weight": 11.54,
          "pos_m": [
            0.41866,
            -0.00147,
            1.14836
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_155202/vision_sample_01.png"
    },
    {
      "trial": 2,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 0.699,
      "active_cameras": [
        "head_camera",
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41806,
          -0.00084,
          1.1482
        ],
        "rpy_deg": [
          2.56,
          -2.16,
          -1.21
        ]
      },
      "fk_err_mm": 2.816,
      "inter_camera_spread_mm": 3.074,
      "latency_ms": 699.1,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "track",
          "mask_pixels": 236,
          "depth_residual_mm": 1.59,
          "range_m": 0.535,
          "weight": 0.99,
          "pos_m": [
            0.41531,
            -0.00059,
            1.14877
          ]
        },
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 13841,
          "depth_residual_mm": 1.96,
          "range_m": 0.24,
          "weight": 10.8,
          "pos_m": [
            0.41831,
            -0.00086,
            1.14814
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_155202/vision_sample_02.png"
    },
    {
      "trial": 3,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 0.851,
      "active_cameras": [
        "head_camera",
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41811,
          -0.00156,
          1.14859
        ],
        "rpy_deg": [
          0.47,
          -2.03,
          -0.96
        ]
      },
      "fk_err_mm": 2.503,
      "inter_camera_spread_mm": 5.09,
      "latency_ms": 851.2,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "register",
          "mask_pixels": 226,
          "depth_residual_mm": 2.44,
          "range_m": 0.535,
          "weight": 0.7,
          "pos_m": [
            0.41377,
            -0.00362,
            1.14862
          ]
        },
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 13772,
          "depth_residual_mm": 1.81,
          "range_m": 0.239,
          "weight": 11.44,
          "pos_m": [
            0.41837,
            -0.00144,
            1.14858
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_155202/vision_sample_03.png"
    },
    {
      "trial": 4,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 0.83,
      "active_cameras": [
        "head_camera",
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41832,
          -0.00093,
          1.1484
        ],
        "rpy_deg": [
          1.53,
          -2.04,
          -0.8
        ]
      },
      "fk_err_mm": 2.472,
      "inter_camera_spread_mm": 3.646,
      "latency_ms": 830.4,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "register",
          "mask_pixels": 233,
          "depth_residual_mm": 7.16,
          "range_m": 0.538,
          "weight": 0.15,
          "pos_m": [
            0.41575,
            -0.00205,
            1.14615
          ]
        },
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 13665,
          "depth_residual_mm": 2.01,
          "range_m": 0.239,
          "weight": 10.59,
          "pos_m": [
            0.41836,
            -0.00091,
            1.14844
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_155202/vision_sample_04.png"
    },
    {
      "trial": 5,
      "action": "vision_static",
      "success": true,
      "wall_duration_s": 0.664,
      "active_cameras": [
        "head_camera",
        "right_wrist_camera"
      ],
      "pose": {
        "pos_m": [
          0.41804,
          -0.00133,
          1.14819
        ],
        "rpy_deg": [
          1.38,
          -1.99,
          -1.01
        ]
      },
      "fk_err_mm": 2.781,
      "inter_camera_spread_mm": 2.322,
      "latency_ms": 664.0,
      "per_camera": [
        {
          "camera": "head_camera",
          "mode": "track",
          "mask_pixels": 219,
          "depth_residual_mm": 1.34,
          "range_m": 0.536,
          "weight": 1.03,
          "pos_m": [
            0.41604,
            -0.00064,
            1.14809
          ]
        },
        {
          "camera": "right_wrist_camera",
          "mode": "track",
          "mask_pixels": 13903,
          "depth_residual_mm": 1.96,
          "range_m": 0.24,
          "weight": 10.79,
          "pos_m": [
            0.41823,
            -0.0014,
            1.14819
          ]
        }
      ],
      "hud_after": "/home/robot/RLinf-r2/log/vision_static_20261217_155202/vision_sample_05.png"
    }
  ],
  "vision_stability": {
    "samples": 5,
    "holder": "left",
    "holder_fk_center_m": [
      0.42026,
      -0.00141,
      1.14986
    ],
    "nominal_center_m": [
      0.42,
      0.0,
      1.15
    ],
    "mean_pos_m": [
      0.41821,
      -0.00123,
      1.14832
    ],
    "fk_vs_vision_delta_mm": [
      -2.05,
      0.19,
      -1.54
    ],
    "fk_vs_vision_norm_mm": 2.57,
    "nominal_vs_vision_norm_mm": 2.74,
    "mean_inter_camera_spread_mm": 4.49,
    "pos_jitter_std_mm": 0.075,
    "pos_jitter_max_mm": 0.441,
    "rot_jitter_max_deg": 1.338,
    "mean_latency_ms": 898.2,
    "median_depth_residual_mm": 1.96,
    "latest_hud_jpg": "/home/robot/RLinf-r2/log/vision_static_20261217_155202/vision_hud.jpg"
  }
}
```


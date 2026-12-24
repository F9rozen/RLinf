# R2 真机三路 RGB-D + FoundationPose 魔方还原记录

- **时间**：`2026-12-22 08:47:33 UTC`
- **规划模式**：`inverse_oracle`（模型：`inverse_oracle`，接口：`offline://inverse_oracle`）
- **位姿来源**：`foundationpose`
- **打乱（4 步）**：`B U2 D F`
- **还原（4 步）**：`F' D' U2 B'`
- **最终还原 (`solved`)**：**`True`**

```text
        [U]
        W W W
        W W W
        B O Y
[L]     [F]     [R]     [B]
R R O   W G B   R O O   G G G
W O Y   O G B   R R Y   B B B
B B Y   O G B   R G G   R R Y
        [D]
        G R W
        O Y Y
        O Y Y
```

## 执行原语明细

| 序号 | 原语 | 来源公式 | 持手变化 | 耗时 (s) | 魔方估计位置 `[x, y, z]` (m) |
| :---: | :--- | :---: | :--- | :---: | :--- |
| 1 | `[scramble] reorient_handoff(y,1)` | `B` | `left -> right` | `20.718` | `[0.42, 0.0, 1.1458]` |
| 2 | `[scramble] reorient_handoff(y,1)` | `B` | `right -> left` | `21.176` | `[0.42, 0.0, 1.15]` |
| 3 | `[scramble] reorient_handoff(y,1)` | `B` | `left -> right` | `20.801` | `[0.42, 0.0, 1.15]` |
| 4 | `[scramble] twist_top(z,-1)` | `B` | `right -> right` | `14.937` | `[0.42, 0.0, 1.15]` |
| 5 | `[scramble] reorient_handoff(y,1)` | `U2` | `right -> left` | `21.230` | `[0.42, 0.0, 1.15]` |
| 6 | `[scramble] twist_top(z,2)` | `U2` | `left -> left` | `24.311` | `[0.42, 0.0, 1.15]` |
| 7 | `[scramble] reorient_handoff(y,1)` | `D` | `left -> right` | `21.050` | `[0.42, 0.0, 1.1495]` |
| 8 | `[scramble] reorient_handoff(y,1)` | `D` | `right -> left` | `20.843` | `[0.42, 0.0, 1.15]` |
| 9 | `[scramble] twist_top(z,-1)` | `D` | `left -> left` | `14.747` | `[0.42, 0.0, 1.15]` |
| 10 | `[scramble] reorient_handoff(y,1)` | `F` | `left -> right` | `20.859` | `[0.42, 0.0, 1.15]` |
| 11 | `[scramble] reorient_handoff(y,1)` | `F` | `right -> left` | `20.958` | `[0.42, 0.0, 1.15]` |
| 12 | `[scramble] reorient_handoff(y,1)` | `F` | `left -> right` | `20.789` | `[0.42, 0.0, 1.15]` |
| 13 | `[scramble] twist_top(z,-1)` | `F` | `right -> right` | `14.913` | `[0.42, 0.0, 1.15]` |
| 14 | `[solve] twist_top(z,1)` | `F'` | `right -> right` | `14.752` | `[0.4199, 0.0024, 1.1485]` |
| 15 | `[solve] reorient_handoff(y,1)` | `D'` | `right -> left` | `21.199` | `[0.42, 0.0, 1.15]` |
| 16 | `[solve] twist_top(z,1)` | `D'` | `left -> left` | `14.694` | `[0.42, 0.0, 1.15]` |
| 17 | `[solve] reorient_handoff(y,1)` | `U2` | `left -> right` | `20.642` | `[0.42, 0.0, 1.15]` |
| 18 | `[solve] reorient_handoff(y,1)` | `U2` | `right -> left` | `21.064` | `[0.42, 0.0, 1.15]` |
| 19 | `[solve] twist_top(z,2)` | `U2` | `left -> left` | `23.678` | `[0.4191, 0.0002, 1.1466]` |
| 20 | `[solve] reorient_handoff(y,1)` | `B'` | `left -> right` | `21.121` | `[0.42, 0.0, 1.1475]` |
| 21 | `[solve] reorient_handoff(y,1)` | `B'` | `right -> left` | `20.864` | `[0.42, 0.0, 1.15]` |
| 22 | `[solve] reorient_handoff(y,1)` | `B'` | `left -> right` | `20.621` | `[0.42, 0.0, 1.15]` |
| 23 | `[solve] twist_top(z,1)` | `B'` | `right -> right` | `15.305` | `[0.42, 0.0, 1.15]` |

## 汇总

```json
{
  "solved": true,
  "total_wall_s": 451.69,
  "ops_executed": 23,
  "control_steps": 696,
  "vision_queries": 62,
  "twists": 10,
  "handoffs": 15,
  "reorients": 15,
  "perception_metrics": {
    "num_queries": 62,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 699.6,
    "median_depth_residual_mm": 1.82,
    "max_depth_residual_mm": 4.25
  }
}
```

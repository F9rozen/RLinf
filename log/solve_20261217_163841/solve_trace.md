# R2 真机三路 RGB-D + FoundationPose 魔方还原记录

- **时间**：`2026-12-17 08:43:52 UTC`
- **规划模式**：`inverse_oracle`（模型：`inverse_oracle`，接口：`offline://inverse_oracle`）
- **位姿来源**：`foundationpose`
- **打乱（4 步）**：`U R U' R'`
- **还原（4 步）**：`R U R' U'`
- **最终还原 (`solved`)**：**`True`**

```text
        [U]
        R G W
        W W W
        W W R
[L]     [F]     [R]     [B]
W O O   G G G   Y B B   O R B
O O O   G G W   R R R   B B B
O O O   G G W   R R R   B B B
        [D]
        Y Y G
        Y Y Y
        Y Y Y
```

## 执行原语明细

| 序号 | 原语 | 来源公式 | 持手变化 | 耗时 (s) | 魔方估计位置 `[x, y, z]` (m) |
| :---: | :--- | :---: | :--- | :---: | :--- |
| 1 | `[scramble] twist_top(z,-1)` | `U` | `left -> left` | `30.408` | `[0.42, 0.0, 1.15]` |
| 2 | `[scramble] twist_side(y,-1)` | `R` | `left -> left` | `38.202` | `[0.42, 0.0, 1.15]` |
| 3 | `[scramble] twist_top(z,1)` | `U'` | `left -> left` | `38.693` | `[0.42, 0.0, 1.15]` |
| 4 | `[scramble] twist_side(y,1)` | `R'` | `left -> left` | `38.075` | `[0.42, 0.0, 1.15]` |
| 5 | `[solve] twist_side(y,-1)` | `R` | `left -> left` | `28.617` | `[0.4206, 0.0017, 1.149]` |
| 6 | `[solve] twist_top(z,-1)` | `U` | `left -> left` | `39.037` | `[0.42, 0.0, 1.15]` |
| 7 | `[solve] twist_side(y,1)` | `R'` | `left -> left` | `38.079` | `[0.42, 0.0, 1.15]` |
| 8 | `[solve] twist_top(z,1)` | `U'` | `left -> left` | `38.920` | `[0.42, 0.0, 1.15]` |

## 汇总

```json
{
  "solved": true,
  "total_wall_s": 290.08,
  "ops_executed": 8,
  "control_steps": 233,
  "vision_queries": 25,
  "twists": 8,
  "handoffs": 0,
  "reorients": 0,
  "perception_metrics": {
    "num_queries": 25,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 708.5,
    "median_depth_residual_mm": 1.87,
    "max_depth_residual_mm": 8.75
  }
}
```

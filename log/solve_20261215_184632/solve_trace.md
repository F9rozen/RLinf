# R2 真机三路 RGB-D + FoundationPose 魔方还原记录

- **时间**：`2026-12-15 10:49:27 UTC`
- **规划模式**：`inverse_oracle`（模型：`inverse_oracle`，接口：`offline://inverse_oracle`）
- **位姿来源**：`foundationpose`
- **打乱（4 步）**：`R U R' U'`
- **还原（4 步）**：`U R U' R'`
- **最终还原 (`solved`)**：**`True`**

```text
        [U]
        W W O
        W W G
        W W G
[L]     [F]     [R]     [B]
B O O   G G Y   R R W   B R R
O O O   G G W   B R R   B B B
O O O   G G G   W R R   B B B
        [D]
        Y Y R
        Y Y Y
        Y Y Y
```

## 执行原语明细

| 序号 | 原语 | 来源公式 | 持手变化 | 耗时 (s) | 魔方估计位置 `[x, y, z]` (m) |
| :---: | :--- | :---: | :--- | :---: | :--- |
| 1 | `[solve] twist_top(z,-1)` | `U` | `left -> left` | `29.672` | `[0.42, 0.0, 1.15]` |
| 2 | `[solve] twist_side(y,-1)` | `R` | `left -> left` | `35.956` | `[0.42, 0.0, 1.15]` |
| 3 | `[solve] twist_top(z,1)` | `U'` | `left -> left` | `37.016` | `[0.42, 0.0, 1.15]` |
| 4 | `[solve] twist_side(y,1)` | `R'` | `left -> left` | `36.985` | `[0.42, 0.0, 1.15]` |

## 汇总

```json
{
  "solved": true,
  "total_wall_s": 139.66,
  "ops_executed": 4,
  "control_steps": 119,
  "vision_queries": 13,
  "twists": 4,
  "handoffs": 0,
  "reorients": 0,
  "perception_metrics": {
    "num_queries": 13,
    "mesh_path": "/tmp/r2_rubiks_cube_57mm.obj",
    "mean_latency_ms": 444.6,
    "median_depth_residual_mm": 2.54,
    "max_depth_residual_mm": 12.26
  }
}
```

# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end runner: scramble -> Cloud LLM plan -> R2 URDF MuJoCo solve + full trace."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

from rlinf.envs.sim.mujoco_warp.tasks.cube_state import (
    CubeState,
    invert_moves,
    parse_moves,
)
from rlinf.envs.sim.mujoco_warp.tasks.llm_cube_planner import (
    CloudLLMConfig,
    LLMCubePlanner,
    PlanResult,
    resolve_chat_completions_url,
)
from rlinf.envs.sim.mujoco_warp.tasks.move_compiler import (
    CompiledOp,
    MoveToArmCompiler,
)
from rlinf.envs.sim.mujoco_warp.tasks.r2_cube_primitives import (
    R2CubePrimitives,
    R2CubeSimEnv,
)
from rlinf.envs.sim.mujoco_warp.tasks.r2_rubiks_cube import R2RubiksCubeConfig

DEFAULT_URDF = os.environ.get(
    "R2_URDF_PATH",
    "/mnt/public/liyanghao/r2/lingbotvlav2_r2_assets/pvt/urdf/R2_PVT1_with_dual_gripper_v2_local.urdf",
)


def _save_video(frames: list, path: str, fps: int = 15) -> None:
    if not frames:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(out), frames, fps=fps)
    except ImportError:
        import cv2

        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()


def _write_trace_files(
    trace_md_path: str,
    *,
    args: argparse.Namespace,
    endpoint_url: str,
    scrambled: CubeState,
    scramble_moves: list[str],
    plan_result: PlanResult | None,
    planned_moves: list[str],
    plan_verified: bool,
    reasoning: str,
    compiled_ops: list[CompiledOp],
    exec_trace: list[dict[str, Any]],
    move_timing_trace: list[dict[str, Any]] | None = None,
    summary: dict[str, Any],
) -> tuple[str, str]:
    """Save complete LLM thinking + DP compilation + MuJoCo execution trace (.md + .json)."""
    md_file = Path(trace_md_path)
    md_file.parent.mkdir(parents=True, exist_ok=True)
    json_file = md_file.with_suffix(".json")
    img_file = md_file.with_name(md_file.stem + "_prompt_input.png")

    saved_img_path = ""
    if plan_result and plan_result.attempt_traces:
        b64 = plan_result.attempt_traces[0].image_png_b64
        if b64:
            img_file.write_bytes(base64.b64decode(b64))
            saved_img_path = str(img_file)

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# R2 双臂拧魔方：云端大模型推理与 MuJoCo 闭环执行完整记录",
        "",
        f"- **生成时间**：`{timestamp}`",
        f"- **规划模式**：`{args.planner_mode}`",
        f"- **接口地址**：`{endpoint_url}`",
        f"- **模型名称**：`{summary.get('llm_model', args.model or '')}`",
        f"- **随机打乱步数 / 种子**：`steps={len(scramble_moves)}`, `seed={args.seed}`",
        f"- **最终仿真是否还原 (`sim_solved`)**：**`{summary.get('sim_solved')}`**",
    ]
    if args.save_video:
        lines.append(f"- **还原视频路径**：`{args.save_video}`")
    if saved_img_path:
        lines.append(f"- **多模态输入图像（6面彩色展开图 PNG）**：`{saved_img_path}`")
    lines.append("")

    # Section 1: Scramble State
    lines.extend(
        [
            "---",
            "",
            "## 一、初始随机打乱状态 (Scramble State)",
            "",
            f"- **打乱序列 ({len(scramble_moves)} 步)**：`{' '.join(scramble_moves)}`",
            f"- **理论逆序参考解**：`{' '.join(invert_moves(scramble_moves))}`",
            f"- **54 格 URFDLB 字符串**：`{scrambled.to_facelet_string()}`",
            "",
            "```text",
            scrambled.to_pretty_net(),
            "```",
            "",
        ]
    )

    # Section 2: Cloud LLM Thinking & Verification
    lines.extend(
        [
            "---",
            "",
            "## 二、云端大模型完整思考与求解记录 (LLM Thinking & Symbolic Verification)",
            "",
        ]
    )
    if plan_result is None:
        lines.append(f"- 当前为 `{args.planner_mode}` 模式，直接采用群逆元求解：`{' '.join(planned_moves)}`。")
        lines.append("")
    else:
        lines.extend(
            [
                f"- **总调用轮次 (`attempts`)**：`{plan_result.attempts}`",
                f"- **规划总耗时 (`elapsed_s`)**：`{plan_result.elapsed_s:.2f} s`",
                f"- **符号校验通过 (`plan_verified`)**：`{plan_verified}`",
                f"- **最终采纳还原序列 ({len(planned_moves)} 步)**：`{' '.join(planned_moves)}`",
                "",
                "### 2.0 云端大模型逐步推理与间隔时间汇总表",
                "",
                "| 轮次 | 阶段 / 子目标 | 开始(UTC) | 结束(UTC) | 本步推理耗时(s) | 前序准备间隔(s) | 距上步完成间隔(s) | 累计耗时(s) | 本步输出动作 |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for tr in plan_result.attempt_traces:
            lines.append(
                f"| {tr.attempt} | `{tr.phase_label or '-'}` | `{tr.start_utc or '-'}` | "
                f"`{tr.end_utc or '-'}` | `{tr.elapsed_s:.2f}` | `{tr.gap_since_prev_s:.3f}` | "
                f"`{tr.step_interval_s:.2f}` | `{tr.cumulative_elapsed_s:.2f}` | "
                f"`{' '.join(tr.parsed_moves) if tr.parsed_moves else '-'}` |"
            )
        lines.append("")
        for tr in plan_result.attempt_traces:
            lines.extend(
                [
                    f"### 第 {tr.attempt} 轮请求与思考明细（{tr.phase_label or 'Step'}）",
                    "",
                    f"- **返回模型标识**：`{tr.model_returned}`",
                    f"- **时间戳 (UTC)**：`{tr.start_utc} -> {tr.end_utc}`",
                    f"- **本轮推理耗时 / 步间间隔 / 累计耗时**：`{tr.elapsed_s:.2f} s` / `{tr.step_interval_s:.2f} s`（准备间隔 `{tr.gap_since_prev_s:.3f} s`） / `{tr.cumulative_elapsed_s:.2f} s`",
                    f"- **结束原因 (`finish_reason`)**：`{tr.finish_reason}`",
                    f"- **携带多模态图像 (`image_url`)**：`{tr.has_image}`",
                    f"- **Token 统计 (`usage`)**：`{json.dumps(tr.usage, ensure_ascii=False)}`",
                    f"- **本轮符号校验是否还原**：`{tr.verified_solved}`",
                    "",
                    "#### 2.1 发送给模型的文本 Prompt",
                    "",
                    "```text",
                    tr.prompt_text,
                    "```",
                    "",
                    "#### 2.2 模型完整内部思考链 (`reasoning_content`)",
                    "",
                    "```text",
                    tr.reasoning_content if tr.reasoning_content else "(模型未返回独立 reasoning_content 字段)",
                    "```",
                    "",
                    "#### 2.3 模型正式输出 (`content`)",
                    "",
                    "```json",
                    tr.raw_content,
                    "```",
                    "",
                ]
            )
            if tr.parse_error:
                lines.append(f"- **解析异常**：`{tr.parse_error}`")
            else:
                lines.extend(
                    [
                        f"- **解析出的 `reasoning` 摘要**：{tr.parsed_reasoning}",
                        f"- **解析出的动作序列 (`{len(tr.parsed_moves)}` 步)**：`{' '.join(tr.parsed_moves)}`",
                        f"- **符号执行后 54 格状态**：`{tr.post_facelet}`",
                    ]
                )
            if tr.feedback_for_next:
                lines.extend(
                    [
                        "",
                        "#### 2.4 未还原自纠错反馈 (Feedback for Next Retry)",
                        "",
                        "```text",
                        tr.feedback_for_next,
                        "```",
                    ]
                )
            lines.append("")

    # Section 3: DP Compilation
    lines.extend(
        [
            "---",
            "",
            "## 三、双臂最少换手动态规划编译结果 (`MoveToArmCompiler`)",
            "",
            f"- **输入 Singmaster 序列 ({len(planned_moves)} 步)**：`{' '.join(planned_moves)}`",
            f"- **编译后双臂原语总数 (`compiled_ops`)**：`{len(compiled_ops)}`",
            "",
            "| 序号 | 来源公式 | 原语类型 (`kind`) | 旋转轴 | 90°步数 | 持握手变化 | 空闲手停靠位变化 | 执行前可拧面 (`+z` / `-y` / `+y`) |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    if exec_trace:
        for row in exec_trace:
            fb = row["faces_before"]
            face_desc = f"U={fb['top(+z)']}, R_side={fb['right_side(-y)']}, L_side={fb['left_side(+y)']}"
            lines.append(
                f"| {row['op_index']} | `{row['source_move'] or '-'}` | `{row['kind']}` | "
                f"`{row['axis'] or '-'}` | `{row['quarter_turns']}` | "
                f"`{row['holder_before']} -> {row['holder_after']}` | "
                f"`{row['park_before']} -> {row['park_after']}` | `{face_desc}` |"
            )
    else:
        for idx, op in enumerate(compiled_ops, start=1):
            lines.append(
                f"| {idx} | `{op.source_move or '-'}` | `{op.kind}` | `{op.axis or '-'}` | "
                f"`{op.quarter_turns}` | - | - | - |"
            )
    lines.append("")

    # Section 4: MuJoCo Step-by-Step Execution & Intervals
    if move_timing_trace:
        lines.extend(
            [
                "---",
                "",
                "## 四、魔方还原公式逐拍（Move-by-Move）执行与间隔时间汇总",
                "",
                "| 拍号 | 魔方公式 | 包含原语数 | 换手数 | 开始(UTC) -> 结束(UTC) | 本拍真实耗时(s) | 距上一拍完成间隔(s) | 累计真实耗时(s) | 仿真物理时长(s) | 累计仿真时长(s) | 控制步数 | 执行后持握手 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mr in move_timing_trace:
            lines.append(
                f"| {mr['move_index']} | **`{mr['move']}`** | `{mr['num_ops']}` | `{mr['handoffs_in_move']}` | "
                f"`{mr['start_utc']} -> {mr['end_utc']}` | `{mr['wall_duration_s']:.3f}` | "
                f"`{mr['wall_interval_from_prev_move_s']:.3f}` | `{mr['wall_cumulative_s']:.3f}` | "
                f"`{mr['sim_duration_s']:.3f}` | `{mr['sim_cumulative_s']:.3f}` | "
                f"`{mr['control_steps']}` | `{mr['holder_after']}` |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 五、MuJoCo 双机械臂底层原语逐条（Op-by-Op）执行与间隔时间明细 (`R2CubePrimitives`)",
            "",
            "| 序号 | 原语动作 | 来源公式 | 开始(UTC) -> 结束(UTC) | 真实耗时(s) | 调度间隔(s) | 距上步完成间隔(s) | 累计真实(s) | 仿真时长(s) | 累计仿真(s) | 控制步数 | 补拧 | 执行后魔方质心 `[x, y, z]` (m) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for row in exec_trace:
        lines.append(
            f"| {row['op_index']} | `{row['kind']}({row['axis']},{row['quarter_turns']})` | "
            f"`{row['source_move'] or '-'}` | `{row.get('start_utc', '-')} -> {row.get('end_utc', '-')}` | "
            f"`{row.get('wall_duration_s', 0.0):.3f}` | `{row.get('wall_gap_since_prev_s', 0.0):.4f}` | "
            f"`{row.get('wall_step_interval_s', 0.0):.3f}` | `{row.get('wall_cumulative_s', 0.0):.3f}` | "
            f"`{row.get('sim_duration_s', 0.0):.3f}` | `{row.get('sim_cumulative_s', 0.0):.3f}` | "
            f"`{row['control_steps_used']}` | `{row['retries_used']}` | `{row['cube_pos_after']}` |"
        )
    lines.extend(
        [
            "",
            "---",
            "",
            "## 六、最终汇总指标 (Final Summary)",
            "",
            "```json",
            json.dumps(summary, ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )

    md_file.write_text("\n".join(lines), encoding="utf-8")

    json_payload = {
        "timestamp": timestamp,
        "endpoint_url": endpoint_url,
        "scramble_moves": scramble_moves,
        "initial_facelet": scrambled.to_facelet_string(),
        "initial_pretty_net": scrambled.to_pretty_net(),
        "prompt_image_path": saved_img_path,
        "llm_attempts": [
            {
                "attempt": tr.attempt,
                "phase_label": tr.phase_label,
                "start_utc": tr.start_utc,
                "end_utc": tr.end_utc,
                "elapsed_s": round(tr.elapsed_s, 3),
                "gap_since_prev_s": tr.gap_since_prev_s,
                "step_interval_s": tr.step_interval_s,
                "cumulative_elapsed_s": tr.cumulative_elapsed_s,
                "model_returned": tr.model_returned,
                "finish_reason": tr.finish_reason,
                "has_image": tr.has_image,
                "usage": tr.usage,
                "prompt_text": tr.prompt_text,
                "reasoning_content": tr.reasoning_content,
                "raw_content": tr.raw_content,
                "parsed_reasoning": tr.parsed_reasoning,
                "parsed_moves": tr.parsed_moves,
                "parse_error": tr.parse_error,
                "verified_solved": tr.verified_solved,
                "post_facelet": tr.post_facelet,
                "feedback_for_next": tr.feedback_for_next,
            }
            for tr in (plan_result.attempt_traces if plan_result else [])
        ],
        "compiled_ops": [
            {
                "index": idx,
                "kind": op.kind,
                "source_move": op.source_move,
                "axis": op.axis,
                "quarter_turns": op.quarter_turns,
            }
            for idx, op in enumerate(compiled_ops, start=1)
        ],
        "move_timing_trace": move_timing_trace or [],
        "mujoco_execution_trace": exec_trace,
        "summary": summary,
    }
    json_file.write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return str(md_file), str(json_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scramble Rubik's cube, infer solution via cloud LLM, and execute on R2 in MuJoCo."
    )
    parser.add_argument("--scramble-steps", type=int, default=3)
    parser.add_argument("--scramble-moves", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--urdf", type=str, default=DEFAULT_URDF)
    parser.add_argument(
        "--planner-mode",
        choices=("llm", "inverse_oracle"),
        default="llm",
        help="Use 'llm' for cloud API planning or 'inverse_oracle' for offline sim validation.",
    )
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--no-multimodal", action="store_true")
    parser.add_argument(
        "--stepwise",
        action="store_true",
        help="Use closed-loop single-step visual re-grounding with the LLM.",
    )
    parser.add_argument("--stepwise-depth", type=int, default=None)
    parser.add_argument("--max-stepwise-calls", type=int, default=12)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--strict-single-shot", action="store_true")
    parser.add_argument("--execute-even-if-unverified", action="store_true")
    parser.add_argument("--save-video", type=str, default=None)
    parser.add_argument("--save-trace", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Skip MuJoCo physics.")
    args = parser.parse_args()

    if args.scramble_moves:
        scramble_moves = parse_moves(args.scramble_moves)
        scrambled = CubeState()
        scrambled.apply_moves(scramble_moves)
    else:
        scrambled, scramble_moves = CubeState.random_scramble(
            args.scramble_steps, seed=args.seed, allow_half_turns=True
        )

    print(f"Scramble ({len(scramble_moves)} moves): {' '.join(scramble_moves)}", flush=True)
    print(scrambled.to_pretty_net(), flush=True)

    env: R2CubeSimEnv | None = None
    scene_rgb = None
    if not args.dry_run:
        urdf_path = args.urdf if args.urdf and os.path.exists(args.urdf) else None
        env = R2CubeSimEnv(R2RubiksCubeConfig(robot_urdf=urdf_path), seed=args.seed)
        env.record_frames = bool(args.save_video)
        env.reset(scrambled)
        if args.planner_mode == "llm" and not args.no_multimodal:
            scene_rgb = env.render_frame()

    plan_result: PlanResult | None = None
    endpoint_url = "offline://inverse_oracle"
    llm_model_used = "inverse_oracle"

    if args.planner_mode == "inverse_oracle":
        planned_moves = invert_moves(scramble_moves)
        plan_verified = True
        attempts = 0
        reasoning = "Exact inverse of scramble (offline pipeline check)."
    else:
        step_depth = (
            args.stepwise_depth
            if args.stepwise_depth is not None
            else max(8, 2 * len(scramble_moves))
        )
        cfg = CloudLLMConfig(
            max_retries=args.max_retries,
            strict_single_shot=args.strict_single_shot,
            use_multimodal=not args.no_multimodal,
            stepwise=args.stepwise,
            stepwise_branch_depth=step_depth,
            max_stepwise_calls=args.max_stepwise_calls,
        )
        if args.api_base:
            cfg.api_base = args.api_base
        if args.api_key:
            cfg.api_key = args.api_key
        if args.model:
            cfg.model = args.model
        if args.temperature is not None:
            cfg.temperature = args.temperature
        endpoint_url = resolve_chat_completions_url(cfg.api_base, cfg.endpoint_path)
        llm_model_used = cfg.model
        planner = LLMCubePlanner(cfg)
        plan_result = planner.plan(scrambled, scene_rgb=scene_rgb)
        planned_moves = plan_result.moves
        plan_verified = plan_result.solved
        attempts = plan_result.attempts
        reasoning = plan_result.reasoning
        if plan_result.attempt_traces:
            llm_model_used = plan_result.attempt_traces[-1].model_returned or cfg.model
        print(
            f"LLM plan ({attempts} attempt(s), {plan_result.elapsed_s:.2f}s, "
            f"symbolic_solved={plan_verified}): {' '.join(planned_moves)}",
            flush=True,
        )

    if not plan_verified and not args.execute_even_if_unverified:
        print(
            "Aborting physics execution because planned moves did not pass symbolic verification."
        )
        if args.save_trace:
            summary_abort = {
                "scramble": scramble_moves,
                "planned_moves": planned_moves,
                "plan_verified": plan_verified,
                "llm_model": llm_model_used,
                "llm_attempts": attempts,
                "sim_solved": False,
                "reasoning": reasoning,
            }
            md_p, js_p = _write_trace_files(
                args.save_trace,
                args=args,
                endpoint_url=endpoint_url,
                scrambled=scrambled,
                scramble_moves=scramble_moves,
                plan_result=plan_result,
                planned_moves=planned_moves,
                plan_verified=plan_verified,
                reasoning=reasoning,
                compiled_ops=[],
                exec_trace=[],
                summary=summary_abort,
            )
            print(f"Saved trace to {md_p} and {js_p}.")
        if env is not None:
            env.close()
        return

    if args.dry_run or env is None:
        compiler = MoveToArmCompiler()
        ops = compiler.compile_moves(planned_moves)
        if args.save_trace:
            summary_dry = {
                "scramble": scramble_moves,
                "planned_moves": planned_moves,
                "plan_verified": plan_verified,
                "llm_model": llm_model_used,
                "llm_attempts": attempts,
                "compiled_ops": len(ops),
                "sim_solved": None,
                "reasoning": reasoning,
            }
            md_p, js_p = _write_trace_files(
                args.save_trace,
                args=args,
                endpoint_url=endpoint_url,
                scrambled=scrambled,
                scramble_moves=scramble_moves,
                plan_result=plan_result,
                planned_moves=planned_moves,
                plan_verified=plan_verified,
                reasoning=reasoning,
                compiled_ops=ops,
                exec_trace=[],
                summary=summary_dry,
            )
            print(f"Saved trace to {md_p} and {js_p}.")
        return

    prim = R2CubePrimitives(env)
    compiler = MoveToArmCompiler()
    ops = compiler.execute_moves(prim, planned_moves, verbose=True)
    if args.save_video:
        _save_video(env.frames, args.save_video)
        print(f"Saved video to {args.save_video} ({len(env.frames)} frames).", flush=True)

    sim_solved = env.visual_sync.state.is_solved()
    pos, _ = env.cube_pose()
    mujoco_wall_s = (
        float(compiler.last_execution_trace[-1]["wall_cumulative_s"])
        if compiler.last_execution_trace
        else 0.0
    )
    mujoco_sim_s = (
        float(compiler.last_execution_trace[-1]["sim_cumulative_s"])
        if compiler.last_execution_trace
        else 0.0
    )
    summary = {
        "scramble": scramble_moves,
        "planned_moves": planned_moves,
        "plan_verified": plan_verified,
        "llm_model": llm_model_used,
        "llm_attempts": attempts,
        "llm_elapsed_s": round(plan_result.elapsed_s, 2) if plan_result else 0.0,
        "mujoco_wall_elapsed_s": round(mujoco_wall_s, 3),
        "mujoco_sim_elapsed_s": round(mujoco_sim_s, 3),
        "compiled_ops": len(ops),
        "control_steps": prim.stats.control_steps,
        "twists_executed": prim.stats.twists_executed,
        "top_twists_executed": prim.stats.top_twists_executed,
        "side_twists_executed": prim.stats.side_twists_executed,
        "reorients_executed": prim.stats.reorients_executed,
        "handoffs_executed": prim.stats.handoffs_executed,
        "final_holder": prim.holder,
        "retries": prim.stats.retries,
        "final_cube_pos": [round(float(v), 4) for v in pos],
        "sim_solved": sim_solved,
        "reasoning": reasoning,
    }
    if args.save_trace:
        md_p, js_p = _write_trace_files(
            args.save_trace,
            args=args,
            endpoint_url=endpoint_url,
            scrambled=scrambled,
            scramble_moves=scramble_moves,
            plan_result=plan_result,
            planned_moves=planned_moves,
            plan_verified=plan_verified,
            reasoning=reasoning,
            compiled_ops=ops,
            exec_trace=compiler.last_execution_trace,
            move_timing_trace=compiler.last_move_timing_trace,
            summary=summary,
        )
        print(f"Saved trace to {md_p} and {js_p}.", flush=True)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    env.close()
    if not sim_solved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

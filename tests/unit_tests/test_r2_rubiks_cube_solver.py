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

import json
import math

import numpy as np
import pytest

from rlinf.envs.sim.mujoco_warp.tasks.cube_state import (
    ALL_MOVES,
    CubeState,
    invert_moves,
    parse_moves,
)
from rlinf.envs.sim.mujoco_warp.tasks.llm_cube_planner import (
    CloudLLMConfig,
    LLMCubePlanner,
    build_cube_prompt,
    parse_llm_moves,
    render_cube_prompt_png_base64,
    resolve_chat_completions_url,
)
from rlinf.envs.sim.mujoco_warp.tasks.move_compiler import MoveToArmCompiler, _rot90_mat
from rlinf.envs.sim.mujoco_warp.tasks.rubiks_cube import CubeVisualSync, rubiks_cube_mjcf


def test_cube_state_moves_and_random_scramble_inverses():
    solved = CubeState()
    assert solved.is_solved()
    assert solved.to_facelet_string() == "W" * 9 + "R" * 9 + "G" * 9 + "Y" * 9 + "O" * 9 + "B" * 9

    for move in ALL_MOVES:
        s = CubeState()
        s.apply_move(move)
        assert not s.is_solved()
        s.apply_moves(invert_moves([move]))
        assert s.is_solved()

    for seed in range(10):
        scrambled, moves = CubeState.random_scramble(8, seed=seed)
        assert len(moves) == 8
        scrambled.apply_moves(invert_moves(moves))
        assert scrambled.is_solved()


def test_cube_visual_sync_tracks_orthogonal_turns():
    mujoco = pytest.importorskip("mujoco")
    xml = f"<mujoco><worldbody>{rubiks_cube_mjcf('cube', (0, 0, 0), dynamic_stickers=True)}</worldbody></mujoco>"
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    sync = CubeVisualSync(model, "cube")

    # Apply U (+90 deg CCW = U', -90 deg CW = U) then F (negative physical hinge on B=-x)
    data.qpos[sync.face_qadr[0]] = -math.pi / 2  # U clockwise
    committed = sync.commit_snaps(data.qpos, data.qvel)
    assert committed == [("U", -1)]

    data.qpos[sync.face_qadr[3]] = -math.pi / 2  # cube_face_B is -x (Singmaster F), -pi/2 = F clockwise
    committed = sync.commit_snaps(data.qpos, data.qvel)
    assert committed == [("B", -1)]

    expected = CubeState()
    expected.apply_moves(["U", "F"])
    assert sync.state.to_facelet_string() == expected.to_facelet_string()


def test_move_compiler_covers_all_six_faces():
    compiler = MoveToArmCompiler()
    # R U R' U' needs ZERO handoffs: left holds while right twists R (side) and U (top)!
    sexy_ops = compiler.compile_moves(["R", "U", "R'", "U'"])
    assert all(op.kind in ("twist_top", "twist_side") for op in sexy_ops)
    assert [op.kind for op in sexy_ops] == [
        "twist_side",
        "twist_top",
        "twist_side",
        "twist_top",
    ]

    ops = compiler.compile_moves(["U", "R'", "F2", "D", "L'", "B"], allow_opposite_commute=False)
    twists = [op for op in ops if op.kind in ("twist_top", "twist_side")]
    assert [op.source_move for op in twists] == ["U", "R'", "F2", "D", "L'", "B"]

    # Verify compiled sequence places each target face at +z (for twist_top)
    # or ±y matching the free arm (for twist_side).
    from rlinf.envs.sim.mujoco_warp.tasks.cube_state import SINGMASTER_FACE_NORMALS

    r = np.eye(3, dtype=np.int64)
    holder = "left"
    for op in ops:
        if op.kind == "switch_holder":
            holder = "right" if holder == "left" else "left"
        elif op.kind == "reorient_handoff":
            r = _rot90_mat(op.axis, op.quarter_turns) @ r
            holder = "right" if holder == "left" else "left"
        elif op.kind == "twist_top":
            face = op.source_move[0]
            n = np.array(SINGMASTER_FACE_NORMALS[face], dtype=np.int64)
            assert (r @ n).tolist() == [0, 0, 1]
        elif op.kind == "twist_side":
            face = op.source_move[0]
            n = np.array(SINGMASTER_FACE_NORMALS[face], dtype=np.int64)
            expected = [0, -1, 0] if holder == "left" else [0, 1, 0]
            assert (r @ n).tolist() == expected


def test_llm_planner_parses_and_self_corrects_with_mock_transport():
    scrambled, scramble = CubeState.random_scramble(3, seed=7)
    inv = invert_moves(scramble)
    prompt = build_cube_prompt(scrambled)
    assert "URFDLB" in prompt and "[U]" in prompt

    reasoning, parsed = parse_llm_moves('```json\n{"reasoning": "ok", "moves": ["U\'", "R2"]}\n```')
    assert reasoning == "ok" and parsed == ["U'", "R2"]

    calls = []

    def mock_transport(messages, cfg):
        calls.append(messages)
        if len(calls) == 1:
            # First attempt returns wrong move to exercise feedback retry.
            return json.dumps({"reasoning": "guess", "moves": ["U"]})
        return json.dumps({"reasoning": "fixed", "moves": inv})

    planner = LLMCubePlanner(
        CloudLLMConfig(api_key="dummy", max_retries=2), transport=mock_transport
    )
    res = planner.plan(scrambled)
    assert res.solved is True
    assert res.attempts == 2
    assert res.moves == inv
    assert res.final_state.is_solved()
    assert parse_moves("u' r2") == ["U'", "R2"]


def test_multimodal_payload_and_reasoning_trace_recording():
    assert (
        resolve_chat_completions_url("https://cloud.infini-ai.com/maas/v1/chat/completions")
        == "https://cloud.infini-ai.com/maas/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url("https://cloud.infini-ai.com/maas/v1")
        == "https://cloud.infini-ai.com/maas/v1/chat/completions"
    )

    scrambled, scramble = CubeState.random_scramble(3, seed=11)
    inv = invert_moves(scramble)
    b64 = render_cube_prompt_png_base64(scrambled)
    assert len(b64) > 100

    # Ensure braces inside <think> do not confuse JSON extraction
    tricky = '<think>Consider set {U, R} first.</think>\n{"reasoning": "clean", "moves": ["F", "U2"]}'
    r_txt, mv = parse_llm_moves(tricky)
    assert r_txt == "clean" and mv == ["F", "U2"]

    seen_messages = []

    def mock_vlm_transport(messages, cfg):
        seen_messages.append(messages)
        return {
            "content": json.dumps({"reasoning": "deduced inverse", "moves": inv}),
            "reasoning_content": "Step 1: inspect net and image...",
            "finish_reason": "stop",
            "model": "deepseek-v4.1-flash",
            "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
        }

    planner = LLMCubePlanner(
        CloudLLMConfig(api_key="dummy", use_multimodal=True),
        transport=mock_vlm_transport,
    )
    res = planner.plan(scrambled)
    assert res.solved is True
    assert len(seen_messages) == 1
    content_blocks = seen_messages[0][0]["content"]
    assert content_blocks[0]["type"] == "image_url"
    assert content_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content_blocks[1]["type"] == "text"
    assert len(res.attempt_traces) == 1
    assert res.attempt_traces[0].reasoning_content == "Step 1: inspect net and image..."

    # Verify stepwise closed-loop mode with quarter-turn merging (U' + U' -> U2)
    s_cube = CubeState()
    s_cube.apply_moves(["B", "U2"])
    step_replies = iter(
        [
            {"content": json.dumps({"reasoning": "half1", "moves": ["U'"]}), "reasoning_content": "r1"},
            {"content": json.dumps({"reasoning": "half2", "moves": ["U'"]}), "reasoning_content": "r2"},
            {"content": json.dumps({"reasoning": "done", "moves": ["B'"]}), "reasoning_content": "r3"},
        ]
    )
    step_planner = LLMCubePlanner(
        CloudLLMConfig(api_key="dummy", stepwise=True, use_multimodal=True),
        transport=lambda messages, cfg: next(step_replies),
    )
    step_res = step_planner.plan(s_cube)
    assert step_res.solved is True
    assert step_res.moves == ["U2", "B'"]
    assert len(step_res.attempt_traces) == 3
    assert all(tr.step_interval_s >= 0.0 for tr in step_res.attempt_traces)

    # Verify 20-step full scramble 4-phase subgroup mode via mock transport
    deep_cube, _ = CubeState.random_scramble(20, seed=42)

    def mock_phase_selector(messages, cfg):
        text_block = messages[0]["content"][1]["text"]
        # Pick the option that reaches the active subgroup objective
        import re as _re

        options = _re.findall(
            r"\[Option [A-Z]\] moves=(\[.*?\]) \(len=\d+\) -> ([^\n]+)", text_block
        )
        for mv_json, flags in options:
            if (
                ("G0 -> G1" in text_block and "in_G1=True" in flags)
                or ("G1 -> G2" in text_block and "in_G2=True" in flags)
                or ("G2 -> G3" in text_block and "in_G3=True" in flags)
                or ("G3 -> G4" in text_block and "solved=True" in flags)
            ):
                return {
                    "content": json.dumps({"reasoning": "phase ok", "moves": json.loads(mv_json)}),
                    "reasoning_content": "checked invariants",
                }
        raise AssertionError("No phase-completing option found in prompt")

    deep_planner = LLMCubePlanner(
        CloudLLMConfig(api_key="dummy", stepwise=True, use_multimodal=True),
        transport=mock_phase_selector,
    )
    deep_res = deep_planner.plan(deep_cube)
    assert deep_res.solved is True
    assert deep_res.attempts == 4
    assert deep_res.final_state.is_solved()

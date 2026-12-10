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

"""Closed-loop dual-arm MuJoCo controller and manipulation primitives for R2.

Drives the real R2 dual-gripper URDF (or proxy) in native MuJoCo at 30 Hz
with 20 physics substeps per control step. Either hand (``"left"`` or
``"right"``) may hold the cube while the other hand executes both **top**
(``+z``) and **side** (``-y`` for right hand, ``+y`` for left hand) face twists
without releasing the cube, and cube reorientations transfer the hold in a
single handoff.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rlinf.envs.sim.mujoco_warp.tasks.cube_state import CubeState
from rlinf.envs.sim.mujoco_warp.tasks.r2_proxy import ARM_SIDES, r2_arm_geometry
from rlinf.envs.sim.mujoco_warp.tasks.r2_rubiks_cube import (
    _HOLD_SQUEEZE,
    _LEFT_BODY_GRASP,
    _LEFT_BODY_GRIPPER,
    _LEFT_NOMINAL_Q,
    _RIGHT_BODY_GRASP,
    _RIGHT_BODY_GRIPPER,
    _RIGHT_NOMINAL_Q,
    _RIGHT_U_GRASP,
    _RIGHT_U_GRIPPER,
    ARM_DOF,
    R2RubiksCubeConfig,
    R2RubiksCubeTask,
    _dls_ik,
    _solve_arm_ik,
)
from rlinf.envs.sim.mujoco_warp.tasks.rubiks_cube import (
    CUBE_EDGE,
    FACE_NAMES,
    FACE_NORMALS,
    CubeVisualSync,
    RubiksCubeMechanism,
    rubiks_cube_mjcf,
)

__all__ = ["R2CubeSimEnv", "R2CubePrimitives", "StepStats"]

_LEFT_U_GRIPPER = ((0, -1, 0), (-1, 0, 0), (0, 0, -1))
_LAYER_GRASP_OFFSET = CUBE_EDGE / 3.0 + 0.003


def _mat_to_cols(mat: np.ndarray) -> tuple:
    return tuple(map(tuple, mat.T))


@dataclass
class StepStats:
    """Summary counters recorded during primitive execution."""

    control_steps: int = 0
    twists_executed: int = 0
    top_twists_executed: int = 0
    side_twists_executed: int = 0
    reorients_executed: int = 0
    handoffs_executed: int = 0
    retries: int = 0


class R2CubeSimEnv:
    """Single-environment native MuJoCo simulator with dynamic cubie visuals.

    Reuses :class:`R2RubiksCubeTask`'s scene geometry, URDF calibration, IK
    solver, and :class:`RubiksCubeMechanism`, while updating 26 visual cubies
    and 54 stickers continuously across arbitrary multi-axis turns.
    """

    def __init__(
        self,
        config: R2RubiksCubeConfig,
        seed: int = 42,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        import mujoco

        self.config = config
        self.seed = int(seed)
        self._task = R2RubiksCubeTask(config, seed=seed)
        self.mj_model = self._build_dynamic_model()
        self.mj_data = mujoco.MjData(self.mj_model)
        self.gripper = self._task.gripper
        self.hold_opening = self._task.hold_opening
        self.visual_sync = CubeVisualSync(self.mj_model, "cube")
        self.mechanism = RubiksCubeMechanism(
            1, torch.device("cpu"), config.mechanism
        )

        m = self.mj_model
        arm_names = [n for s in ARM_SIDES for n in r2_arm_geometry(s).joint_names]
        self._arm_qadr = np.array([int(m.joint(n).qposadr[0]) for n in arm_names])
        self._arm_ctrl = np.array([int(m.actuator(f"{n}_servo").id) for n in arm_names])
        self._grip_ctrl = np.array(
            [int(m.actuator(f"{s}_gripper_servo").id) for s in ARM_SIDES]
        )
        drivers = [m.joint(self.gripper.joint.format(side=s)).id for s in ARM_SIDES]
        self._grip_qadr = np.array([int(m.jnt_qposadr[j]) for j in drivers])
        self._couplings = [
            (side, adr, c0, c1)
            for side, driver in enumerate(drivers)
            for adr, c0, c1 in self._task._finger_couplings(m, driver)
        ]
        self._pad_sites = np.array(
            [[m.site(f"{s}_pad_{f}").id for f in "ab"] for s in ARM_SIDES]
        )
        self._tcp_sites = np.array([m.site(f"{s}_tcp").id for s in ARM_SIDES])
        self._face_qadr = np.array(
            [int(m.joint(f"cube_face_{f}").qposadr[0]) for f in FACE_NAMES]
        )
        self._face_dadr = np.array(
            [int(m.joint(f"cube_face_{f}").dofadr[0]) for f in FACE_NAMES]
        )
        free = int(m.joint("cube_free").qposadr[0])
        self._cube_pos_slice = slice(free, free + 3)
        self._cube_quat_slice = slice(free + 3, free + 7)
        self._q_low = np.concatenate(
            [r2_arm_geometry(s).limits_low for s in ARM_SIDES]
        ).astype(np.float64)
        self._q_high = np.concatenate(
            [r2_arm_geometry(s).limits_high for s in ARM_SIDES]
        ).astype(np.float64)

        self._render_width = render_width
        self._render_height = render_height
        self._renderer = None
        self._render_camera = None
        self.frames: list[np.ndarray] = []
        self.record_frames = False
        self.frame_stride = 2
        self._step_counter = 0
        self.freeze_faces = False
        self.initial_holder: str = "left"
        self.nominal_cube_position: np.ndarray = np.asarray(
            config.cube_position, dtype=np.float64
        ).copy()

    def _build_dynamic_model(self) -> object:
        import mujoco

        cfg = self.config
        cx, cy, cz = cfg.cube_position
        table_half = 0.5 * cfg.table_height
        xml = f"""
<mujoco model="r2_rubiks_cube_dynamic">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{self._task._timestep:.8g}" integrator="implicitfast" cone="elliptic"
          impratio="10"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <size nconmax="128" njmax="512"/>
  <worldbody>
    <light pos="0.4 0 2.6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="3 3 0.1" contype="1" conaffinity="6"
          rgba="0.55 0.55 0.55 1"/>
    <geom name="table" type="box" size="0.3 0.45 {table_half:.6g}"
          pos="{cx + 0.1:.6g} 0 {table_half:.6g}" contype="1" conaffinity="6"
          rgba="0.6 0.45 0.3 1"/>
    <camera name="scene_camera" pos="{cx + 0.75:.6g} 0.45 {cz + 0.35:.6g}"
            xyaxes="-0.51 0.86 0 -0.3 -0.18 0.94" fovy="55"/>
{rubiks_cube_mjcf("cube", cfg.cube_position, dynamic_stickers=True)}
  </worldbody>
</mujoco>
"""
        scene = mujoco.MjSpec.from_string(xml)
        robot, self._task.gripper = self._task._robot_spec()
        scene.attach(robot, frame=scene.worldbody.add_frame(), prefix="")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Attaching a spec with an empty prefix")
            mj_model = scene.compile()
        self._task._calibrate_gripper(mj_model)
        cube = np.asarray(cfg.cube_position)
        self._task._left_hold_q = _solve_arm_ik(
            mj_model,
            "left",
            *self._task.tcp_target(
                "left", cube + np.asarray(_LEFT_BODY_GRASP), _LEFT_BODY_GRIPPER
            ),
            _LEFT_NOMINAL_Q,
        )
        self._task._right_pregrasp_q = _solve_arm_ik(
            mj_model,
            "right",
            *self._task.tcp_target(
                "right",
                cube + np.asarray(_RIGHT_U_GRASP) + np.array([0.0, 0.0, 0.055]),
                _RIGHT_U_GRIPPER,
            ),
            _RIGHT_NOMINAL_Q,
        )
        return mj_model

    def reset(self, cube_state: CubeState | None = None) -> None:
        """Reset robot to hold / pregrasp (optionally seed-randomized) and initialize cube."""
        import mujoco

        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.visual_sync.set_twist_face("U")
        cfg = self.config
        if not cfg.randomize_reset:
            self.initial_holder = "left"
            cube_pos = np.asarray(cfg.cube_position, dtype=np.float64)
            self.nominal_cube_position = cube_pos.copy()
            q_arm = np.concatenate(
                [self._task._left_hold_q, self._task._right_pregrasp_q]
            )
            grip_init = np.array(
                [self.gripper.to_joint(self.hold_opening), self.gripper.to_joint(1.0)]
            )
            grip_ctrl = np.array(
                [
                    self.gripper.to_joint(max(0.0, self.hold_opening - _HOLD_SQUEEZE)),
                    self.gripper.to_joint(1.0),
                ]
            )
        else:
            rng = np.random.default_rng(self.seed)
            holder = (
                ("right" if (self.seed % 2 == 1) else "left")
                if cfg.randomize_holder
                else "left"
            )
            self.initial_holder = holder
            pos_noise = np.asarray(cfg.reset_cube_pos_noise, dtype=np.float64)
            delta_xyz = rng.uniform(-pos_noise, pos_noise)
            cube_pos = np.asarray(cfg.cube_position, dtype=np.float64) + delta_xyz
            self.nominal_cube_position = cube_pos.copy()
            finger_slip = float(
                rng.uniform(-cfg.cube_reset_noise, cfg.cube_reset_noise)
            )
            hold_base = cube_pos - np.array([0.0, finger_slip, 0.0], dtype=np.float64)
            top_pregrasp_pt = cube_pos + np.array(
                [0.0, 0.0, _LAYER_GRASP_OFFSET + 0.055], dtype=np.float64
            )
            q_noise = rng.uniform(
                -cfg.right_reset_noise, cfg.right_reset_noise, size=ARM_DOF
            )
            if holder == "left":
                q_left = _solve_arm_ik(
                    self.mj_model,
                    "left",
                    *self.tcp_target(
                        "left",
                        hold_base + np.asarray(_LEFT_BODY_GRASP),
                        _LEFT_BODY_GRIPPER,
                    ),
                    _LEFT_NOMINAL_Q,
                )
                q_right_base = _solve_arm_ik(
                    self.mj_model,
                    "right",
                    *self.tcp_target("right", top_pregrasp_pt, _RIGHT_U_GRIPPER),
                    _RIGHT_NOMINAL_Q,
                )
                q_right = np.clip(
                    q_right_base + q_noise,
                    self._q_low[ARM_DOF:],
                    self._q_high[ARM_DOF:],
                )
                grip_init = np.array(
                    [
                        self.gripper.to_joint(self.hold_opening),
                        self.gripper.to_joint(1.0),
                    ]
                )
                grip_ctrl = np.array(
                    [
                        self.gripper.to_joint(
                            max(0.0, self.hold_opening - _HOLD_SQUEEZE)
                        ),
                        self.gripper.to_joint(1.0),
                    ]
                )
            else:
                q_right = _solve_arm_ik(
                    self.mj_model,
                    "right",
                    *self.tcp_target(
                        "right",
                        hold_base + np.asarray(_RIGHT_BODY_GRASP),
                        _RIGHT_BODY_GRIPPER,
                    ),
                    _RIGHT_NOMINAL_Q,
                )
                q_left_base = _solve_arm_ik(
                    self.mj_model,
                    "left",
                    *self.tcp_target("left", top_pregrasp_pt, _LEFT_U_GRIPPER),
                    _LEFT_NOMINAL_Q,
                )
                q_left = np.clip(
                    q_left_base + q_noise,
                    self._q_low[:ARM_DOF],
                    self._q_high[:ARM_DOF],
                )
                grip_init = np.array(
                    [
                        self.gripper.to_joint(1.0),
                        self.gripper.to_joint(self.hold_opening),
                    ]
                )
                grip_ctrl = np.array(
                    [
                        self.gripper.to_joint(1.0),
                        self.gripper.to_joint(
                            max(0.0, self.hold_opening - _HOLD_SQUEEZE)
                        ),
                    ]
                )
            q_arm = np.concatenate([q_left, q_right])
            if cube_state is None:
                s_min, s_max = cfg.reset_scramble_range
                n_scram = int(rng.integers(s_min, s_max + 1))
                scram_seed = int(rng.integers(0, 2**31 - 1))
                cube_state, _ = CubeState.random_scramble(n_scram, seed=scram_seed)

        self.mj_data.qpos[self._arm_qadr] = q_arm
        self.mj_data.qpos[self._grip_qadr] = grip_init
        for side, adr, c0, c1 in self._couplings:
            self.mj_data.qpos[adr] = c0 + c1 * grip_init[side]
        self.mj_data.qpos[self._cube_pos_slice] = cube_pos
        self.mj_data.qpos[self._cube_quat_slice] = np.array([1.0, 0.0, 0.0, 0.0])
        self.mj_data.qvel[:] = 0.0
        self.mj_data.ctrl[self._arm_ctrl] = q_arm
        self.mj_data.ctrl[self._grip_ctrl] = grip_ctrl
        self.mj_data.qfrc_applied[:] = 0.0
        self.mechanism.reset(torch.tensor([0]))
        if cube_state is None:
            cube_state = CubeState()
        self.visual_sync.set_state(cube_state, self.mj_data.qpos)
        mujoco.mj_forward(self.mj_model, self.mj_data)
        self._step_counter = 0
        self.frames.clear()

    def step_control(
        self, arm_q_target: np.ndarray, grip_opening_target: np.ndarray
    ) -> None:
        """Apply joint + gripper targets and step physics for ``physics_substeps``."""
        import mujoco

        arm_q_target = np.clip(arm_q_target, self._q_low, self._q_high)
        grip_opening_target = np.clip(grip_opening_target, 0.0, 1.0)
        self.mj_data.ctrl[self._arm_ctrl] = arm_q_target
        self.mj_data.ctrl[self._grip_ctrl] = np.array(
            [
                self.gripper.to_joint(float(grip_opening_target[0])),
                self.gripper.to_joint(float(grip_opening_target[1])),
            ]
        )
        for _ in range(self.config.physics_substeps):
            ang = torch.as_tensor(
                self.mj_data.qpos[self._face_qadr], dtype=torch.float32
            ).unsqueeze(0)
            vel = torch.as_tensor(
                self.mj_data.qvel[self._face_dadr], dtype=torch.float32
            ).unsqueeze(0)
            if self.freeze_faces:
                torques = (-50.0 * ang - 0.5 * vel)[0].numpy()
            else:
                torques = self.mechanism.update(ang, vel)[0].numpy()
            self.mj_data.qfrc_applied[self._face_dadr] = torques
            mujoco.mj_step(self.mj_model, self.mj_data)
        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.visual_sync.sync(self.mj_data.qpos)
        self._step_counter += 1
        if self.record_frames and (self._step_counter % self.frame_stride == 0):
            self.frames.append(self.render_frame())

    def render_frame(self, camera_name: str = "scene_camera") -> np.ndarray:
        """Render an RGB uint8 frame from ``camera_name``."""
        import mujoco

        if self._renderer is None:
            self.mj_model.vis.global_.offwidth = max(
                self.mj_model.vis.global_.offwidth, self._render_width
            )
            self.mj_model.vis.global_.offheight = max(
                self.mj_model.vis.global_.offheight, self._render_height
            )
            self._renderer = mujoco.Renderer(
                self.mj_model, height=self._render_height, width=self._render_width
            )
            self._render_camera = mujoco.MjvCamera()
            self._render_camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self._render_camera.fixedcamid = self.mj_model.camera(camera_name).id
        self._renderer.update_scene(self.mj_data, camera=self._render_camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        """Release the MuJoCo renderer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def cube_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return current cube world position and 3x3 rotation matrix."""
        pos = self.mj_data.qpos[self._cube_pos_slice].copy()
        w, x, y, z = self.mj_data.qpos[self._cube_quat_slice]
        rot = Rotation.from_quat([x, y, z, w]).as_matrix()
        return pos, rot

    def pad_midpoint(self, side_idx: int) -> np.ndarray:
        """Return world position of the finger pads' midpoint for ``side_idx``."""
        p0 = self.mj_data.site_xpos[self._pad_sites[side_idx, 0]]
        p1 = self.mj_data.site_xpos[self._pad_sites[side_idx, 1]]
        return 0.5 * (p0 + p1)

    def gripper_world_mat(self, side: str) -> np.ndarray:
        """Return the 3x3 world rotation matrix of ``side``'s gripper frame."""
        side_idx = 0 if side == "left" else 1
        tcp_mat = self.mj_data.site_xmat[self._tcp_sites[side_idx]].reshape(3, 3)
        w, x, y, z = r2_arm_geometry(side).tcp_quat
        tcp_in_gripper = Rotation.from_quat([x, y, z, w]).as_matrix()
        return tcp_mat @ tcp_in_gripper.T

    def pad_width(self, side_idx: int) -> float:
        """Return distance in metres between the two finger pads."""
        p0 = self.mj_data.site_xpos[self._pad_sites[side_idx, 0]]
        p1 = self.mj_data.site_xpos[self._pad_sites[side_idx, 1]]
        return float(np.linalg.norm(p0 - p1))

    def arm_qpos(self) -> np.ndarray:
        """Return current 14-DoF arm joint positions."""
        return self.mj_data.qpos[self._arm_qadr].copy()

    def face_angles(self) -> np.ndarray:
        """Return current 6 face hinge angles in radians."""
        return self.mj_data.qpos[self._face_qadr].copy()

    def tcp_target(
        self, side: str, grip_point: np.ndarray, gripper_columns: tuple
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute TCP position and rotation matrix for a target grip midpoint."""
        return self._task.tcp_target(side, grip_point, gripper_columns)


class R2CubePrimitives:
    """Closed-loop dual-arm manipulation primitives on :class:`R2CubeSimEnv`.

    Supports symmetric holding (``holder`` in ``{"left", "right"}``):
      * While ``holder == "left"``, the right hand can twist both ``U`` (top,
        ``+z``) and ``R`` (right side, ``-y``) without any handoff.
      * While ``holder == "right"``, the left hand can twist both ``U`` (top,
        ``+z``) and ``L`` (left side, ``+y``) without any handoff.
      * ``switch_holder()`` swaps the holding hand in 1 handoff (0 deg rotation).
      * ``reorient_handoff(axis, quarter_turns)`` rotates the whole cube 90 deg
        and transfers the hold to the opposite hand in 1 handoff.
    """

    def __init__(self, env: R2CubeSimEnv) -> None:
        self.env = env
        self.stats = StepStats()
        self.hold_cmd = max(0.0, env.hold_opening - _HOLD_SQUEEZE)
        self.handoff_open_cmd = min(1.0, env.hold_opening + 0.22)
        self.open_cmd = 1.0
        self._left_q = env.arm_qpos()[:ARM_DOF].copy()
        self._right_q = env.arm_qpos()[ARM_DOF:].copy()
        self.holder: str = getattr(env, "initial_holder", "left")
        if self.holder == "left":
            self._left_grip = self.hold_cmd
            self._right_grip = self.open_cmd
        else:
            self._left_grip = self.open_cmd
            self._right_grip = self.hold_cmd
        self._nominal_pos = getattr(
            env,
            "nominal_cube_position",
            np.asarray(env.config.cube_position, dtype=np.float64),
        ).copy()
        self.free_park: str = "top"

    @property
    def free_side(self) -> str:
        """Return the arm that is currently free to twist or receive."""
        return "right" if self.holder == "left" else "left"

    def _get_arm_q(self, side: str) -> np.ndarray:
        return self._left_q.copy() if side == "left" else self._right_q.copy()

    def _step_arm(
        self,
        side: str,
        q_target: np.ndarray | None = None,
        grip: float | None = None,
        steps: int = 12,
    ) -> None:
        if side == "left":
            self._step_to(left_q=q_target, left_grip=grip, steps=steps)
        else:
            self._step_to(right_q=q_target, right_grip=grip, steps=steps)

    def _step_to(
        self,
        left_q: np.ndarray | None = None,
        right_q: np.ndarray | None = None,
        left_grip: float | None = None,
        right_grip: float | None = None,
        steps: int = 15,
    ) -> None:
        q_l0 = self._left_q.copy()
        q_r0 = self._right_q.copy()
        q_l1 = q_l0 if left_q is None else np.asarray(left_q, dtype=np.float64)
        q_r1 = q_r0 if right_q is None else np.asarray(right_q, dtype=np.float64)
        g_l = self._left_grip if left_grip is None else float(left_grip)
        g_r = self._right_grip if right_grip is None else float(right_grip)
        for i in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            q_cmd = np.concatenate(
                [(1 - alpha) * q_l0 + alpha * q_l1, (1 - alpha) * q_r0 + alpha * q_r1]
            )
            self.env.step_control(q_cmd, np.array([g_l, g_r]))
            self.stats.control_steps += 1
        self._left_q = q_l1
        self._right_q = q_r1
        self._left_grip = g_l
        self._right_grip = g_r

    def _hold_settle(self, steps: int = 6) -> None:
        self._step_to(steps=steps)

    def _ik(
        self,
        side: str,
        grip_point: np.ndarray,
        gripper_cols: tuple,
        q_seed: np.ndarray,
        allow_restarts: bool = True,
        strict: bool = True,
    ) -> np.ndarray:
        tp, tm = self.env.tcp_target(side, grip_point, gripper_cols)
        q, ep, er = _dls_ik(self.env.mj_model, side, tp, tm, q_seed)
        if ep < 1e-3 and er < 1e-2:
            return q
        if not allow_restarts:
            if ep < 5e-3 and er < 0.08:
                return q
            raise RuntimeError(
                f"{side} continuous IK residual too high: {ep*1000:.2f} mm, {math.degrees(er):.2f} deg"
            )
        if not strict and ep < 8e-3 and er < 0.12:
            return q
        try:
            return _solve_arm_ik(self.env.mj_model, side, tp, tm, q_seed, restarts=96)
        except ValueError:
            if not strict and ep < 0.025 and er < 0.30:
                return q
            raise

    def _follow_tcp_arc(
        self,
        side: str,
        grip_fn: Callable[[float], tuple[np.ndarray, tuple]],
        steps: int = 20,
    ) -> None:
        """Continuously track a smooth TCP path with joint-continuous DLS IK."""
        q = self._get_arm_q(side)
        for i in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            gp, gcols = grip_fn(alpha)
            q = self._ik(side, gp, gcols, q, allow_restarts=False)
            if side == "left":
                self.env.step_control(
                    np.concatenate([q, self._right_q]),
                    np.array([self._left_grip, self._right_grip]),
                )
                self._left_q = q
            else:
                self.env.step_control(
                    np.concatenate([self._left_q, q]),
                    np.array([self._left_grip, self._right_grip]),
                )
                self._right_q = q
            self.stats.control_steps += 1

    def _wait_unlocked(self, max_steps: int = 25) -> None:
        for _ in range(max_steps):
            if int(self.env.mechanism.active_axis[0]) == RubiksCubeMechanism.NO_AXIS:
                return
            self._step_to(steps=1)

    def _check_not_dropped(self) -> None:
        pos, _ = self.env.cube_pose()
        if pos[2] < self._nominal_pos[2] - self.env.config.drop_height:
            raise RuntimeError(
                f"Cube dropped to z={pos[2]:.3f} m (nominal {self._nominal_pos[2]:.3f} m)."
            )

    @staticmethod
    def _u_gripper(side: str) -> tuple:
        return _RIGHT_U_GRIPPER if side == "right" else _LEFT_U_GRIPPER

    @staticmethod
    def _body_gripper(side: str) -> tuple:
        return _RIGHT_BODY_GRIPPER if side == "right" else _LEFT_BODY_GRIPPER

    @staticmethod
    def _body_grasp(side: str) -> np.ndarray:
        return np.asarray(
            _RIGHT_BODY_GRASP if side == "right" else _LEFT_BODY_GRASP,
            dtype=np.float64,
        )

    def _park_pose(self, side: str, which: str) -> tuple[np.ndarray, tuple]:
        y_sign = -1.0 if side == "right" else 1.0
        if which == "top":
            return (
                self._nominal_pos + np.array([0.0, 0.0, _LAYER_GRASP_OFFSET + 0.055]),
                self._u_gripper(side),
            )
        if which == "clear":
            return (
                self._nominal_pos + np.array([0.0, y_sign * 0.085, 0.085]),
                self._u_gripper(side),
            )
        if which == "side":
            return (
                self._nominal_pos
                + np.array([0.0, y_sign * (_LAYER_GRASP_OFFSET + 0.036), 0.0]),
                self._body_gripper(side),
            )
        raise ValueError(f"Unknown park pose {which!r}.")

    def _move_free_to_park(self, target_park: str, grip: float | None = None) -> None:
        """Transition the currently free arm cleanly between ``top`` and ``side`` parks."""
        side = self.free_side
        g = self.open_cmd if grip is None else grip
        if self.free_park != target_park:
            c_pos, c_cols = self._park_pose(side, "clear")
            q_clear = self._ik(side, c_pos, c_cols, self._get_arm_q(side), strict=False)
            self._step_arm(side, q_clear, grip=g, steps=11)
        p_pos, p_cols = self._park_pose(side, target_park)
        q_park = self._ik(
            side, p_pos, p_cols, self._get_arm_q(side), strict=(target_park == "top")
        )
        self._step_arm(side, q_park, grip=g, steps=11)
        self.free_park = target_park

    def _recenter_cube_to_nominal_hold(self) -> None:
        """Move the active holding hand (compensating finger-pad slip) to keep cube centered."""
        pos, _ = self.env.cube_pose()
        err = self._nominal_pos - pos
        if float(np.linalg.norm(err)) > 0.004:
            h = self.holder
            h_idx = 0 if h == "left" else 1
            cur_pad = self.env.pad_midpoint(h_idx)
            nom_pad = self._nominal_pos + self._body_grasp(h)
            desired_pad = cur_pad + err
            offset = np.clip(desired_pad - nom_pad, -0.022, 0.022)
            q_nom = self._ik(
                h,
                nom_pad + offset,
                self._body_gripper(h),
                self._get_arm_q(h),
                strict=False,
            )
            self._step_arm(h, q_nom, steps=14)

    def _solve_verified_twist_start(
        self,
        side: str,
        grasp_pt: np.ndarray,
        cols_fn: Callable[[float], tuple],
        start_deg: float,
        over_end_deg: float,
    ) -> np.ndarray:
        """Find a start IK configuration guaranteed to track ``start_deg -> over_end_deg`` smoothly."""
        geo = r2_arm_geometry(side)
        cur_q = self._get_arm_q(side)
        nom_q = _RIGHT_NOMINAL_Q if side == "right" else _LEFT_NOMINAL_Q
        nom_z = nom_q.copy()
        nom_z[6] = 0.0
        rng = np.random.default_rng(0)
        seeds = [cur_q, nom_q, nom_z] + [
            rng.uniform(geo.limits_low, geo.limits_high) for _ in range(64)
        ]
        tp0, tm0 = self.env.tcp_target(side, grasp_pt, cols_fn(start_deg))
        valid_starts: list[np.ndarray] = []
        for seed in seeds:
            q0, ep0, er0 = _dls_ik(self.env.mj_model, side, tp0, tm0, seed)
            if ep0 > 5e-4 or er0 > 5e-3:
                continue
            q_chk = q0.copy()
            arc_ok = True
            for step_chk in (0.33, 0.67, 1.0):
                deg_chk = start_deg + (over_end_deg - start_deg) * step_chk
                tpc, tmc = self.env.tcp_target(side, grasp_pt, cols_fn(deg_chk))
                q_chk, epc, erc = _dls_ik(self.env.mj_model, side, tpc, tmc, q_chk)
                if epc > 2e-3 or erc > 2e-2:
                    arc_ok = False
                    break
            if arc_ok:
                valid_starts.append(q0)
        if valid_starts:
            return min(valid_starts, key=lambda q: float(np.linalg.norm(q - cur_q)))
        return self._ik(side, grasp_pt, cols_fn(start_deg), cur_q)

    def _execute_layer_twist(
        self,
        twister: str,
        face_idx: int,
        grasp_local: np.ndarray,
        axis_local: np.ndarray,
        base_gripper_cols: tuple,
        start_deg: float,
        quarter_turns: int,
        park_kind: str,
    ) -> None:
        """Shared closed-loop execution for a 90-degree top or side layer twist."""
        self._check_not_dropped()
        self._move_free_to_park(park_kind, grip=self.open_cmd)

        cube_pos, cube_rot = self.env.cube_pose()
        grasp_pt = cube_pos + cube_rot @ grasp_local
        spin_axis = axis_local.astype(np.float64)
        hover_dist = 0.050 if park_kind == "top" else 0.034
        hover_pt = grasp_pt + spin_axis * hover_dist
        base_mat = np.asarray(base_gripper_cols, dtype=np.float64).T

        def cols_at(deg: float) -> tuple:
            r_spin = Rotation.from_rotvec(math.radians(deg) * spin_axis).as_matrix()
            return _mat_to_cols(r_spin @ base_mat)

        over_end_deg = start_deg + 94.0 * quarter_turns

        # 1. Solve branch-verified grasp IK first, then derive hover on the same branch.
        q_grasp_verified = self._solve_verified_twist_start(
            twister, grasp_pt, cols_at, start_deg, over_end_deg
        )
        q_hover = self._ik(
            twister, hover_pt, cols_at(start_deg), q_grasp_verified, strict=False
        )
        self._step_arm(twister, q_hover, grip=self.open_cmd, steps=12)
        q_grasp = self._ik(
            twister, grasp_pt, cols_at(start_deg), q_hover
        )
        self._step_arm(twister, q_grasp, steps=11)
        self._step_arm(twister, grip=self.hold_cmd, steps=10)

        # 2. Continuous twist with slight over-travel, stopping once inside 90-deg detent.
        ang_before = float(self.env.face_angles()[face_idx])
        early_stop_rad = math.radians(87.5)
        q_cur = self._get_arm_q(twister)
        steps = 24
        for i in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            deg = start_deg + (over_end_deg - start_deg) * alpha
            q_cur = self._ik(
                twister, grasp_pt, cols_at(deg), q_cur, allow_restarts=False
            )
            if twister == "left":
                self.env.step_control(
                    np.concatenate([q_cur, self._right_q]),
                    np.array([self._left_grip, self._right_grip]),
                )
                self._left_q = q_cur
            else:
                self.env.step_control(
                    np.concatenate([self._left_q, q_cur]),
                    np.array([self._left_grip, self._right_grip]),
                )
                self._right_q = q_cur
            self.stats.control_steps += 1
            if abs(float(self.env.face_angles()[face_idx]) - ang_before) >= early_stop_rad:
                end_deg = deg
                break
        else:
            end_deg = over_end_deg
        self._hold_settle(steps=6)

        # 3. Release and verify snap.
        self._step_arm(twister, grip=self.open_cmd, steps=10)
        self._wait_unlocked(max_steps=25)

        ang_after = float(self.env.face_angles()[face_idx])
        delta = ang_after - ang_before
        target_delta = quarter_turns * (math.pi / 2.0)
        if abs(delta - target_delta) > self.env.config.goal_tolerance:
            self.stats.retries += 1
            cube_pos, cube_rot = self.env.cube_pose()
            grasp_pt = cube_pos + cube_rot @ grasp_local
            spin_axis = axis_local.astype(np.float64)
            base_mat = np.asarray(base_gripper_cols, dtype=np.float64).T

            def retry_cols(deg: float) -> tuple:
                r_spin = Rotation.from_rotvec(math.radians(deg) * spin_axis).as_matrix()
                return _mat_to_cols(r_spin @ base_mat)

            remain_deg = math.degrees(target_delta - delta)
            re_start = start_deg
            re_end = start_deg + remain_deg * 1.12
            q_re_hov = self._ik(
                twister,
                grasp_pt + spin_axis * hover_dist,
                retry_cols(re_start),
                self._get_arm_q(twister),
                strict=False,
            )
            self._step_arm(twister, q_re_hov, steps=10)
            q_re = self._ik(
                twister, grasp_pt, retry_cols(re_start), self._get_arm_q(twister)
            )
            self._step_arm(twister, q_re, steps=10)
            self._step_arm(twister, grip=self.hold_cmd, steps=10)
            q_cur = self._get_arm_q(twister)
            for i in range(1, 19):
                alpha = 0.5 * (1.0 - math.cos(math.pi * i / 18))
                deg = re_start + (re_end - re_start) * alpha
                q_cur = self._ik(
                    twister, grasp_pt, retry_cols(deg), q_cur, allow_restarts=False
                )
                if twister == "left":
                    self.env.step_control(
                        np.concatenate([q_cur, self._right_q]),
                        np.array([self._left_grip, self._right_grip]),
                    )
                    self._left_q = q_cur
                else:
                    self.env.step_control(
                        np.concatenate([self._left_q, q_cur]),
                        np.array([self._left_grip, self._right_grip]),
                    )
                    self._right_q = q_cur
                self.stats.control_steps += 1
                if (
                    abs(float(self.env.face_angles()[face_idx]) - ang_before)
                    >= early_stop_rad
                ):
                    end_deg = deg
                    break
            else:
                end_deg = re_end
            self._step_arm(twister, grip=self.open_cmd, steps=10)
            self._wait_unlocked(max_steps=25)

        self.env.visual_sync.commit_snaps(
            self.env.mj_data.qpos, self.env.mj_data.qvel
        )
        self.env.visual_sync.set_twist_face("U")

        # 4. Retract straight out along spin_axis, then return to park_kind.
        cube_pos, cube_rot = self.env.cube_pose()
        spin_axis = axis_local.astype(np.float64)
        retract_pt = cube_pos + cube_rot @ grasp_local + spin_axis * hover_dist
        retract_cols = _mat_to_cols(
            Rotation.from_rotvec(math.radians(end_deg) * spin_axis).as_matrix()
            @ np.asarray(base_gripper_cols, dtype=np.float64).T
        )
        try:
            q_lift = self._ik(
                twister, retract_pt, retract_cols, self._get_arm_q(twister), strict=False
            )
            self._step_arm(twister, q_lift, steps=10)
        except ValueError:
            pass
        p_pos, p_cols = self._park_pose(twister, park_kind)
        q_park = self._ik(
            twister, p_pos, p_cols, self._get_arm_q(twister), strict=(park_kind == "top")
        )
        self._step_arm(twister, q_park, grip=self.open_cmd, steps=11)
        self.free_park = park_kind
        self._recenter_cube_to_nominal_hold()
        self.stats.twists_executed += 1

    def twist_top(self, quarter_turns: int, pinch_axis: str = "x") -> None:
        """Twist the world-top layer ``U`` (``+z``) using whichever arm is free."""
        del pinch_axis
        if quarter_turns == 0:
            return
        if abs(quarter_turns) == 2:
            sign = 1 if quarter_turns > 0 else -1
            self.twist_top(sign)
            self.twist_top(sign)
            return
        if quarter_turns not in (-1, 1):
            raise ValueError(f"quarter_turns must be -1, 1, or ±2, got {quarter_turns}.")

        twister = self.free_side
        self.env.visual_sync.set_twist_face("U")
        self._execute_layer_twist(
            twister=twister,
            face_idx=FACE_NAMES.index("U"),
            grasp_local=np.array([0.0, 0.0, _LAYER_GRASP_OFFSET]),
            axis_local=np.array([0.0, 0.0, 1.0]),
            base_gripper_cols=self._u_gripper(twister),
            start_deg=0.0,
            quarter_turns=quarter_turns,
            park_kind="top",
        )
        self.stats.top_twists_executed += 1

    def twist_side(self, quarter_turns: int) -> None:
        """Twist the outer side layer (``R`` at ``-y`` when left holds; ``L`` at ``+y`` when right holds)."""
        if quarter_turns == 0:
            return
        if abs(quarter_turns) == 2:
            sign = 1 if quarter_turns > 0 else -1
            self.twist_side(sign)
            self.twist_side(sign)
            return
        if quarter_turns not in (-1, 1):
            raise ValueError(f"quarter_turns must be -1, 1, or ±2, got {quarter_turns}.")

        twister = self.free_side
        if twister == "right":
            face_name = "R"
            grasp_local = np.array([0.0, -_LAYER_GRASP_OFFSET, 0.0])
            axis_local = np.array([0.0, -1.0, 0.0])
            start_deg = -90.0 if quarter_turns > 0 else 0.0
        else:
            face_name = "L"
            grasp_local = np.array([0.0, _LAYER_GRASP_OFFSET, 0.0])
            axis_local = np.array([0.0, 1.0, 0.0])
            start_deg = 0.0 if quarter_turns > 0 else 90.0

        self.env.visual_sync.set_twist_face(face_name)
        self._execute_layer_twist(
            twister=twister,
            face_idx=FACE_NAMES.index(face_name),
            grasp_local=grasp_local,
            axis_local=axis_local,
            base_gripper_cols=self._body_gripper(twister),
            start_deg=start_deg,
            quarter_turns=quarter_turns,
            park_kind="side",
        )
        self.stats.side_twists_executed += 1

    def _clamped_tilt_correction(
        self, target_rot: np.ndarray, actual_rot: np.ndarray, max_corr_deg: float = 10.0
    ) -> np.ndarray:
        """Compute rotation ``target_rot @ actual_rot.T`` with residual slip clamped for IK safety."""
        # Decompose actual_rot relative to identity (residual slip before reorient)
        slip_rv = Rotation.from_matrix(actual_rot).as_rotvec()
        slip_mag = float(np.linalg.norm(slip_rv))
        max_rad = math.radians(max_corr_deg)
        if slip_mag > max_rad and slip_mag > 1e-8:
            slip_rv = slip_rv * (max_rad / slip_mag)
        clamped_actual = Rotation.from_rotvec(slip_rv).as_matrix()
        return target_rot @ clamped_actual.T

    def switch_holder(self) -> None:
        """Swap the holding hand (``left <-> right``) in a single handoff, actively leveling slip."""
        self._check_not_dropped()
        self.env.visual_sync.set_twist_face("U")
        self.env.freeze_faces = True
        try:
            old_h = self.holder
            new_h = self.free_side
            old_idx = 0 if old_h == "left" else 1
            self._move_free_to_park("side", grip=self.handoff_open_cmd)

            # Actively cancel any small angular slip in old_h before new_h clamps level.
            cube_pos, cube_rot0 = self.env.cube_pose()
            slip_mag = float(np.linalg.norm(Rotation.from_matrix(cube_rot0).as_rotvec()))
            if slip_mag > math.radians(1.2):
                r_corr = self._clamped_tilt_correction(np.eye(3), cube_rot0)
                corr_rv = Rotation.from_matrix(r_corr).as_rotvec()
                start_gp = self.env.pad_midpoint(old_idx) - cube_pos
                start_mat = self.env.gripper_world_mat(old_h)
                self._follow_tcp_arc(
                    old_h,
                    lambda a: (
                        cube_pos + Rotation.from_rotvec(corr_rv * a).as_matrix() @ start_gp,
                        _mat_to_cols(Rotation.from_rotvec(corr_rv * a).as_matrix() @ start_mat),
                    ),
                    steps=10,
                )
                self._hold_settle(steps=4)

            cube_pos, _ = self.env.cube_pose()
            q_grab = self._ik(
                new_h,
                cube_pos + self._body_grasp(new_h),
                self._body_gripper(new_h),
                self._get_arm_q(new_h),
            )
            self._step_arm(new_h, q_grab, steps=11)
            self._step_arm(new_h, grip=self.hold_cmd, steps=10)

            # Old holder opens and backs out to side park.
            self._step_arm(old_h, grip=self.handoff_open_cmd, steps=10)
            p_pos, p_cols = self._park_pose(old_h, "side")
            q_out = self._ik(old_h, p_pos, p_cols, self._get_arm_q(old_h), strict=False)
            self._step_arm(old_h, q_out, grip=self.open_cmd, steps=11)
            self.holder = new_h
            self.free_park = "side"
        finally:
            self.env.freeze_faces = False
            self.env.mechanism.reset(torch.tensor([0]))

        self._recenter_cube_to_nominal_hold()
        self.stats.handoffs_executed += 1

    def reorient_handoff(self, axis: str, quarter_turns: int) -> None:
        """Rotate the whole cube 90 deg and transfer hold to the other hand in 1 handoff."""
        valid = (
            (self.holder == "left" and (axis, quarter_turns) in (("y", 1), ("x", 1)))
            or (self.holder == "right" and (axis, quarter_turns) in (("y", 1), ("x", -1)))
        )
        if not valid:
            raise ValueError(
                f"Unsupported 1-handoff reorient ({axis!r}, {quarter_turns}) for holder={self.holder!r}."
            )

        self._check_not_dropped()
        self.env.visual_sync.set_twist_face("U")
        old_h = self.holder
        new_h = self.free_side
        old_idx = 0 if old_h == "left" else 1
        self._move_free_to_park("side", grip=self.handoff_open_cmd)

        cube_pos, cube_rot0 = self.env.cube_pose()
        r_target_rot = Rotation.from_euler(
            axis, 90.0 * quarter_turns, degrees=True
        ).as_matrix()
        r_corr = self._clamped_tilt_correction(r_target_rot, cube_rot0)
        corr_rotvec = Rotation.from_matrix(r_corr).as_rotvec()

        self.env.freeze_faces = True
        try:
            start_gp = self.env.pad_midpoint(old_idx) - cube_pos
            start_mat = self.env.gripper_world_mat(old_h)

            def arc_fn(alpha: float) -> tuple[np.ndarray, tuple]:
                r_delta = Rotation.from_rotvec(corr_rotvec * alpha).as_matrix()
                return cube_pos + r_delta @ start_gp, _mat_to_cols(r_delta @ start_mat)

            self._follow_tcp_arc(old_h, arc_fn, steps=20)
            self._hold_settle(steps=5)

            # Receiving hand immediately slides in from side park and clamps level.
            cube_pos, _ = self.env.cube_pose()
            q_grab = self._ik(
                new_h,
                cube_pos + self._body_grasp(new_h),
                self._body_gripper(new_h),
                self._get_arm_q(new_h),
            )
            self._step_arm(new_h, q_grab, steps=11)
            self._step_arm(new_h, grip=self.hold_cmd, steps=10)

            # Rotating hand releases, retracts along its rotated palm axis (-z_grip), and parks at top.
            self._step_arm(old_h, grip=self.handoff_open_cmd, steps=10)
            end_mat = r_corr @ start_mat
            end_cols = _mat_to_cols(end_mat)
            palm_retract = -end_mat[:, 2] * 0.040
            out_pt = cube_pos + r_corr @ start_gp + palm_retract
            q_out = self._ik(old_h, out_pt, end_cols, self._get_arm_q(old_h), strict=False)
            self._step_arm(old_h, q_out, steps=10)

            if axis == "y":
                c_pos, c_cols = self._park_pose(old_h, "clear")
                q_c = self._ik(old_h, c_pos, c_cols, self._get_arm_q(old_h), strict=False)
                self._step_arm(old_h, q_c, grip=self.open_cmd, steps=11)
            t_pos, t_cols = self._park_pose(old_h, "top")
            q_top = self._ik(old_h, t_pos, t_cols, self._get_arm_q(old_h))
            self._step_arm(old_h, q_top, grip=self.open_cmd, steps=11)

            self.holder = new_h
            self.free_park = "top"
        finally:
            self.env.freeze_faces = False
            self.env.mechanism.reset(torch.tensor([0]))

        import mujoco

        _, rot_actual = self.env.cube_pose()
        r_disc = Rotation.from_euler(axis, 90.0 * quarter_turns, degrees=True).as_matrix()
        rot_residual = rot_actual @ r_disc.T
        qx, qy, qz, qw = Rotation.from_matrix(rot_residual).as_quat()
        self.env.mj_data.qpos[self.env._cube_quat_slice] = np.array([qw, qx, qy, qz])
        self.env.visual_sync.bake_discrete_rotation(axis, quarter_turns)
        mujoco.mj_forward(self.env.mj_model, self.env.mj_data)
        self.env.visual_sync.sync(self.env.mj_data.qpos)

        self._recenter_cube_to_nominal_hold()
        self.stats.reorients_executed += 1
        self.stats.handoffs_executed += 1

    def reorient(self, axis: str, quarter_turns: int) -> None:
        """Backward-compatible reorientation wrapper."""
        if self.holder == "left" and (axis, quarter_turns) in (("y", 1), ("x", 1)):
            self.reorient_handoff(axis, quarter_turns)
            return
        if self.holder == "right" and (axis, quarter_turns) in (("y", 1), ("x", -1)):
            self.reorient_handoff(axis, quarter_turns)
            return
        self.switch_holder()
        self.reorient_handoff(axis, quarter_turns)

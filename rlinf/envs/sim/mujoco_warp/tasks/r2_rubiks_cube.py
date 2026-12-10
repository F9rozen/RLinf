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

"""R2 dual-arm Rubik's cube task: hold, twist the top face 90 degrees, regrasp.

Each episode starts with the cube held in the left gripper by its middle
layer and the right gripper above it. The task has two phases:

0. **Twist.** The right gripper grasps the U (top) layer and turns it a
   quarter turn about the cube's vertical axis while the left hand holds
   the body. The phase ends when U rests at the goal angle and the axis
   lock has released.
1. **Regrasp.** The right gripper releases U, grasps the cube's middle
   layer from the right, and the left gripper lets go. The episode
   succeeds when the right hand alone holds the cube with U still at the
   goal angle.

Observations start with the 34 values of the R2 dataset state (arm joints,
waist and neck at zero, gripper openings with ``1`` open, and the left and
right TCP poses as ``xyz`` plus extrinsic ``xyz`` Euler angles in
``base_link``), followed by the task features listed in
:meth:`R2RubiksCubeTask.observe`. Actions follow the R2 dataset action
layout: left arm joints, left gripper, right arm joints, right gripper.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rlinf.envs.sim.mujoco_warp.task import TaskWrapper
from rlinf.envs.sim.mujoco_warp.tasks.r2_proxy import (
    ARM_SIDES,
    R2Gripper,
    r2_arm_geometry,
    r2_proxy_spec,
)
from rlinf.envs.sim.mujoco_warp.tasks.rubiks_cube import (
    CUBE_EDGE,
    FACE_NAMES,
    CubeMechanismConfig,
    RubiksCubeMechanism,
    rubiks_cube_mjcf,
    snap_error,
)
from rlinf.envs.sim.mujoco_warp.world import MjWarpWorld

__all__ = ["R2RubiksCubeConfig", "R2RubiksCubeTask"]

ARM_DOF = 7
ROBOT_STATE_DIM = 34
TASK_FEATURE_DIM = 22
_FACE_U = FACE_NAMES.index("U")

# Grasp points in the cube frame: the left and right hands hold the middle
# layer from +y and -y, and the right hand holds U from above.
_LEFT_BODY_GRASP = (0.0, 0.014, 0.0)
_RIGHT_BODY_GRASP = (0.0, -0.014, 0.0)
_RIGHT_U_GRASP = (0.0, 0.0, CUBE_EDGE / 3 + 0.003)
# Gripper orientations in the world frame as (x, y, z) columns: fingers
# slide along the gripper y axis, which stays on the cube's x axis.
_LEFT_BODY_GRIPPER = ((0, 0, 1), (-1, 0, 0), (0, -1, 0))
_RIGHT_BODY_GRIPPER = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
_RIGHT_U_GRIPPER = ((0, 1, 0), (1, 0, 0), (0, 0, -1))
# Median arm joints of the R2 cube dataset; IK picks the solution nearest them.
_LEFT_NOMINAL_Q = np.array([-1.05, 1.15, 0.15, -1.05, -0.9, 0.7, -0.65])
_RIGHT_NOMINAL_Q = np.array([-1.1, -0.65, 0.15, 0.9, -1.2, 0.3, 0.75])
# Finger pad distances bracketing a closed grip on the 57 mm cube.
_GRIP_WIDTH_RANGE = (CUBE_EDGE - 0.008, CUBE_EDGE + 0.003)
# How far past the cube, in opening units, a holding gripper is commanded.
_HOLD_SQUEEZE = 0.13


@dataclass
class R2RubiksCubeConfig:
    """Scene, control, and reward settings of the R2 Rubik's cube task.

    Attributes:
        action_mode: ``"absolute"`` takes joint targets in radians and gripper
            openings in ``[0, 1]`` (1 open), as R2 datasets record them.
            ``"delta"`` takes ``[-1, 1]`` per dimension: joint targets move by
            ``max_joint_step`` times the action, and the gripper opening is
            ``(action + 1) / 2``.
        max_joint_step: Largest joint-target change per step in ``delta`` mode.
        control_frequency: Policy rate in Hz; R2 datasets record at 30 Hz.
        physics_substeps: Physics steps per control step.
        robot_urdf: Path of a Robbyant R2 dual-gripper URDF to simulate, or
            ``None`` for the capsule proxy built from R2's kinematics.
        cube_position: Cube centre at reset in ``base_link``, in metres.
        table_height: Height of the table top in metres.
        turn_direction: ``1`` turns U counter-clockwise seen from above,
            ``-1`` clockwise.
        right_reset_noise: Half-width in radians of the uniform noise on the
            right arm's reset joints.
        cube_reset_noise: Half-width in metres of the uniform noise on where the
            left fingers hold the cube along the finger direction.
        goal_tolerance: Largest offset in radians of U from the goal angle that
            counts as turned.
        reach_tolerance: Distance in metres between the finger pads' midpoint
            and a grasp point within which a hand counts as at that point.
        release_distance: Left pad-midpoint distance in metres from its grasp point that
            counts as released, with the gripper open.
        drop_height: The episode terminates when the cube centre falls this far
            in metres below its reset height.
        success_bonus: Reward added on the step the task succeeds.
        terminate_on_success: Whether success ends the episode.
        mechanism: Face lock and detent parameters.
    """

    action_mode: str = "delta"
    max_joint_step: float = 0.05
    control_frequency: float = 30.0
    physics_substeps: int = 20
    robot_urdf: Optional[str] = None
    cube_position: tuple[float, float, float] = (0.42, 0.0, 1.15)
    table_height: float = 0.9
    turn_direction: int = 1
    right_reset_noise: float = 0.05
    cube_reset_noise: float = 0.003
    goal_tolerance: float = math.radians(5.0)
    reach_tolerance: float = 0.015
    release_distance: float = 0.05
    drop_height: float = 0.1
    success_bonus: float = 10.0
    terminate_on_success: bool = True
    randomize_reset: bool = False
    randomize_holder: bool = False
    reset_cube_pos_noise: tuple[float, float, float] = (0.008, 0.010, 0.010)
    reset_scramble_range: tuple[int, int] = (1, 20)
    mechanism: CubeMechanismConfig = field(default_factory=CubeMechanismConfig)

    def __post_init__(self) -> None:
        if isinstance(self.mechanism, Mapping):
            self.mechanism = CubeMechanismConfig(**self.mechanism)
        self.cube_position = tuple(float(v) for v in self.cube_position)
        self.reset_cube_pos_noise = tuple(
            float(v) for v in self.reset_cube_pos_noise
        )
        self.reset_scramble_range = (
            int(self.reset_scramble_range[0]),
            int(self.reset_scramble_range[1]),
        )
        if self.action_mode not in ("absolute", "delta"):
            raise ValueError(
                f"action_mode must be 'absolute' or 'delta', got {self.action_mode!r}."
            )
        if self.turn_direction not in (1, -1):
            raise ValueError(
                f"turn_direction must be 1 or -1, got {self.turn_direction}."
            )
        if len(self.cube_position) != 3:
            raise ValueError(
                f"cube_position must have 3 values, got {self.cube_position}."
            )
        if self.physics_substeps < 1 or self.control_frequency <= 0:
            raise ValueError(
                "Expected physics_substeps >= 1 and control_frequency > 0, got "
                f"{self.physics_substeps} and {self.control_frequency}."
            )


def _gripper_tcp_rotation(side: str, gripper_columns: tuple) -> np.ndarray:
    """Return the TCP rotation for a gripper frame given by its world columns."""
    w, x, y, z = r2_arm_geometry(side).tcp_quat
    tcp_in_gripper = Rotation.from_quat([x, y, z, w]).as_matrix()
    return np.asarray(gripper_columns, dtype=np.float64).T @ tcp_in_gripper


def _solve_arm_ik(
    mj_model: object,
    side: str,
    target_pos: np.ndarray,
    target_mat: np.ndarray,
    q_init: np.ndarray,
    restarts: int = 64,
) -> np.ndarray:
    """Solve the TCP pose of one R2 arm by damped least squares on the native model.

    The solve starts from ``q_init`` and from seeded random joint
    configurations, and returns the solution closest to ``q_init``, so the
    result is deterministic and stays near the nominal posture.
    """

    geo = r2_arm_geometry(side)
    rng = np.random.default_rng(0)
    seeds = [np.asarray(q_init, dtype=np.float64)] + [
        rng.uniform(geo.limits_low, geo.limits_high) for _ in range(restarts)
    ]
    best = (np.inf, 0.0, 0.0)
    solutions = []
    for seed in seeds:
        q, err_p, err_r = _dls_ik(mj_model, side, target_pos, target_mat, seed)
        if err_p < 1e-4 and err_r < 1e-3:
            solutions.append(q)
        best = min(best, (err_p + err_r * 0.1, err_p, err_r))
    if solutions:
        return min(solutions, key=lambda q: float(np.linalg.norm(q - seeds[0])))
    raise ValueError(
        f"The {side} arm cannot reach TCP {target_pos.tolist()}: IK stopped "
        f"{best[1] * 1000:.1f} mm and {math.degrees(best[2]):.1f} deg away."
    )


def _dls_ik(
    mj_model: object,
    side: str,
    target_pos: np.ndarray,
    target_mat: np.ndarray,
    q_init: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    import mujoco

    geo = r2_arm_geometry(side)
    data = mujoco.MjData(mj_model)
    qadr = [mj_model.joint(name).qposadr[0] for name in geo.joint_names]
    dadr = [mj_model.joint(name).dofadr[0] for name in geo.joint_names]
    site = mj_model.site(f"{side}_tcp").id
    q = np.asarray(q_init, dtype=np.float64).copy()
    jacp = np.zeros((3, mj_model.nv))
    jacr = np.zeros((3, mj_model.nv))
    for _ in range(500):
        data.qpos[qadr] = q
        mujoco.mj_kinematics(mj_model, data)
        mujoco.mj_comPos(mj_model, data)
        err_p = target_pos - data.site_xpos[site]
        cur = data.site_xmat[site].reshape(3, 3)
        err_r = Rotation.from_matrix(target_mat @ cur.T).as_rotvec()
        if np.linalg.norm(err_p) < 1e-4 and np.linalg.norm(err_r) < 1e-3:
            break
        mujoco.mj_jacSite(mj_model, data, jacp, jacr, site)
        jac = np.vstack([jacp[:, dadr], jacr[:, dadr]])
        err = np.concatenate([err_p, 0.5 * err_r])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
        q = np.clip(q + dq, geo.limits_low, geo.limits_high)
    return q, float(np.linalg.norm(err_p)), float(np.linalg.norm(err_r))


def _matrix_to_euler_xyz(mat: torch.Tensor) -> torch.Tensor:
    """Extrinsic ``xyz`` Euler angles of ``(..., 3, 3)`` rotations, as R2 reports TCPs."""
    roll = torch.atan2(mat[..., 2, 1], mat[..., 2, 2])
    pitch = torch.asin(torch.clamp(-mat[..., 2, 0], -1.0, 1.0))
    yaw = torch.atan2(mat[..., 1, 0], mat[..., 0, 0])
    return torch.stack([roll, pitch, yaw], dim=-1)


def _quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of ``(..., 4)`` ``wxyz`` quaternions."""
    w, x, y, z = quat.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*quat.shape[:-1], 3, 3)


class R2RubiksCubeTask(TaskWrapper):
    """Hold the cube, twist U a quarter turn, and hand the cube to the right gripper.

    Args:
        config: Task settings.
        seed: Seed mixed into the deterministic reset noise.
    """

    def __init__(self, config: R2RubiksCubeConfig, seed: int) -> None:
        self.config = config
        self.seed = int(seed)
        self._timestep = 1.0 / (config.control_frequency * config.physics_substeps)
        self._bound: MjWarpWorld | None = None

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    def _scene_xml(self) -> str:
        cfg = self.config
        cx, cy, cz = cfg.cube_position
        table_half = 0.5 * cfg.table_height
        return f"""
<mujoco model="r2_rubiks_cube">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{self._timestep:.8g}" integrator="implicitfast" cone="elliptic"
          impratio="10"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <size nconmax="96" njmax="512"/>
  <worldbody>
    <light pos="0.4 0 2.6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="3 3 0.1" contype="1" conaffinity="6"
          rgba="0.55 0.55 0.55 1"/>
    <geom name="table" type="box" size="0.3 0.45 {table_half:.6g}"
          pos="{cx + 0.1:.6g} 0 {table_half:.6g}" contype="1" conaffinity="6"
          rgba="0.6 0.45 0.3 1"/>
    <camera name="scene_camera" pos="{cx + 0.75:.6g} 0.45 {cz + 0.35:.6g}"
            xyaxes="-0.51 0.86 0 -0.3 -0.18 0.94" fovy="55"/>
{rubiks_cube_mjcf("cube", cfg.cube_position)}
  </worldbody>
</mujoco>
"""

    def _robot_spec(self) -> tuple[object, R2Gripper]:
        if self.config.robot_urdf is None:
            return r2_proxy_spec()
        from rlinf.envs.sim.mujoco_warp.tasks.r2_urdf import r2_urdf_spec

        return r2_urdf_spec(self.config.robot_urdf)

    def build_mj_model(self) -> object:
        """Compile the scene with its robot and solve the nominal arm poses of the reset."""
        import mujoco

        cfg = self.config
        scene = mujoco.MjSpec.from_string(self._scene_xml())
        robot, self.gripper = self._robot_spec()
        scene.attach(robot, frame=scene.worldbody.add_frame(), prefix="")
        with warnings.catch_warnings():
            # Robot names stay unprefixed so joints keep R2's names; the model is never saved.
            warnings.filterwarnings("ignore", "Attaching a spec with an empty prefix")
            mj_model = scene.compile()
        self._calibrate_gripper(mj_model)
        cube = np.asarray(cfg.cube_position)
        self._left_hold_q = _solve_arm_ik(
            mj_model,
            "left",
            *self.tcp_target(
                "left", cube + np.asarray(_LEFT_BODY_GRASP), _LEFT_BODY_GRIPPER
            ),
            _LEFT_NOMINAL_Q,
        )
        self._right_pregrasp_q = _solve_arm_ik(
            mj_model,
            "right",
            *self.tcp_target(
                "right",
                cube + np.asarray(_RIGHT_U_GRASP) + np.array([0.0, 0.0, 0.06]),
                _RIGHT_U_GRIPPER,
            ),
            _RIGHT_NOMINAL_Q,
        )
        return mj_model

    @staticmethod
    def _finger_couplings(
        mj_model: object, driver: int
    ) -> list[tuple[int, float, float]]:
        """Return ``(qpos address, offset, scale)`` of joints tied linearly to ``driver``."""
        import mujoco

        couplings = []
        for i in range(mj_model.neq):
            if (
                mj_model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
                and mj_model.eq_obj2id[i] == driver
            ):
                c0, c1 = mj_model.eq_data[i][:2]
                adr = int(mj_model.jnt_qposadr[mj_model.eq_obj1id[i]])
                couplings.append((adr, float(c0), float(c1)))
        return couplings

    def _calibrate_gripper(self, mj_model: object) -> None:
        """Find the finger joint that grips the cube and each side's pad midpoint in its TCP frame."""
        import mujoco

        data = mujoco.MjData(mj_model)

        def pose(side: str, joint: float) -> tuple[float, np.ndarray]:
            driver = mj_model.joint(self.gripper.joint.format(side=side)).id
            data.qpos[mj_model.jnt_qposadr[driver]] = joint
            for adr, c0, c1 in self._finger_couplings(mj_model, driver):
                data.qpos[adr] = c0 + c1 * joint
            mujoco.mj_kinematics(mj_model, data)
            pads = [data.site(f"{side}_pad_{f}").xpos for f in "ab"]
            tcp = data.site(f"{side}_tcp")
            mid = tcp.xmat.reshape(3, 3).T @ ((pads[0] + pads[1]) / 2 - tcp.xpos)
            return float(np.linalg.norm(pads[0] - pads[1])), mid

        lo, hi = 0.0, 1.0
        if pose("left", self.gripper.to_joint(hi))[0] < CUBE_EDGE:
            raise ValueError(
                f"Expected the open gripper to clear the {CUBE_EDGE * 1000:.0f} mm "
                f"cube, got {pose('left', self.gripper.to_joint(hi))[0] * 1000:.1f} mm."
            )
        for _ in range(40):
            mid_open = (lo + hi) / 2
            if pose("left", self.gripper.to_joint(mid_open))[0] > CUBE_EDGE:
                hi = mid_open
            else:
                lo = mid_open
        self.hold_opening = (lo + hi) / 2
        self._grip_offset = {
            side: pose(side, self.gripper.to_joint(self.hold_opening))[1]
            for side in ARM_SIDES
        }

    def tcp_target(
        self, side: str, grip_point: np.ndarray, gripper_columns: tuple
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the TCP pose that puts the finger pads' midpoint on ``grip_point``.

        Args:
            side: ``"left"`` or ``"right"``.
            grip_point: World position for the pads' midpoint when the gripper
                holds the cube.
            gripper_columns: World directions of the gripper frame's x, y, and z
                axes; the fingers close along y.

        Returns:
            TCP position and rotation matrix in the world frame.
        """
        rot = _gripper_tcp_rotation(side, gripper_columns)
        return np.asarray(grip_point) - rot @ self._grip_offset[side], rot

    def _bind(self, world: MjWarpWorld) -> None:
        """Cache index tensors and Warp views of the world this task drives."""
        import warp as wp

        if self._bound is world:
            return
        m = world.mj_model
        dev = world.device

        def qadr(name: str) -> int:
            return int(m.joint(name).qposadr[0])

        def dadr(name: str) -> int:
            return int(m.joint(name).dofadr[0])

        arm_names = [n for s in ARM_SIDES for n in r2_arm_geometry(s).joint_names]
        self._arm_qpos = torch.tensor([qadr(n) for n in arm_names], device=dev)
        self._arm_ctrl = torch.tensor(
            [m.actuator(f"{n}_servo").id for n in arm_names], device=dev
        )
        self._grip_ctrl = torch.tensor(
            [m.actuator(f"{s}_gripper_servo").id for s in ARM_SIDES], device=dev
        )
        drivers = [m.joint(self.gripper.joint.format(side=s)).id for s in ARM_SIDES]
        self._grip_qpos = torch.tensor(
            [int(m.jnt_qposadr[j]) for j in drivers], device=dev
        )
        couplings = [
            (side, adr, c0, c1)
            for side, driver in enumerate(drivers)
            for adr, c0, c1 in self._finger_couplings(m, driver)
        ]
        self._coupled_side = torch.tensor([c[0] for c in couplings], device=dev)
        self._coupled_qpos = torch.tensor([c[1] for c in couplings], device=dev)
        self._coupled_coef = torch.tensor(
            [c[2:] for c in couplings], dtype=torch.float32, device=dev
        ).reshape(-1, 2)
        self._pad_sites = torch.tensor(
            [[m.site(f"{s}_pad_{f}").id for f in "ab"] for s in ARM_SIDES], device=dev
        )
        self._face_qpos = torch.tensor(
            [qadr(f"cube_face_{f}") for f in FACE_NAMES], device=dev
        )
        self._face_dof = torch.tensor(
            [dadr(f"cube_face_{f}") for f in FACE_NAMES], device=dev
        )
        free = qadr("cube_free")
        self._cube_pos_slice = slice(free, free + 3)
        self._cube_quat_slice = slice(free + 3, free + 7)
        self._tcp_sites = torch.tensor(
            [m.site(f"{s}_tcp").id for s in ARM_SIDES], device=dev
        )
        low = np.concatenate([r2_arm_geometry(s).limits_low for s in ARM_SIDES]).astype(
            np.float32
        )
        high = np.concatenate(
            [r2_arm_geometry(s).limits_high for s in ARM_SIDES]
        ).astype(np.float32)
        self._q_low = torch.as_tensor(low, device=dev)
        self._q_high = torch.as_tensor(high, device=dev)
        self._site_xpos = wp.to_torch(world.data.site_xpos)
        self._site_xmat = wp.to_torch(world.data.site_xmat)
        self._qfrc_applied = wp.to_torch(world.data.qfrc_applied)
        self._left_hold = torch.as_tensor(
            self._left_hold_q, dtype=torch.float32, device=dev
        )
        self._right_pregrasp = torch.as_tensor(
            self._right_pregrasp_q, dtype=torch.float32, device=dev
        )
        grasp = np.array([_LEFT_BODY_GRASP, _RIGHT_U_GRASP, _RIGHT_BODY_GRASP])
        self._grasp_points = torch.as_tensor(grasp, dtype=torch.float32, device=dev)

        n = world.num_envs
        self.mechanism = RubiksCubeMechanism(n, dev, self.config.mechanism)
        self._joint_target = torch.zeros((n, 2 * ARM_DOF), device=dev)
        self._phase = torch.zeros(n, dtype=torch.long, device=dev)
        self._reset_height = torch.zeros(n, device=dev)
        self._success = torch.zeros(n, dtype=torch.bool, device=dev)
        self._success_once = torch.zeros(n, dtype=torch.bool, device=dev)
        self._twisted_once = torch.zeros(n, dtype=torch.bool, device=dev)
        self._bound = world

    # ------------------------------------------------------------------
    # TaskWrapper contract
    # ------------------------------------------------------------------
    def frame_skip(self) -> int:
        """Return the physics steps per control step."""
        return self.config.physics_substeps

    def obs_dim(self, world: MjWarpWorld) -> int:
        """Return the R2 robot state width plus the task features."""
        return ROBOT_STATE_DIM + TASK_FEATURE_DIM

    def action_bounds(self, world: MjWarpWorld) -> tuple[np.ndarray, np.ndarray]:
        """Return joint limits and ``[0, 1]`` gripper bounds, or ``[-1, 1]`` in delta mode."""
        if self.config.action_mode == "delta":
            ones = np.ones(2 * (ARM_DOF + 1), dtype=np.float32)
            return -ones, ones
        lows, highs = [], []
        for side in ARM_SIDES:
            geo = r2_arm_geometry(side)
            lows += [*geo.limits_low, 0.0]
            highs += [*geo.limits_high, 1.0]
        return np.asarray(lows, np.float32), np.asarray(highs, np.float32)

    def render_camera(self) -> str:
        """Return the fixed scene camera."""
        return "scene_camera"

    def episode_metrics(self, world: MjWarpWorld) -> dict[str, torch.Tensor]:
        """Return ``success``, ``success_once``, and ``twist_once`` for every world."""
        return {
            "success": self._success.clone(),
            "success_once": self._success_once.clone(),
            "twist_once": self._twisted_once.clone(),
        }

    def _cube_state(
        self, world: MjWarpWorld
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = world.qpos[:, self._cube_pos_slice]
        quat = world.qpos[:, self._cube_quat_slice]
        return pos, quat, _quat_to_matrix(quat)

    def _grasp_errors(self, world: MjWarpWorld) -> torch.Tensor:
        """Return ``(num_envs, 3, 3)``: left body, right U, and right body grip-point errors."""
        pos, _, rot = self._cube_state(world)
        points = pos[:, None, :] + torch.einsum("nij,kj->nki", rot, self._grasp_points)
        grip = self._site_xpos[:, self._pad_sites].mean(dim=2)
        hands = torch.stack([grip[:, 0], grip[:, 1], grip[:, 1]], dim=1)
        return hands - points

    def _face_angles(self, world: MjWarpWorld) -> torch.Tensor:
        return world.qpos[:, self._face_qpos]

    def _gripper_opening(self, world: MjWarpWorld) -> torch.Tensor:
        """Return each gripper's opening in ``[0, 1]``, 1 fully open."""
        return self._to_opening(world.qpos[:, self._grip_qpos])

    def _to_opening(self, joint: torch.Tensor) -> torch.Tensor:
        g = self.gripper
        return (joint - g.joint_closed) / (g.joint_open - g.joint_closed)

    def _to_joint(self, opening: torch.Tensor) -> torch.Tensor:
        g = self.gripper
        return g.joint_closed + opening * (g.joint_open - g.joint_closed)

    def _set_grippers(self, qpos: torch.Tensor, joints: torch.Tensor) -> None:
        """Write driving joints ``(k, 2)`` and the finger joints coupled to them into ``qpos``."""
        qpos[:, self._grip_qpos] = joints
        coef = self._coupled_coef
        qpos[:, self._coupled_qpos] = (
            coef[:, 0] + coef[:, 1] * joints[:, self._coupled_side]
        )

    def observe(self, world: MjWarpWorld) -> torch.Tensor:
        """Return the R2 robot state followed by the task features.

        Task features: cube position (3) and ``wxyz`` quaternion (4), each
        face's offset from its nearest snap (6), U's turn progress toward the
        goal (1), the phase one-hot (2), the left TCP's offset from its body
        grasp point (3), and the right TCP's offset from the grasp point of
        the current phase (3).
        """
        self._bind(world)
        n = world.num_envs
        tcp_pos = self._site_xpos[:, self._tcp_sites]
        tcp_rpy = _matrix_to_euler_xyz(self._site_xmat[:, self._tcp_sites])
        robot = torch.cat(
            [
                world.qpos[:, self._arm_qpos],
                torch.zeros((n, 6), device=world.device),
                self._gripper_opening(world),
                tcp_pos[:, 0],
                tcp_rpy[:, 0],
                tcp_pos[:, 1],
                tcp_rpy[:, 1],
            ],
            dim=1,
        )
        cube_pos, cube_quat, _ = self._cube_state(world)
        angles = self._face_angles(world)
        progress = (
            angles[:, _FACE_U : _FACE_U + 1]
            * self.config.turn_direction
            / (math.pi / 2)
        )
        errors = self._grasp_errors(world)
        right_err = torch.where((self._phase == 0)[:, None], errors[:, 1], errors[:, 2])
        phase = torch.nn.functional.one_hot(self._phase, 2).float()
        return torch.cat(
            [
                robot,
                cube_pos,
                cube_quat,
                snap_error(angles),
                progress,
                phase,
                errors[:, 0],
                right_err,
            ],
            dim=1,
        )

    def reset(
        self,
        world: MjWarpWorld,
        world_ids: torch.Tensor,
        reset_state_ids: np.ndarray,
    ) -> torch.Tensor:
        """Place the cube in the left hand and the right arm above it, with noise."""
        self._bind(world)
        cfg = self.config
        reset_state_ids = np.asarray(reset_state_ids, dtype=np.int64)
        world_ids = world_ids.to(device=world.device, dtype=torch.long).reshape(-1)
        if reset_state_ids.shape != (int(world_ids.shape[0]),):
            raise ValueError(
                "reset_state_ids must have one ID per selected world; "
                f"expected {(int(world_ids.shape[0]),)}, got {reset_state_ids.shape}."
            )
        k = int(world_ids.shape[0])
        arm_noise = torch.empty((k, ARM_DOF))
        cube_noise = torch.empty(k)
        for row, state_id in enumerate(reset_state_ids):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + int(state_id))
            arm_noise[row] = torch.rand(ARM_DOF, generator=gen) * 2 - 1
            cube_noise[row] = torch.rand(1, generator=gen).item() * 2 - 1
        arm_noise = arm_noise.to(world.device) * cfg.right_reset_noise
        cube_noise = cube_noise.to(world.device) * cfg.cube_reset_noise

        world.reset_worlds(world_ids)
        right = torch.clamp(
            self._right_pregrasp + arm_noise,
            self._q_low[ARM_DOF:],
            self._q_high[ARM_DOF:],
        )
        q_arm = torch.cat([self._left_hold.expand(k, -1), right], dim=1)
        qpos = world.qpos0.expand(k, -1).clone()
        qpos[:, self._arm_qpos] = q_arm
        self._set_grippers(
            qpos,
            self._to_joint(
                torch.tensor([self.hold_opening, 1.0], device=world.device)
            ).expand(k, -1),
        )
        cube = torch.as_tensor(cfg.cube_position, device=world.device)
        cube_pos = cube.expand(k, -1).clone()
        cube_pos[:, 1] += cube_noise
        qpos[:, self._cube_pos_slice] = cube_pos
        qpos[:, self._cube_quat_slice] = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], device=world.device
        )
        world.qpos[world_ids] = qpos
        world.qvel[world_ids] = 0.0
        ctrl = torch.zeros((k, world.nu), device=world.device)
        ctrl[:, self._arm_ctrl] = q_arm
        ctrl[:, self._grip_ctrl] = self._to_joint(
            torch.tensor([self.hold_opening - _HOLD_SQUEEZE, 1.0], device=world.device)
        )
        world.ctrl[world_ids] = ctrl
        self._qfrc_applied[world_ids] = 0.0
        self._joint_target[world_ids] = q_arm
        self._phase[world_ids] = 0
        self._reset_height[world_ids] = cube_pos[:, 2]
        self._success[world_ids] = False
        self._success_once[world_ids] = False
        self._twisted_once[world_ids] = False
        self.mechanism.reset(world_ids)
        world.forward()
        return self.observe(world)[world_ids].clone()

    def _apply_action(self, world: MjWarpWorld, actions: torch.Tensor) -> None:
        cfg = self.config
        actions = actions.reshape(world.num_envs, 2, ARM_DOF + 1)
        arm = actions[:, :, :ARM_DOF].reshape(world.num_envs, 2 * ARM_DOF)
        grip = actions[:, :, ARM_DOF]
        if cfg.action_mode == "delta":
            arm = self._joint_target + cfg.max_joint_step * torch.clamp(arm, -1, 1)
            grip = (grip + 1) / 2
        self._joint_target = torch.clamp(arm, self._q_low, self._q_high)
        world.ctrl[:, self._arm_ctrl] = self._joint_target
        world.ctrl[:, self._grip_ctrl] = self._to_joint(torch.clamp(grip, 0, 1))

    def _holding(
        self, world: MjWarpWorld, err: torch.Tensor, side: int
    ) -> torch.Tensor:
        """Whether gripper ``side`` is at a grasp point, closed on the cube, and squeezing."""
        pads = self._site_xpos[:, self._pad_sites[side]]
        width = (pads[:, 0] - pads[:, 1]).norm(dim=-1)
        closed = (width > _GRIP_WIDTH_RANGE[0]) & (width < _GRIP_WIDTH_RANGE[1])
        commanded = self._to_opening(world.ctrl[:, self._grip_ctrl[side]])
        squeezing = commanded < self._to_opening(world.qpos[:, self._grip_qpos[side]])
        return (err.norm(dim=-1) < self.config.reach_tolerance) & closed & squeezing

    def step(
        self, world: MjWarpWorld, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the action, step physics with the cube mechanism, and score the phase."""
        self._bind(world)
        cfg = self.config
        expected = (world.num_envs, 2 * (ARM_DOF + 1))
        if actions.shape != expected:
            raise ValueError(
                f"actions must have shape {expected}, got {tuple(actions.shape)}."
            )
        self._apply_action(world, actions.detach().to(world.device, torch.float32))
        for _ in range(cfg.physics_substeps):
            torques = self.mechanism.update(
                world.qpos[:, self._face_qpos], world.qvel[:, self._face_dof]
            )
            self._qfrc_applied[:, self._face_dof] = torques
            world.physics_step()
        world.forward()

        errors = self._grasp_errors(world)
        dist = errors.norm(dim=-1)
        left_hold = self._holding(world, errors[:, 0], 0)
        right_on_u = self._holding(world, errors[:, 1], 1)
        right_on_body = self._holding(world, errors[:, 2], 1)
        u_angle = self._face_angles(world)[:, _FACE_U] * cfg.turn_direction
        progress = torch.clamp(u_angle / (math.pi / 2), -1.0, 1.0)
        at_goal = (u_angle - math.pi / 2).abs() < cfg.goal_tolerance
        unlocked = self.mechanism.active_axis == RubiksCubeMechanism.NO_AXIS
        left_open = self._gripper_opening(world)[:, 0] > 0.9
        left_released = left_open & (dist[:, 0] > cfg.release_distance)

        twisting = self._phase == 0
        twist_reward = (
            0.5 * left_hold.float()
            + (1 - torch.tanh(10 * dist[:, 1]))
            + right_on_u.float()
            + 2.0 * progress
        )
        regrasp_reward = (
            5.0
            + (1 - torch.tanh(10 * dist[:, 2]))
            + right_on_body.float()
            + (right_on_body & left_released).float()
        )
        success = ~twisting & at_goal & right_on_body & left_released
        rewards = torch.where(twisting, twist_reward, regrasp_reward)
        rewards = rewards + cfg.success_bonus * success.float()

        twist_done = twisting & at_goal & unlocked
        self._phase = torch.where(twist_done, torch.ones_like(self._phase), self._phase)
        self._twisted_once |= twist_done
        self._success = success
        self._success_once |= success

        cube_z = world.qpos[:, self._cube_pos_slice][:, 2]
        obs = self.observe(world)
        terminations = cube_z < self._reset_height - cfg.drop_height
        terminations |= ~torch.isfinite(obs).all(dim=1)
        if cfg.terminate_on_success:
            terminations |= success
        return obs, rewards, terminations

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

"""Simplified Rubik's cube: six face hinges with dynamic axis locking and detents.

The cube is a free core with six face layers, each hinged on the core about
its outward normal. Layers do not collide with each other, so the model
tracks face angles rather than a cubie permutation.

``RubiksCubeMechanism`` replaces the mechanical interlock of a real cube
with generalized forces written to ``qfrc_applied`` before every physics
step:

* **Axis lock.** When a face is turned more than ``lock_angle`` away from
  its nearest multiple of 90 degrees, its axis becomes the active axis and
  the four faces on the two orthogonal axes are held at their snapped
  angles by a stiff spring-damper. The lock releases once every face on the
  active axis is back within ``release_angle`` of a snap and slower than
  ``release_speed``.
* **Detent.** Every unlocked face within ``detent_window`` of a snap feels a
  restoring torque ``-detent_torque * sin(pi * err / detent_window)`` and
  extra damping, which pulls a nearly finished turn into place like the
  magnets of a speed cube and keeps a released face from resting skewed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

__all__ = [
    "CUBE_EDGE",
    "FACE_AXES",
    "FACE_NAMES",
    "FACE_NORMALS",
    "CubeMechanismConfig",
    "CubeVisualSync",
    "RubiksCubeMechanism",
    "rubiks_cube_mjcf",
    "snap_error",
]

CUBE_EDGE = 0.057
"""Edge length of the cube in metres (a standard 3x3)."""

FACE_NAMES: tuple[str, ...] = ("U", "D", "F", "B", "L", "R")
"""Faces in joint order; F faces the robot's +x (forward) in the cube frame."""

FACE_NORMALS = np.array(
    [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
    dtype=np.float64,
)
"""Outward normals in the cube frame; each face hinge turns about its normal."""

FACE_AXES = np.abs(FACE_NORMALS).argmax(axis=1)
"""Cube-frame axis index (0=x, 1=y, 2=z) of each face."""

_STICKER_RGBA = {
    "U": "0.95 0.95 0.95 1",
    "D": "1 0.85 0 1",
    "F": "0 0.62 0.38 1",
    "B": "0 0.27 0.68 1",
    "L": "1 0.35 0 1",
    "R": "0.72 0.07 0.2 1",
}
_CUBE_MASS_CORE = 0.03
_CUBE_MASS_FACE = 0.01
_FACE_ARMATURE = 5e-4
_FACE_DAMPING = 2e-3


@dataclass(frozen=True)
class CubeMechanismConfig:
    """Thresholds and gains of the face lock and detent.

    Attributes:
        lock_angle: Deviation from a snap in radians beyond which a face's axis
            becomes active and the other two axes lock.
        release_angle: Deviation in radians under which every face of the
            active axis must settle before the lock releases.
        release_speed: Face speed in rad/s under which the lock may release.
        lock_stiffness: Spring of a locked face in N*m/rad.
        lock_damping: Damper of a locked face in N*m*s/rad.
        detent_window: Half-width in radians of the detent around each snap.
        detent_torque: Peak detent torque in N*m.
        detent_damping: Extra damping inside the detent window in N*m*s/rad.
    """

    lock_angle: float = math.radians(8.0)
    release_angle: float = math.radians(2.0)
    release_speed: float = 0.5
    lock_stiffness: float = 5.0
    lock_damping: float = 0.05
    detent_window: float = math.radians(15.0)
    detent_torque: float = 0.03
    detent_damping: float = 1e-2

    def __post_init__(self) -> None:
        if not 0.0 < self.release_angle < self.lock_angle < math.pi / 4:
            raise ValueError(
                "Expected 0 < release_angle < lock_angle < pi/4, got "
                f"release_angle={self.release_angle}, lock_angle={self.lock_angle}."
            )
        if not 0.0 < self.detent_window <= math.pi / 4:
            raise ValueError(
                f"Expected 0 < detent_window <= pi/4, got {self.detent_window}."
            )


def snap_error(angles: torch.Tensor) -> torch.Tensor:
    """Return each angle minus its nearest multiple of 90 degrees, in ``[-pi/4, pi/4]``."""
    quarter = math.pi / 2
    return angles - torch.round(angles / quarter) * quarter


class RubiksCubeMechanism:
    """Per-world face lock state and the generalized forces it produces.

    Args:
        num_envs: Number of worlds.
        device: Device of the state tensors.
        config: Lock and detent parameters.
    """

    NO_AXIS = -1

    def __init__(
        self, num_envs: int, device: torch.device, config: CubeMechanismConfig
    ) -> None:
        self.config = config
        self.device = device
        self.face_axes = torch.as_tensor(FACE_AXES, device=device)
        self.active_axis = torch.full(
            (num_envs,), self.NO_AXIS, dtype=torch.long, device=device
        )
        self.lock_target = torch.zeros((num_envs, 6), device=device)

    def reset(self, world_ids: torch.Tensor) -> None:
        """Clear the lock of ``world_ids``; their faces must start snapped."""
        self.active_axis[world_ids] = self.NO_AXIS
        self.lock_target[world_ids] = 0.0

    def locked_faces(self) -> torch.Tensor:
        """Return a ``(num_envs, 6)`` mask of faces held by the axis lock."""
        active = self.active_axis[:, None]
        return (active != self.NO_AXIS) & (self.face_axes[None, :] != active)

    def update(self, angles: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
        """Advance the lock state and return the face torques for one physics step.

        Args:
            angles: ``(num_envs, 6)`` face hinge angles in radians.
            speeds: ``(num_envs, 6)`` face hinge speeds in rad/s.

        Returns:
            ``(num_envs, 6)`` generalized forces for the face hinges.
        """
        cfg = self.config
        err = snap_error(angles)
        dev = err.abs()

        active = self.active_axis
        on_active = self.face_axes[None, :] == active[:, None]
        settled = ((dev < cfg.release_angle) & (speeds.abs() < cfg.release_speed)) | (
            ~on_active
        )
        release = (active != self.NO_AXIS) & settled.all(dim=1)
        active = torch.where(release, torch.full_like(active, self.NO_AXIS), active)

        max_dev, leader = dev.max(dim=1)
        engage = (active == self.NO_AXIS) & (max_dev > cfg.lock_angle)
        active = torch.where(engage, self.face_axes[leader], active)
        # Locked faces hold the snap they were nearest to when the lock engaged.
        self.lock_target = torch.where(engage[:, None], angles - err, self.lock_target)
        self.active_axis = active

        in_window = dev < cfg.detent_window
        detent = torch.where(
            in_window,
            -cfg.detent_torque * torch.sin(math.pi * err / cfg.detent_window)
            - cfg.detent_damping * speeds,
            torch.zeros_like(err),
        )
        lock = -cfg.lock_stiffness * (angles - self.lock_target) - (
            cfg.lock_damping * speeds
        )
        return torch.where(self.locked_faces(), lock, detent)


def _fmt(values: np.ndarray) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _face_tangents(axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a face's in-plane axes; the second is +z for the four side faces."""
    eye = np.eye(3)
    if axis == 2:
        return eye[0], eye[1]
    return eye[1 - axis], eye[2]


def _sticker_layer(face: str, row: int) -> str:
    """Return the layer a sticker turns with: side rows follow U (top) and D (bottom)."""
    if face in ("U", "D") or row == 0:
        return face
    return "U" if row > 0 else "D"


def rubiks_cube_mjcf(
    name: str,
    pos: tuple[float, float, float],
    dynamic_stickers: bool = False,
) -> str:
    """Return the cube's MJCF body for ``worldbody``, centred at ``pos``.

    The free joint is ``<name>_free`` and the face hinges are
    ``<name>_face_<U|D|F|B|L|R>``. U and D carry full 3x3x1 collision slabs;
    F, B, L, and R carry only their middle-layer band, so a finger on the top
    or bottom third of a side touches U or D alone and a finger on the middle
    third holds the cube body. When ``dynamic_stickers`` is false, stickers
    follow the layers a U or D turn moves, which makes the model exact for U
    and D turns. When ``dynamic_stickers`` is true, 26 visual cubies and 54
    visual stickers are placed directly under the cube body so
    :class:`CubeVisualSync` can animate arbitrary multi-axis turns. Collision
    slabs use ``contype=2`` and ``conaffinity=5``: they touch the scene (bit 0)
    and the robot (bit 2) but not each other.
    """
    edge = CUBE_EDGE
    third = edge / 3
    stickers: dict[str, list[str]] = {face: [] for face in FACE_NAMES}
    if not dynamic_stickers:
        for face, normal, axis in zip(FACE_NAMES, FACE_NORMALS, FACE_AXES):
            t1, t2 = _face_tangents(int(axis))
            half = np.full(3, third / 2 - 0.0025)
            half[axis] = 4e-4
            for i in (-1, 0, 1):
                for row in (-1, 0, 1):
                    spos = normal * (edge / 2 + 4e-4) + (i * t1 + row * t2) * third
                    stickers[_sticker_layer(face, row)].append(
                        f'    <geom type="box" size="{_fmt(half)}" pos="{_fmt(spos)}" '
                        f'contype="0" conaffinity="0" mass="0" '
                        f'rgba="{_STICKER_RGBA[face]}" group="1"/>'
                    )
    lines = [
        f'<body name="{name}" pos="{_fmt(np.asarray(pos))}">',
        f'  <freejoint name="{name}_free"/>',
        f'  <inertial pos="0 0 0" mass="{_CUBE_MASS_CORE}" '
        f'diaginertia="{_fmt([_CUBE_MASS_CORE * edge * edge / 6] * 3)}"/>',
    ]
    if dynamic_stickers:
        from rlinf.envs.sim.mujoco_warp.tasks.cube_state import COLOR_TO_RGBA, CubeState

        cubie_half = third / 2 - 0.0005
        state = CubeState()
        sticker_idx = 0
        for c_idx, cubie in enumerate(state.cubies):
            cpos = np.asarray(cubie.pos, dtype=np.float64) * third
            lines.append(
                f'  <geom name="{name}_cubie_{c_idx}" type="box" '
                f'size="{cubie_half:.6g} {cubie_half:.6g} {cubie_half:.6g}" '
                f'pos="{_fmt(cpos)}" contype="0" conaffinity="0" mass="0" '
                'rgba="0.08 0.08 0.08 1" group="1"/>'
            )
            for normal, color in sorted(cubie.stickers.items()):
                n_arr = np.asarray(normal, dtype=np.float64)
                n_axis = int(np.argmax(np.abs(n_arr)))
                shalf = np.full(3, third / 2 - 0.0025)
                shalf[n_axis] = 4e-4
                spos = cpos + n_arr * (third / 2 + 4e-4)
                rgba = " ".join(f"{v:.4g}" for v in COLOR_TO_RGBA[color])
                lines.append(
                    f'  <geom name="{name}_sticker_{sticker_idx}" type="box" '
                    f'size="{_fmt(shalf)}" pos="{_fmt(spos)}" '
                    f'contype="0" conaffinity="0" mass="0" rgba="{rgba}" group="1"/>'
                )
                sticker_idx += 1
    slab_rgba = "0.08 0.08 0.08 0" if dynamic_stickers else "0.08 0.08 0.08 1"
    for face, normal, axis in zip(FACE_NAMES, FACE_NORMALS, FACE_AXES):
        half = np.full(3, edge / 2)
        half[axis] = third / 2
        if axis != 2:
            half[2] = third / 2
        lines += [
            f'  <body name="{name}_layer_{face}">',
            f'    <joint name="{name}_face_{face}" type="hinge" axis="{_fmt(normal)}" '
            f'armature="{_FACE_ARMATURE}" damping="{_FACE_DAMPING}" limited="false"/>',
            f'    <geom name="{name}_slab_{face}" type="box" size="{_fmt(half)}" '
            f'pos="{_fmt(normal * third)}" mass="{_CUBE_MASS_FACE}" contype="2" '
            f'conaffinity="5" condim="4" friction="0.8 0.02 0.002" '
            f'rgba="{slab_rgba}" group="2"/>',
            *stickers[face],
            "  </body>",
        ]
    lines.append("</body>")
    return "\n".join(lines)


class CubeVisualSync:
    """Keep 26 visual cubies and 54 stickers synced with face hinges and :class:`CubeState`.

    Physical turns use the 6 face hinges ``<name>_face_<U|D|F|B|L|R>``.
    Whenever a turn settles on a non-zero multiple of 90 degrees, ``commit_snaps``
    applies the corresponding rotation to ``cube_state`` and wraps the physical
    hinge angle back near zero so subsequent orthogonal turns animate cleanly.
    """

    def __init__(self, mj_model: object, cube_name: str = "cube") -> None:
        from rlinf.envs.sim.mujoco_warp.tasks.cube_state import CubeState

        self.mj_model = mj_model
        self.cube_name = cube_name
        self.third = CUBE_EDGE / 3.0
        self.state = CubeState()

        self.face_qadr = np.array(
            [int(mj_model.joint(f"{cube_name}_face_{f}").qposadr[0]) for f in FACE_NAMES],
            dtype=np.int64,
        )
        self.face_dadr = np.array(
            [int(mj_model.joint(f"{cube_name}_face_{f}").dofadr[0]) for f in FACE_NAMES],
            dtype=np.int64,
        )
        self.cubie_geoms = np.array(
            [mj_model.geom(f"{cube_name}_cubie_{i}").id for i in range(26)],
            dtype=np.int64,
        )
        self.sticker_geoms = np.array(
            [mj_model.geom(f"{cube_name}_sticker_{i}").id for i in range(54)],
            dtype=np.int64,
        )
        self.slab_geoms = {
            f: int(mj_model.geom(f"{cube_name}_slab_{f}").id) for f in FACE_NAMES
        }
        # Canonical rest geometry for each of the 26 cubies and 54 stickers.
        self._rest_cubie_pos: list[tuple[int, int, int]] = []
        self._sticker_owner: list[tuple[int, tuple[int, int, int]]] = []
        for c_idx, cubie in enumerate(self.state.cubies):
            self._rest_cubie_pos.append(cubie.pos)
            for normal in sorted(cubie.stickers.keys()):
                self._sticker_owner.append((c_idx, normal))

    def set_state(self, state: object, qpos: np.ndarray | None = None) -> None:
        """Replace the logical state and immediately refresh visual geoms."""
        self.state = state.copy()
        self.sync(qpos)

    def bake_discrete_rotation(self, axis: str, quarter_turns: int) -> None:
        """Rotate the logical cubies by ``quarter_turns * 90 deg`` about ``axis``.

        Used after a physical whole-cube reorientation settles so the physical
        cube body quaternion can be reset back near identity without any visual
        jump, keeping the full 57x57 mm ``U`` slab on top.
        """
        axis_vec = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
        self.state.rotate_whole_cube(axis_vec, quarter_turns)

    def set_twist_face(self, face: str = "U") -> None:
        """Configure invisible collision slabs so ``face`` (``U``, ``R``, or ``L``) turns cleanly.

        When twisting ``R`` (``-y``) while the left hand holds ``+y``, ``R`` gets a
        full ``57x19x57 mm`` collision slab and the remaining slabs stay in
        ``y >= -9.5 mm`` so the holding hand's ``±x`` contact is undisturbed while
        ``R`` clears all neighbours. ``L`` mirrors this on ``+y``.
        """
        edge = CUBE_EDGE
        third = self.third
        m = self.mj_model
        if face in ("U", "D"):
            for f, normal, axis in zip(FACE_NAMES, FACE_NORMALS, FACE_AXES):
                half = np.full(3, edge / 2)
                half[int(axis)] = third / 2
                if int(axis) != 2:
                    half[2] = third / 2
                gid = self.slab_geoms[f]
                m.geom_size[gid] = half
                m.geom_pos[gid] = normal * third
        elif face in ("R", "L"):
            # Shift non-y slabs toward the holding side (+y for R twist, -y for L twist).
            y_shift = third / 2 if face == "R" else -third / 2
            for f, normal, axis in zip(FACE_NAMES, FACE_NORMALS, FACE_AXES):
                gid = self.slab_geoms[f]
                if int(axis) == 1:
                    m.geom_size[gid] = [edge / 2, third / 2, edge / 2]
                    m.geom_pos[gid] = normal * third
                elif int(axis) == 0:
                    m.geom_size[gid] = [third / 2, third, third / 2]
                    m.geom_pos[gid] = [normal[0] * third, y_shift, 0.0]
                else:
                    m.geom_size[gid] = [edge / 2, third, third / 2]
                    m.geom_pos[gid] = [0.0, y_shift, normal[2] * third]
        else:
            raise ValueError(f"Unsupported active twist face: {face!r}.")

    def commit_snaps(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray | None = None,
        snap_tol: float = math.radians(5.0),
    ) -> list[tuple[str, int]]:
        """Commit any settled 90-degree face turns into ``self.state`` and wrap hinges.

        Returns:
            List of ``(face_name, quarter_turns)`` committed during this call.
        """
        committed: list[tuple[str, int]] = []
        quarter = math.pi / 2.0
        for f_idx, (face, normal) in enumerate(zip(FACE_NAMES, FACE_NORMALS)):
            adr = int(self.face_qadr[f_idx])
            angle = float(qpos[adr])
            k = int(round(angle / quarter))
            if k == 0 or abs(angle - k * quarter) > snap_tol:
                continue
            axis_int = (int(normal[0]), int(normal[1]), int(normal[2]))
            layer_axis = int(FACE_AXES[f_idx])
            layer_val = axis_int[layer_axis]
            from rlinf.envs.sim.mujoco_warp.tasks.cube_state import _rot90_int

            for cubie in self.state.cubies:
                if cubie.pos[layer_axis] == layer_val:
                    cubie.pos = _rot90_int(cubie.pos, axis_int, k)
                    cubie.stickers = {
                        _rot90_int(n, axis_int, k): color
                        for n, color in cubie.stickers.items()
                    }
            qpos[adr] = angle - k * quarter
            if qvel is not None:
                qvel[int(self.face_dadr[f_idx])] = 0.0
            committed.append((face, k))
        if committed:
            self.sync(qpos)
        return committed

    def sync(self, qpos: np.ndarray | None = None) -> None:
        """Update the 26 cubies' and 54 stickers' poses and colors in ``mj_model``."""
        from scipy.spatial.transform import Rotation

        from rlinf.envs.sim.mujoco_warp.tasks.cube_state import COLOR_TO_RGBA

        angles = (
            np.zeros(6, dtype=np.float64)
            if qpos is None
            else np.asarray(qpos[self.face_qadr], dtype=np.float64)
        )
        # Precompute rotation matrices for faces with noticeable deflection.
        face_rots: list[np.ndarray | None] = []
        for f_idx, normal in enumerate(FACE_NORMALS):
            ang = float(angles[f_idx])
            if abs(ang) > 1e-4:
                face_rots.append(Rotation.from_rotvec(ang * normal).as_matrix())
            else:
                face_rots.append(None)

        # Build lookup from (pos, normal) -> color in current state.
        color_lookup: dict[tuple[tuple[int, int, int], tuple[int, int, int]], str] = {}
        for cubie in self.state.cubies:
            for normal, color in cubie.stickers.items():
                color_lookup[(cubie.pos, normal)] = color

        cubie_rots: list[np.ndarray] = []
        cubie_world_pos: list[np.ndarray] = []
        for c_idx, cpos in enumerate(self._rest_cubie_pos):
            best_f = -1
            best_abs = 1e-4
            for f_idx, (normal, axis) in enumerate(zip(FACE_NORMALS, FACE_AXES)):
                if cpos[int(axis)] == int(normal[int(axis)]):
                    val = abs(float(angles[f_idx]))
                    if val > best_abs:
                        best_abs = val
                        best_f = f_idx
            rot = face_rots[best_f] if best_f >= 0 else None
            if rot is None:
                rot = np.eye(3, dtype=np.float64)
            p = rot @ (np.asarray(cpos, dtype=np.float64) * self.third)
            x, y, z, w = Rotation.from_matrix(rot).as_quat()
            gid = int(self.cubie_geoms[c_idx])
            self.mj_model.geom_pos[gid] = p
            self.mj_model.geom_quat[gid] = [w, x, y, z]
            cubie_rots.append(rot)
            cubie_world_pos.append(p)

        for s_idx, (c_idx, normal) in enumerate(self._sticker_owner):
            cpos = self._rest_cubie_pos[c_idx]
            rot = cubie_rots[c_idx]
            n_arr = np.asarray(normal, dtype=np.float64)
            n_axis = int(np.argmax(np.abs(n_arr)))
            shalf = np.full(3, self.third / 2 - 0.0025)
            shalf[n_axis] = 4e-4
            spos = cubie_world_pos[c_idx] + rot @ (n_arr * (self.third / 2 + 4e-4))
            x, y, z, w = Rotation.from_matrix(rot).as_quat()
            gid = int(self.sticker_geoms[s_idx])
            self.mj_model.geom_size[gid] = shalf
            self.mj_model.geom_pos[gid] = spos
            self.mj_model.geom_quat[gid] = [w, x, y, z]
            color = color_lookup[(cpos, normal)]
            self.mj_model.geom_rgba[gid] = COLOR_TO_RGBA[color]

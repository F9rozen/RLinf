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

"""Lightweight R2 dual-arm proxy built from R2's published kinematics.

Joint origins, axes, the shoulder mounts, the tool frame, and joint limits
come from ``rlinf.robotics.parts.arms.r2``, so the proxy's TCP matches the
real robot's forward kinematics and the joint names match
``/robotic/joint_states``. Links are capsules between consecutive joint
origins, and each arm ends in a parallel gripper whose TCP is R2's TCP.
The waist is fixed at its zero pose, the pose R2 datasets record TCPs in.

``build_r2_proxy_urdf`` and ``r2_proxy_mjcf_parts`` emit the same robot as
URDF (for other simulators) and as MJCF fragments (for MuJoCo scenes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from rlinf.robotics.parts.arms.r2 import (
    R2_LEFT_ARM_JOINTS,
    R2_LEFT_ARM_LIMITS_HIGH,
    R2_LEFT_ARM_LIMITS_LOW,
    R2_LEFT_ARM_URDF_CHAIN,
    R2_RIGHT_ARM_JOINTS,
    R2_RIGHT_ARM_LIMITS_HIGH,
    R2_RIGHT_ARM_LIMITS_LOW,
    R2_RIGHT_ARM_URDF_CHAIN,
    R2_WAIST_URDF_CHAIN,
)

__all__ = [
    "ARM_KP",
    "ARM_KV",
    "ARM_SIDES",
    "GRIPPER_STROKE",
    "R2ArmGeometry",
    "R2Gripper",
    "build_r2_proxy_urdf",
    "r2_arm_geometry",
    "r2_proxy_mjcf_parts",
    "r2_proxy_spec",
]

ARM_SIDES: tuple[str, str] = ("left", "right")

GRIPPER_STROKE = 0.045
"""Travel of each parallel-gripper finger in metres; the full opening is twice this."""

# Capsule radii of link 1..7, shoulder to wrist.
_LINK_RADII = (0.045, 0.045, 0.045, 0.040, 0.040, 0.035, 0.035)
# Proxy link masses in kg, shoulder to wrist; the gripper adds _GRIPPER_MASS.
_LINK_MASSES = (1.2, 1.0, 1.2, 0.9, 0.8, 0.5, 0.4)
_GRIPPER_MASS = 0.45
# Distance from the tool flange to the TCP along the tool axis.
_TCP_DEPTH = 0.122
# Finger box half sizes (width, thickness, length) and its centre on the tool axis.
_FINGER_HALF = (0.007, 0.005, 0.028)
_FINGER_CENTER_Z = 0.103
_PALM_HALF = (0.030, 0.058, 0.0375)
# Arm position-servo gains for joints 1..7.
ARM_KP = (800.0, 800.0, 600.0, 600.0, 300.0, 300.0, 300.0)
ARM_KV = (40.0, 40.0, 30.0, 30.0, 10.0, 10.0, 10.0)
_GRIPPER_KP = 600.0
_GRIPPER_FORCE = 40.0


@dataclass(frozen=True)
class R2Gripper:
    """Gripper interface shared by every R2 robot model in a MuJoCo scene.

    Each side has a driving joint ``joint.format(side=...)`` with a position
    servo ``<side>_gripper_servo``; other finger joints follow it through
    joint equality constraints. Sites ``<side>_pad_a`` and ``<side>_pad_b``
    sit on the inner contact surfaces of the two fingers.

    Attributes:
        joint: Name pattern of the driving joint.
        joint_open: Driving joint position when fully open.
        joint_closed: Driving joint position when fully closed.
    """

    joint: str
    joint_open: float
    joint_closed: float

    def to_joint(self, opening: float) -> float:
        """Map an opening in ``[0, 1]`` (1 open) to a driving joint position."""
        return self.joint_closed + opening * (self.joint_open - self.joint_closed)

    def to_opening(self, joint: float) -> float:
        """Map a driving joint position to an opening in ``[0, 1]``."""
        return (joint - self.joint_closed) / (self.joint_open - self.joint_closed)


PROXY_GRIPPER = R2Gripper(
    joint="{side}_finger_a_joint", joint_open=GRIPPER_STROKE, joint_closed=0.0
)


@dataclass(frozen=True)
class R2ArmGeometry:
    """Compiled kinematics of one R2 arm in the torso frame.

    Attributes:
        joint_names: The seven joint names, shoulder to wrist.
        joint_offsets: ``(8, 3)`` positions of joint 1..7 origins in their
            parent frames, then the flange in the joint-7 frame.
        joint_axes: ``(7, 3)`` unit joint axes in each joint's own frame.
        limits_low: Lower joint limits in radians.
        limits_high: Upper joint limits in radians.
        mount_pos: Shoulder mount position in the torso frame.
        flange_quat: ``wxyz`` rotation of the tool flange in the joint-7 frame.
        tcp_quat: ``wxyz`` rotation of the TCP in the flange frame.
    """

    joint_names: tuple[str, ...]
    joint_offsets: np.ndarray
    joint_axes: np.ndarray
    limits_low: np.ndarray
    limits_high: np.ndarray
    mount_pos: np.ndarray
    flange_quat: np.ndarray
    tcp_quat: np.ndarray


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    return Rotation.from_euler("xyz", rpy).as_matrix()


def _wxyz(mat: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(mat).as_quat()
    return np.array([w, x, y, z])


def r2_arm_geometry(side: str) -> R2ArmGeometry:
    """Compile one R2 arm chain into joint offsets, axes, and tool frames.

    The chain is ``fixed`` (shoulder mount), seven ``rev`` joints without
    origin rotations, then ``fixed`` links to the tool. The fixed tool links
    are folded into a flange frame (all links up to the last) and a TCP
    frame at ``_TCP_DEPTH`` along the flange's z axis.

    Args:
        side: ``"left"`` or ``"right"``.

    Returns:
        The arm's compiled geometry.
    """
    if side not in ARM_SIDES:
        raise ValueError(f"side must be one of {ARM_SIDES}, got {side!r}.")
    chain = R2_LEFT_ARM_URDF_CHAIN if side == "left" else R2_RIGHT_ARM_URDF_CHAIN
    kinds = [kind for kind, _, _, _ in chain]
    if (
        kinds[0] != "fixed"
        or kinds[1:8] != ["rev"] * 7
        or kinds[8:] != ["fixed"] * (len(chain) - 8)
    ):
        raise ValueError(
            "Expected an R2 chain of one fixed mount, 7 revolute joints, and fixed "
            f"tool links, got {kinds}."
        )
    for kind, _, rpy, _ in chain[1:8]:
        if np.any(rpy):
            raise ValueError(
                f"Expected revolute joints without origin rotation, got rpy={rpy}."
            )
    tool_links = chain[8:]
    flange = np.eye(4)
    for _, xyz, rpy, _ in tool_links[:-1]:
        step = np.eye(4)
        step[:3, :3] = _rpy_matrix(rpy)
        step[:3, 3] = xyz
        flange = flange @ step
    tcp_xyz, tcp_rpy = tool_links[-1][1], tool_links[-1][2]
    if not np.allclose(tcp_xyz[:2], 0.0) or not math.isclose(tcp_xyz[2], _TCP_DEPTH):
        raise ValueError(
            f"Expected the TCP {_TCP_DEPTH} m along the flange z axis, got {tcp_xyz}."
        )
    offsets = [xyz for _, xyz, _, _ in chain[1:8]] + [flange[:3, 3]]
    if side == "left":
        names, low, high = (
            R2_LEFT_ARM_JOINTS,
            R2_LEFT_ARM_LIMITS_LOW,
            R2_LEFT_ARM_LIMITS_HIGH,
        )
    else:
        names, low, high = (
            R2_RIGHT_ARM_JOINTS,
            R2_RIGHT_ARM_LIMITS_LOW,
            R2_RIGHT_ARM_LIMITS_HIGH,
        )
    return R2ArmGeometry(
        joint_names=tuple(names),
        joint_offsets=np.asarray(offsets, dtype=np.float64),
        joint_axes=np.asarray([axis for _, _, _, axis in chain[1:8]], dtype=np.float64),
        limits_low=np.asarray(low, dtype=np.float64),
        limits_high=np.asarray(high, dtype=np.float64),
        mount_pos=np.asarray(chain[0][1], dtype=np.float64),
        flange_quat=_wxyz(flange[:3, :3]),
        tcp_quat=_wxyz(_rpy_matrix(tcp_rpy)),
    )


def r2_torso_position() -> np.ndarray:
    """Return the torso origin in ``base_link`` with the waist at its zero pose."""
    return np.sum([xyz for xyz, _ in R2_WAIST_URDF_CHAIN], axis=0)


def _fmt(values: np.ndarray | tuple[float, ...]) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _capsule_or_sphere(end: np.ndarray, radius: float, attrs: str, name: str) -> str:
    if np.linalg.norm(end) < 1e-6:
        return f'<geom name="{name}" type="sphere" size="{radius}" {attrs}/>'
    return (
        f'<geom name="{name}" type="capsule" fromto="0 0 0 {_fmt(end)}" '
        f'size="{radius}" {attrs}/>'
    )


def _mjcf_arm(side: str) -> str:
    geo = r2_arm_geometry(side)
    prefix = side
    lines = [f'<body name="{prefix}_shoulder_mount" pos="{_fmt(geo.mount_pos)}">']
    depth = 1
    for i in range(7):
        pos = geo.joint_offsets[i]
        name = geo.joint_names[i]
        mass = _LINK_MASSES[i]
        end = geo.joint_offsets[i + 1]
        lines.append(
            "  " * depth + f'<body name="{prefix}_link{i + 1}" pos="{_fmt(pos)}" '
            'gravcomp="1">'
        )
        depth += 1
        pad = "  " * depth
        lines.append(
            pad + f'<joint name="{name}" axis="{_fmt(geo.joint_axes[i])}" '
            f'range="{geo.limits_low[i]:.6g} {geo.limits_high[i]:.6g}" class="r2_arm"/>'
        )
        lines.append(
            pad + f'<inertial pos="{_fmt(end / 2)}" mass="{mass}" '
            f'diaginertia="{_fmt([mass * 0.004] * 3)}"/>'
        )
        lines.append(
            pad
            + _capsule_or_sphere(
                end, _LINK_RADII[i], 'class="r2_link"', f"{prefix}_link{i + 1}_geom"
            )
        )
    pad = "  " * depth
    lines.append(
        pad + f'<body name="{prefix}_gripper" pos="{_fmt(geo.joint_offsets[7])}" '
        f'quat="{_fmt(geo.flange_quat)}" gravcomp="1">'
    )
    pad2 = pad + "  "
    fw, ft, fl = _FINGER_HALF
    lines += [
        pad2
        + f'<inertial pos="0 0 0.05" mass="{_GRIPPER_MASS}" diaginertia="5e-4 5e-4 5e-4"/>',
        pad2 + f'<geom name="{prefix}_palm" type="box" size="{_fmt(_PALM_HALF)}" '
        f'pos="0 0 {_PALM_HALF[2]:.6g}" class="r2_link"/>',
        pad2 + f'<site name="{prefix}_tcp" pos="0 0 {_TCP_DEPTH}" '
        f'quat="{_fmt(geo.tcp_quat)}" size="0.006" rgba="1 0 0 1"/>',
        pad2 + f'<camera name="{prefix}_wrist_camera" pos="0 0.07 0.03" '
        'xyaxes="-1 0 0 0 0.77 -0.64" fovy="70"/>',
    ]
    for finger, sign in (("a", 1.0), ("b", -1.0)):
        lines += [
            pad2 + f'<body name="{prefix}_finger_{finger}" gravcomp="1">',
            pad2 + f'  <joint name="{prefix}_finger_{finger}_joint" type="slide" '
            f'axis="0 {sign:g} 0" range="0 {GRIPPER_STROKE}" class="r2_finger"/>',
            pad2
            + '  <inertial pos="0 0 0.1" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>',
            pad2 + f'  <geom name="{prefix}_finger_{finger}_geom" type="box" '
            f'size="{fw} {ft} {fl}" pos="0 {sign * ft:.6g} {_FINGER_CENTER_Z}" '
            'class="r2_finger_pad"/>',
            pad2
            + f'  <site name="{prefix}_pad_{finger}" pos="0 0 {_TCP_DEPTH}" size="0.004"/>',
            pad2 + "</body>",
        ]
    lines.append(pad + "</body>")
    for _ in range(7):
        depth -= 1
        lines.append("  " * depth + "</body>")
    lines.append("</body>")
    return "\n".join(lines)


def r2_proxy_mjcf_parts() -> dict[str, str]:
    """Return MJCF fragments of the R2 proxy.

    Returns:
        A dict with ``default`` (default classes), ``body`` (the robot under
        ``worldbody``), ``actuator`` (16 servos: left arm, left gripper, right
        arm, right gripper), ``equality`` (finger couplings), and ``contact``
        (left/right gripper exclusions are not applied, so hands collide).

    The robot's geoms use ``contype=4`` and ``conaffinity=3``: links collide
    with the scene (bit 0) and the cube (bit 1) but not with each other, and
    explicit ``pair`` entries make the two grippers collide.
    """
    torso = r2_torso_position()
    default = """
    <default class="r2_arm">
      <joint armature="0.05" damping="2.0" limited="true"/>
    </default>
    <default class="r2_link">
      <geom contype="4" conaffinity="3" rgba="0.82 0.84 0.88 1" group="2"/>
    </default>
    <default class="r2_finger">
      <joint armature="0.01" damping="5.0" limited="true"/>
    </default>
    <default class="r2_finger_pad">
      <geom contype="4" conaffinity="3" condim="4" friction="1.5 0.02 0.002"
            solref="0.004 1" rgba="0.15 0.15 0.15 1" group="2"/>
    </default>"""
    body = f"""
    <body name="base_link" pos="0 0 0">
      <geom name="base_chassis" type="box" size="0.28 0.24 0.17" pos="-0.08 0 0.17"
            class="r2_link"/>
      <geom name="base_column" type="capsule" fromto="-0.02 0 0.34 0 0 {torso[2] - 0.05:.4f}"
            size="0.09" class="r2_link"/>
      <body name="torso_link" pos="{_fmt(torso)}">
        <geom name="torso" type="box" size="0.09 0.12 0.16" pos="-0.03 0 0.12"
              class="r2_link"/>
        <body name="head_link" pos="0 0 0.33">
          <geom name="head" type="sphere" size="0.09" class="r2_link"/>
          <camera name="head_camera" pos="0.08 0 0.03" fovy="70"
                  xyaxes="0 -1 0 0.62 0 0.79"/>
        </body>
{_mjcf_arm("left")}
{_mjcf_arm("right")}
      </body>
    </body>"""
    actuators = []
    equalities = []
    for side in ARM_SIDES:
        geo = r2_arm_geometry(side)
        for i, name in enumerate(geo.joint_names):
            actuators.append(
                f'<position name="{name}_servo" joint="{name}" kp="{ARM_KP[i]}" '
                f'kv="{ARM_KV[i]}" ctrlrange="{geo.limits_low[i]:.6g} '
                f'{geo.limits_high[i]:.6g}"/>'
            )
        actuators.append(
            f'<position name="{side}_gripper_servo" joint="{side}_finger_a_joint" '
            f'kp="{_GRIPPER_KP}" kv="20" ctrlrange="0 {GRIPPER_STROKE}" '
            f'forcerange="-{_GRIPPER_FORCE} {_GRIPPER_FORCE}"/>'
        )
        equalities.append(
            f'<joint joint1="{side}_finger_b_joint" joint2="{side}_finger_a_joint" '
            'polycoef="0 1 0 0 0" solref="0.005 1"/>'
        )
    hand_geoms = {
        side: [f"{side}_palm", f"{side}_finger_a_geom", f"{side}_finger_b_geom"]
        for side in ARM_SIDES
    }
    contacts = [
        f'<pair geom1="{a}" geom2="{b}"/>'
        for a in hand_geoms["left"]
        for b in hand_geoms["right"]
    ]
    return {
        "default": default,
        "body": body,
        "actuator": "\n    ".join(actuators),
        "equality": "\n    ".join(equalities),
        "contact": "\n    ".join(contacts),
    }


def r2_proxy_spec() -> tuple[object, R2Gripper]:
    """Return the R2 proxy as an ``MjSpec`` rooted at ``base_link``, and its gripper."""
    import mujoco

    parts = r2_proxy_mjcf_parts()
    xml = (
        '<mujoco><compiler angle="radian" autolimits="true"/>'
        f"<default>{parts['default']}</default>"
        f"<worldbody>{parts['body']}</worldbody>"
        f"<actuator>{parts['actuator']}</actuator>"
        f"<equality>{parts['equality']}</equality>"
        f"<contact>{parts['contact']}</contact></mujoco>"
    )
    return mujoco.MjSpec.from_string(xml), PROXY_GRIPPER


def _urdf_origin(xyz: np.ndarray, rpy: np.ndarray | None = None) -> str:
    rpy = np.zeros(3) if rpy is None else rpy
    return f'<origin xyz="{_fmt(xyz)}" rpy="{_fmt(rpy)}"/>'


def _urdf_capsule(end: np.ndarray, radius: float) -> str:
    """URDF has no capsule; emit a cylinder along ``end`` with sphere caps."""
    length = float(np.linalg.norm(end))
    if length < 1e-6:
        return f'<geometry><sphere radius="{radius}"/></geometry>', _urdf_origin(
            np.zeros(3)
        )
    z = end / length
    rot = Rotation.align_vectors([z], [[0.0, 0.0, 1.0]])[0]
    rpy = rot.as_euler("xyz")
    geometry = (
        f'<geometry><cylinder radius="{radius}" length="{length:.6g}"/></geometry>'
    )
    return geometry, _urdf_origin(end / 2, rpy)


def build_r2_proxy_urdf() -> str:
    """Return the R2 proxy as a URDF string.

    Joint names, origins, axes, and limits equal the MJCF proxy; capsules
    become cylinders, and each gripper keeps its two prismatic fingers and a
    fixed ``<side>_tcp`` link at R2's TCP.
    """
    torso = r2_torso_position()
    out = [
        '<?xml version="1.0"?>',
        '<robot name="r2_proxy">',
        '  <link name="base_link"/>',
    ]
    out += [
        '  <link name="torso_link">',
        '    <collision><origin xyz="-0.03 0 0.12"/>'
        '<geometry><box size="0.18 0.24 0.32"/></geometry></collision>',
        "  </link>",
        '  <joint name="torso_fixed" type="fixed"><parent link="base_link"/>'
        f'<child link="torso_link"/>{_urdf_origin(torso)}</joint>',
    ]
    for side in ARM_SIDES:
        geo = r2_arm_geometry(side)
        parent = f"{side}_shoulder_mount"
        out += [
            f'  <link name="{parent}"/>',
            f'  <joint name="{parent}_fixed" type="fixed"><parent link="torso_link"/>'
            f'<child link="{parent}"/>{_urdf_origin(geo.mount_pos)}</joint>',
        ]
        for i in range(7):
            link = f"{side}_link{i + 1}"
            geometry, origin = _urdf_capsule(geo.joint_offsets[i + 1], _LINK_RADII[i])
            mass = _LINK_MASSES[i]
            out += [
                f'  <link name="{link}">',
                f"    <inertial>{_urdf_origin(geo.joint_offsets[i + 1] / 2)}"
                f'<mass value="{mass}"/><inertia ixx="{mass * 0.004:.6g}" ixy="0" '
                f'ixz="0" iyy="{mass * 0.004:.6g}" iyz="0" izz="{mass * 0.004:.6g}"/>'
                "</inertial>",
                f"    <collision>{origin}{geometry}</collision>",
                f"    <visual>{origin}{geometry}</visual>",
                "  </link>",
                f'  <joint name="{geo.joint_names[i]}" type="revolute">'
                f'<parent link="{parent}"/><child link="{link}"/>'
                f"{_urdf_origin(geo.joint_offsets[i])}"
                f'<axis xyz="{_fmt(geo.joint_axes[i])}"/>'
                f'<limit lower="{geo.limits_low[i]:.6g}" upper="{geo.limits_high[i]:.6g}" '
                'effort="100" velocity="2.0"/></joint>',
            ]
            parent = link
        w, x, y, z = geo.flange_quat
        flange_rpy = Rotation.from_quat([x, y, z, w]).as_euler("xyz")
        w, x, y, z = geo.tcp_quat
        tcp_rpy = Rotation.from_quat([x, y, z, w]).as_euler("xyz")
        palm = np.asarray(_PALM_HALF) * 2
        out += [
            f'  <link name="{side}_gripper">',
            f'    <inertial><origin xyz="0 0 0.05"/><mass value="{_GRIPPER_MASS}"/>'
            '<inertia ixx="5e-4" ixy="0" ixz="0" iyy="5e-4" iyz="0" izz="5e-4"/>'
            "</inertial>",
            f'    <collision><origin xyz="0 0 {_PALM_HALF[2]:.6g}"/>'
            f'<geometry><box size="{_fmt(palm)}"/></geometry></collision>',
            "  </link>",
            f'  <joint name="{side}_flange_fixed" type="fixed"><parent link="{parent}"/>'
            f'<child link="{side}_gripper"/>'
            f"{_urdf_origin(geo.joint_offsets[7], flange_rpy)}</joint>",
            f'  <link name="{side}_tcp"/>',
            f'  <joint name="{side}_tcp_fixed" type="fixed"><parent link="{side}_gripper"/>'
            f'<child link="{side}_tcp"/>'
            f"{_urdf_origin(np.array([0.0, 0.0, _TCP_DEPTH]), tcp_rpy)}</joint>",
        ]
        fw, ft, fl = _FINGER_HALF
        for finger, sign in (("a", 1.0), ("b", -1.0)):
            out += [
                f'  <link name="{side}_finger_{finger}">',
                f'    <collision><origin xyz="0 {sign * ft:.6g} {_FINGER_CENTER_Z}"/>'
                f'<geometry><box size="{2 * fw:.6g} {2 * ft:.6g} {2 * fl:.6g}"/>'
                "</geometry></collision>",
                "  </link>",
                f'  <joint name="{side}_finger_{finger}_joint" type="prismatic">'
                f'<parent link="{side}_gripper"/><child link="{side}_finger_{finger}"/>'
                f'<axis xyz="0 {sign:g} 0"/>'
                f'<limit lower="0" upper="{GRIPPER_STROKE}" effort="{_GRIPPER_FORCE}" '
                'velocity="0.2"/>'
                + (
                    ""
                    if finger == "a"
                    else f'<mimic joint="{side}_finger_a_joint" multiplier="1"/>'
                )
                + "</joint>",
            ]
    out.append("</robot>")
    return "\n".join(out) + "\n"

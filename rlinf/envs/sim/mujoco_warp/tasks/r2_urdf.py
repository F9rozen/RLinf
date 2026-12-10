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

"""Load a Robbyant R2 dual-gripper URDF as a MuJoCo scene robot.

The robot gets the interface the R2 proxy has (see :class:`R2Gripper`):
arm position servos ``<joint>_servo``, gripper servos
``<side>_gripper_servo``, TCP sites ``<side>_tcp`` on ``<side>_tip_link``,
finger pad sites, and ``head_camera`` / ``<side>_wrist_camera`` on the
URDF's optical frames. The waist is fixed at its zero pose, the pose R2
datasets record TCPs in, and the neck looks down at the table as the head
camera of R2 tabletop datasets does.

The URDF's collision geoms collide with the scene and the cube, the two
hands collide with each other, and the rest of the robot does not collide
with itself. Fingertips touch the cube through box pads fitted to their
meshes instead of the URDF's fingertip spheres.
"""

from __future__ import annotations

import os
import re

import numpy as np
from scipy.spatial.transform import Rotation

from rlinf.envs.sim.mujoco_warp.tasks.r2_proxy import (
    ARM_KP,
    ARM_KV,
    ARM_SIDES,
    R2Gripper,
    r2_arm_geometry,
)

__all__ = ["r2_urdf_spec"]

# Collision bits: 0 scene, 1 cube, 2 robot, 3 left hand, 4 right hand.
_ROBOT_CONTYPE, _ROBOT_CONAFFINITY = 4, 3
_HAND_BITS = {"left": 8, "right": 16}
_COLLISION_GROUP, _VISUAL_GROUP = 3, 2
_GRIPPER_KP, _GRIPPER_KV, _GRIPPER_TORQUE = 10.0, 0.3, 2.0
_CAMERA_FOVY = 58.0
# Fingertip pad half thickness and half length along the finger, in metres.
_PAD_HALF = (None, 0.002, 0.008)
# Width each pad keeps off the fingertip mesh's sides, per side, in metres.
_PAD_EDGE_CLEARANCE = 0.0025
# Neck pitch in radians: its lower limit, head tilted down toward the table.
_NECK_PITCH = -0.698
# An optical frame looks along +z with +y down; a MuJoCo camera looks along -z with +y up.
_OPTICAL_TO_CAMERA = (0.0, 1.0, 0.0, 0.0)


def _load_spec(urdf_path: str) -> object:
    import mujoco

    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    with open(urdf_path, encoding="utf-8") as f:
        text = f.read()

    def absolute(match: re.Match) -> str:
        name = match.group(1)
        if name.startswith("package://"):
            raise ValueError(
                f"Expected mesh paths relative to the URDF, got {name!r} in {urdf_path}."
            )
        return f'filename="{os.path.normpath(os.path.join(urdf_dir, name))}"'

    text = re.sub(r'filename="([^"]+)"', absolute, text)
    text = re.sub(
        r"(<robot[^>]*>)",
        r'\1<mujoco><compiler fusestatic="false" discardvisual="false" '
        r'strippath="false"/></mujoco>',
        text,
        count=1,
    )
    return mujoco.MjSpec.from_string(text)


def _replace_fingertip_pads(spec: object) -> dict[str, np.ndarray]:
    """Swap each fingertip's largest collision sphere for a box pad on its inner face.

    The URDF approximates each fingertip by a 30 mm sphere that bulges 10 mm
    past the finger and is taller than a cube layer, so a hold on one layer
    drags the neighbouring layers. The pad's inner face, width, and tip end
    come from the fingertip mesh; its width keeps ``_PAD_EDGE_CLEARANCE`` off
    the mesh so a hold on one 19 mm layer clears the layers beside it.

    Returns:
        The pad centre on its inner face, in its fingertip body frame, per body.
    """
    import mujoco

    model = spec.compile()
    pads = {}
    for side in ARM_SIDES:
        for finger, inward in (("a", -1.0), ("l", 1.0)):
            name = f"{side}_finger_{finger}_tip"
            body = spec.body(name)
            bid = model.body(name).id
            verts = []
            for g in range(model.ngeom):
                if (
                    model.geom_bodyid[g] != bid
                    or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
                ):
                    continue
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
                rot = np.zeros(9)
                mujoco.mju_quat2Mat(rot, model.geom_quat[g])
                verts.append(v @ rot.reshape(3, 3).T + model.geom_pos[g])
            if not verts:
                raise ValueError(f"Expected a visual mesh on {name}, found none.")
            verts = np.concatenate(verts)
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            spheres = [
                g
                for g in body.geoms
                if g.type == mujoco.mjtGeom.mjGEOM_SPHERE
                and (g.contype or g.conaffinity)
            ]
            if not spheres:
                raise ValueError(f"Expected collision spheres on {name}, found none.")
            spec.delete(max(spheres, key=lambda g: g.size[0]))
            inner = hi[1] if inward > 0 else lo[1]
            centre = np.array([0.0, inner, hi[2] - _PAD_HALF[2]])
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[
                    0.5 * (hi[0] - lo[0]) - _PAD_EDGE_CLEARANCE,
                    _PAD_HALF[1],
                    _PAD_HALF[2],
                ],
                pos=centre - np.array([0.0, inward * _PAD_HALF[1], 0.0]),
                contype=1,
                conaffinity=1,
            )
            pads[name] = centre
    return pads


def r2_urdf_spec(urdf_path: str) -> tuple[object, R2Gripper]:
    """Return the R2 robot of ``urdf_path`` as an ``MjSpec`` and its gripper.

    Args:
        urdf_path: A Robbyant R2 URDF with two parallel grippers, such as
            ``R2_PVT1_with_dual_gripper_v2_local.urdf``. Mesh paths are relative
            to the URDF file.

    Returns:
        The robot spec and its gripper description.
    """
    import mujoco

    spec = _load_spec(urdf_path)
    arm_joints = {n for s in ARM_SIDES for n in r2_arm_geometry(s).joint_names}
    joint_names = {j.name for j in spec.joints}
    required = arm_joints | {f"{s}_finger_a_1_joint" for s in ARM_SIDES}
    missing = sorted(required - joint_names)
    if missing:
        raise ValueError(
            f"Expected R2 arm and gripper joints in {urdf_path}, missing {missing}."
        )
    neck = spec.joint("J_NeckPitch")
    if not np.allclose(neck.pos, 0.0):
        raise ValueError(
            f"Expected J_NeckPitch at the head_link origin, got {neck.pos}."
        )
    head = spec.body("head_link")
    head.quat = Rotation.from_rotvec(_NECK_PITCH * np.asarray(neck.axis)).as_quat(
        scalar_first=True
    )
    pads = _replace_fingertip_pads(spec)
    for joint in list(spec.joints):
        if joint.name in arm_joints:
            joint.armature, joint.damping = 0.05, [2.0, 0.0, 0.0]
        elif "finger" in joint.name:
            joint.armature, joint.damping = 1e-3, [0.02, 0.0, 0.0]
        else:
            spec.delete(joint)
    for body in spec.bodies:
        body.gravcomp = 1.0
    for eq in spec.equalities:
        eq.solref = [0.005, 1.0]

    hand_geoms = {
        id(g): side
        for side in ARM_SIDES
        for g in spec.body(f"{side}_gripper_base_link").find_all(
            mujoco.mjtObj.mjOBJ_GEOM
        )
    }
    other = {"left": "right", "right": "left"}
    for geom in spec.geoms:
        if not (geom.contype or geom.conaffinity):
            geom.group = _VISUAL_GROUP
            continue
        geom.group = _COLLISION_GROUP
        side = hand_geoms.get(id(geom))
        if side is None:
            geom.contype, geom.conaffinity = _ROBOT_CONTYPE, _ROBOT_CONAFFINITY
            continue
        geom.contype = _ROBOT_CONTYPE | _HAND_BITS[side]
        geom.conaffinity = _ROBOT_CONAFFINITY | _HAND_BITS[other[side]]
        geom.condim = 4
        geom.friction = [1.5, 0.02, 0.002]
        geom.solref = [0.004, 1.0]

    finger_range = None
    for side in ARM_SIDES:
        geo = r2_arm_geometry(side)
        for i, name in enumerate(geo.joint_names):
            act = spec.add_actuator(
                name=f"{name}_servo",
                target=name,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                ctrlrange=[geo.limits_low[i], geo.limits_high[i]],
            )
            act.set_to_position(kp=ARM_KP[i], kv=ARM_KV[i])
        driver = spec.joint(f"{side}_finger_a_1_joint")
        finger_range = tuple(float(v) for v in driver.range)
        act = spec.add_actuator(
            name=f"{side}_gripper_servo",
            target=driver.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=list(finger_range),
            forcerange=[-_GRIPPER_TORQUE, _GRIPPER_TORQUE],
        )
        act.set_to_position(kp=_GRIPPER_KP, kv=_GRIPPER_KV)

        spec.body(f"{side}_tip_link").add_site(name=f"{side}_tcp", size=[0.006])
        for finger in ("a", "l"):
            body = f"{side}_finger_{finger}_tip"
            spec.body(body).add_site(
                name=f"{side}_pad_{'a' if finger == 'a' else 'b'}",
                pos=pads[body],
                size=[0.004],
            )
        spec.body(f"camera_{side}_hand_color_optical_frame_fake").add_camera(
            name=f"{side}_wrist_camera", quat=_OPTICAL_TO_CAMERA, fovy=_CAMERA_FOVY
        )
    spec.body("camera_head_color_optical_frame_fake").add_camera(
        name="head_camera", quat=_OPTICAL_TO_CAMERA, fovy=_CAMERA_FOVY
    )
    # The finger joint opens at 0 and closes at the top of its range.
    gripper = R2Gripper(
        joint="{side}_finger_a_1_joint",
        joint_open=finger_range[0],
        joint_closed=finger_range[1],
    )
    return spec, gripper

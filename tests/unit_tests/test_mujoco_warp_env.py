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

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from rlinf.envs.sim.mujoco_warp.tasks import make_task
from rlinf.envs.sim.mujoco_warp.tasks.r2_proxy import (
    ARM_SIDES,
    build_r2_proxy_urdf,
    r2_arm_geometry,
    r2_proxy_mjcf_parts,
)
from rlinf.envs.sim.mujoco_warp.tasks.rubiks_cube import (
    FACE_NAMES,
    CubeMechanismConfig,
    RubiksCubeMechanism,
)
from rlinf.robotics.parts.arms.r2 import (
    R2_LEFT_ARM_JOINTS,
    R2_LEFT_ARM_LIMITS_HIGH,
    R2_LEFT_ARM_LIMITS_LOW,
    R2_RIGHT_ARM_JOINTS,
    R2_RIGHT_ARM_LIMITS_HIGH,
    R2_RIGHT_ARM_LIMITS_LOW,
    compute_r2_arm_fk_and_jacobian,
)

U, D, F, B, L, R = range(6)
CFG = CubeMechanismConfig()


def _mechanism(num_envs: int = 1) -> RubiksCubeMechanism:
    return RubiksCubeMechanism(num_envs, torch.device("cpu"), CFG)


def _angles(**faces: float) -> torch.Tensor:
    angles = torch.zeros(1, 6)
    for face, value in faces.items():
        angles[0, FACE_NAMES.index(face)] = value
    return angles


def test_turning_a_face_past_the_lock_angle_holds_the_orthogonal_faces():
    mech = _mechanism()
    still = torch.zeros(1, 6)
    mech.update(_angles(U=CFG.lock_angle + 0.01), still)
    assert mech.active_axis.tolist() == [2]
    assert mech.locked_faces()[0].tolist() == [False, False, True, True, True, True]

    torques = mech.update(_angles(U=0.5, F=0.05, L=-0.05), still)
    assert torques[0, F] < 0 and torques[0, L] > 0
    assert torques[0, F] == pytest.approx(-CFG.lock_stiffness * 0.05)
    # U and D turn freely about the active axis; U is outside the detent window.
    assert torques[0, U] == 0.0 and torques[0, D] == 0.0


def test_lock_releases_only_once_the_active_axis_settles_on_a_snap():
    mech = _mechanism()
    mech.update(_angles(U=0.5), torch.zeros(1, 6))
    near = _angles(U=math.pi / 2 - 0.5 * CFG.release_angle)
    moving = torch.zeros(1, 6)
    moving[0, U] = 2 * CFG.release_speed
    mech.update(near, moving)
    assert mech.active_axis.tolist() == [2]
    mech.update(near, torch.zeros(1, 6))
    assert mech.active_axis.tolist() == [RubiksCubeMechanism.NO_AXIS]


def test_detent_pulls_an_unlocked_face_toward_its_nearest_quarter_turn():
    mech = _mechanism()
    still = torch.zeros(1, 6)
    below = mech.update(_angles(R=math.pi / 2 - 0.05), still)
    above = mech.update(_angles(R=math.pi / 2 + 0.05), still)
    assert below[0, R] > 0 > above[0, R]
    outside = mech.update(_angles(R=math.pi / 4 - 0.01), still)
    assert outside[0, R] == 0.0


def test_lock_state_is_independent_per_world():
    mech = _mechanism(num_envs=2)
    angles = torch.zeros(2, 6)
    angles[1, F] = 0.5
    mech.update(angles, torch.zeros(2, 6))
    assert mech.active_axis.tolist() == [RubiksCubeMechanism.NO_AXIS, 0]
    mech.reset(torch.tensor([1]))
    assert mech.active_axis.tolist() == [RubiksCubeMechanism.NO_AXIS] * 2


def test_proxy_arms_carry_r2_joint_names_and_limits():
    expected = {
        "left": (R2_LEFT_ARM_JOINTS, R2_LEFT_ARM_LIMITS_LOW, R2_LEFT_ARM_LIMITS_HIGH),
        "right": (
            R2_RIGHT_ARM_JOINTS,
            R2_RIGHT_ARM_LIMITS_LOW,
            R2_RIGHT_ARM_LIMITS_HIGH,
        ),
    }
    urdf = ET.fromstring(build_r2_proxy_urdf())
    urdf_joints = {j.get("name"): j for j in urdf.iter("joint")}
    for side in ARM_SIDES:
        names, low, high = expected[side]
        geo = r2_arm_geometry(side)
        assert geo.joint_names == tuple(names)
        np.testing.assert_allclose(geo.limits_low, low)
        np.testing.assert_allclose(geo.limits_high, high)
        for name, lo, hi in zip(names, low, high):
            limit = urdf_joints[name].find("limit")
            assert urdf_joints[name].get("type") == "revolute"
            assert float(limit.get("lower")) == pytest.approx(lo, abs=1e-5)
            assert float(limit.get("upper")) == pytest.approx(hi, abs=1e-5)


def test_proxy_tcp_matches_r2_forward_kinematics():
    mujoco = pytest.importorskip("mujoco")
    parts = r2_proxy_mjcf_parts()
    xml = (
        f"<mujoco><default>{parts['default']}</default>"
        f"<worldbody>{parts['body']}</worldbody>"
        f"<actuator>{parts['actuator']}</actuator>"
        f"<equality>{parts['equality']}</equality></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for side in ARM_SIDES:
        geo = r2_arm_geometry(side)
        adr = [model.joint(name).qposadr[0] for name in geo.joint_names]
        for _ in range(20):
            q = rng.uniform(geo.limits_low, geo.limits_high)
            data.qpos[adr] = q
            mujoco.mj_kinematics(model, data)
            pos, rpy, _, _ = compute_r2_arm_fk_and_jacobian(side, q)
            site = model.site(f"{side}_tcp").id
            np.testing.assert_allclose(data.site_xpos[site], pos, atol=1e-5)
            np.testing.assert_allclose(
                data.site_xmat[site].reshape(3, 3),
                Rotation.from_euler("xyz", rpy).as_matrix(),
                atol=1e-5,
            )


def test_make_task_rejects_unknown_tasks_and_stray_locomotion_settings():
    with pytest.raises(ValueError, match="Unknown mujoco_warp task"):
        make_task("unknown", seed=0, task_cfg={})
    with pytest.raises(ValueError, match="takes no task_cfg"):
        make_task("hopper", seed=0, task_cfg={"action_mode": "delta"})


def test_rubiks_cube_task_reads_its_settings_from_hydra_config():
    task_cfg = OmegaConf.create(
        {"cube_position": [0.4, 0.0, 1.1], "mechanism": {"lock_angle": 0.2}}
    )
    task = make_task("r2_rubiks_cube", seed=0, task_cfg=dict(task_cfg))
    assert task.config.cube_position == (0.4, 0.0, 1.1)
    assert task.config.mechanism == CubeMechanismConfig(lock_angle=0.2)


def test_rubiks_cube_env_reports_r2_state_and_phase_metrics():
    pytest.importorskip("mujoco_warp")
    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

    env = MujocoWarpEnv(
        {
            "task_name": "r2_rubiks_cube",
            "device": "cpu",
            "max_episode_steps": 5,
            "task_cfg": {"action_mode": "delta"},
        },
        num_envs=2,
    )
    obs, _ = env.reset()
    assert obs["states"].shape == (2, 56)
    assert env.action_space.shape == (16,)
    # Left gripper starts closed on the cube; the right one starts open.
    assert obs["states"][:, 20].lt(0.9).all() and obs["states"][:, 21].gt(0.99).all()

    obs, reward, terminated, truncated, info = env.step(torch.zeros(2, 16))
    assert obs["states"].shape == (2, 56) and reward.shape == (2,)
    assert not terminated.any() and not truncated.any()
    assert set(info["episode"]) >= {"success", "success_once", "twist_once"}
    env.close()

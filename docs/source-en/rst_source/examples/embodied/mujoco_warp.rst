MuJoCo Warp RL
==============

.. figure:: https://raw.githubusercontent.com/google-deepmind/mujoco_warp/main/benchmarks/humanoid/rollout_three_humanoids.webp
   :align: center
   :width: 90%

   Three humanoids simulated by MuJoCo Warp (image: `MuJoCo Warp <https://github.com/google-deepmind/mujoco_warp>`__).

Use this recipe to train an MLP policy with PPO on five classic MuJoCo locomotion tasks and on an R2 dual-arm Rubik's cube task. `MuJoCo Warp (MJWarp) <https://github.com/google-deepmind/mujoco_warp>`__ runs the worlds in one RLinf env worker together on an NVIDIA GPU. Each physics substep is one batched call, and a control step repeats that call for the task's frame skip: 5 for half_cheetah, ant, and humanoid, and 4 for hopper and walker2d. This page covers how those tasks are defined, their dimensions, installation, launch commands, and validation results.

Overview
--------

Choose a task and train a low-dimensional policy through RLinf's actor, rollout, and env workers.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      MLP

   .. grid-item-card:: Algorithms
      :text-align: center

      PPO

   .. grid-item-card:: Tasks
      :text-align: center

      half_cheetah · hopper · walker2d · ant · humanoid · r2_rubiks_cube

   .. grid-item-card:: Hardware
      :text-align: center

      1 node · 1 NVIDIA GPU

| **You'll do:** install → pick a task → launch training → watch ``eval/env/return``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · an NVIDIA GPU for training; CPU is supported for environment development.

Tasks
~~~~~

Select a task with ``env.train.task_name`` and ``env.eval.task_name``, and match the policy dimensions to the task.

.. list-table::
   :header-rows: 1
   :widths: 24 16 16 44

   * - Task
     - Obs dim
     - Act dim
     - Termination
   * - ``half_cheetah``
     - 17
     - 6
     - Only the episode step limit.
   * - ``hopper``
     - 11
     - 3
     - Unhealthy torso height or angle, or non-finite state.
   * - ``walker2d``
     - 17
     - 6
     - Unhealthy torso height or angle, or non-finite state.
   * - ``ant``
     - 27
     - 8
     - Unhealthy torso height or non-finite state.
   * - ``humanoid``
     - 45
     - 17
     - Unhealthy torso height or non-finite state.
   * - ``r2_rubiks_cube``
     - 56
     - 16
     - Success, the cube dropping 10 cm, or non-finite state.

These five names are the built-in locomotion tasks shipped with this recipe. Every world in an env worker shares one batched physics state that loads an MJCF file or compiled MuJoCo model and advances all worlds together on each physics substep. Task wrappers supply the reward, termination, and initial state; adding a task with the same locomotion reward form only registers a new task specification and MJCF, while a custom observation or reward defines a dedicated task wrapper for that ``task_name``.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

Every episode truncates at ``max_episode_steps``. The table is the observation the policy reads and the reward the env returns.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Specification
   * - Observation
     - ``qpos`` without the global x position (and y position for 3D tasks), concatenated with ``qvel``.
   * - Action
     - Continuous actuator controls, clamped to each model's control range.
   * - Reward
     - Root-x velocity plus a task-specific alive bonus, minus ``ctrl_cost_weight * ||ctrl||^2``, multiplied by ``reward_scale`` (default ``1.0``).
   * - Prompt
     - Not used; this is a low-dimensional policy-control recipe.

half_cheetah, hopper, and walker2d use the same reward terms as Gymnasium MuJoCo v4. This recipe terminates hopper and walker2d on torso height, torso angle, or a non-finite state. Gymnasium v4 also clips joint velocities to ``[-10, 10]`` and terminates when the remaining state leaves ``(-100, 100)``.

Ant's control-cost weight is ``5e-4``, and its forward velocity is the root x speed. Gymnasium Ant-v4 uses weight ``0.5`` and the torso center-of-mass speed.

Humanoid's observation is the 45-dimensional ``qpos`` and ``qvel`` vector in the task table. Before ``reward_scale``, its reward is ``1.25 + root_x_velocity - 0.1 * ||ctrl||^2``. Gymnasium Humanoid-v4 observes 376 values, and its reward is ``5.0 + 1.25 * center-of-mass velocity - 0.1 * ||ctrl||^2``.

R2 Rubik's Cube
~~~~~~~~~~~~~~~

``r2_rubiks_cube`` runs a lightweight proxy of the Robbyant R2 at 30 Hz, the rate of R2 datasets. The proxy uses R2's two 7-DoF arms with their joint names, shoulder mounts, arm lengths, and joint limits; its links are capsules and each arm ends in a parallel gripper. Its TCP matches R2's forward kinematics.

To simulate the real robot instead, set ``env.train.task_cfg.robot_urdf`` and ``env.eval.task_cfg.robot_urdf`` to an R2 dual-gripper URDF such as ``R2_PVT1_with_dual_gripper_v2_local.urdf``. The robot then uses the URDF's meshes, collision spheres, linkage grippers, and cameras, with the head tilted down at the table.

Each episode starts with the cube in the left gripper and the right gripper above it. The right hand grasps the top face and turns it 90 degrees while the left hand holds the cube. It then regrasps the cube by its middle layer, and the left hand lets go. ``env/twist_once`` reports the turn and ``env/success_once`` the finished handover.

The cube has a hinge for each of its six faces. Once a face turns more than 8 degrees, the faces on the other two axes are held in place until the turn settles. Near every multiple of 90 degrees a detent torque pulls the face into place, so a turn does not stop askew.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Specification
   * - Observation
     - The 34-value R2 dataset state (arm joints, gripper openings, and both TCP poses), then the cube pose, face angles, turn progress, the phase, and each hand's offset from its grasp point.
   * - Action
     - Left arm joints, left gripper, right arm joints, right gripper. ``action_mode: delta`` (default) moves joint targets by at most ``max_joint_step`` per step; ``absolute`` takes joint targets and gripper openings as R2 datasets record them.
   * - Reward
     - Dense shaping for reaching, grasping, and turning, then a bonus for the handover; set ``reward_scale`` to scale it.

.. note::

   MJWarp has no PGS solver. On load, a model whose solver is already PGS is switched to CG. Among the shipped assets, only humanoid sets ``solver="PGS"``, so its contact dynamics differ from Gymnasium's MuJoCo CPU backend.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: MLP

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --env mujoco_warp && source .venv/bin/activate

      The installer pins ``mujoco-warp==3.17.0`` and ``warp-lang==1.16.0``. This verified combination works with CUDA 12 drivers and avoids resolving CUDA 13-only Warp wheels during driverless Docker builds.

      **2. Launch**

      No pretrained checkpoint is needed; the MLP policy trains from scratch.

      .. list-table::
         :header-rows: 1
         :widths: 26 48 26

         * - Recipe
           - Config
           - Command suffix
         * - MLP + PPO
           - ``examples/embodiment/config/mujoco_warp_ppo_mlp.yaml`` (env: ``env/mujoco_warp.yaml``)
           - ``mujoco_warp_ppo_mlp``
         * - MLP + PPO, R2 cube
           - ``examples/embodiment/config/mujoco_warp_r2_rubiks_cube_ppo_mlp.yaml`` (env: ``env/mujoco_warp_r2_rubiks_cube.yaml``)
           - ``mujoco_warp_r2_rubiks_cube_ppo_mlp``

      Launch the default ``half_cheetah`` recipe from the repository root:

      .. code-block:: bash

         bash examples/embodiment/run_embodiment.sh mujoco_warp_ppo_mlp

      Override both env task names and the actor dimensions to train another task (see the Tasks table for dimension pairs):

      .. code-block:: bash

         bash examples/embodiment/run_embodiment.sh mujoco_warp_ppo_mlp \
             env.train.task_name=humanoid env.eval.task_name=humanoid \
             actor.model.obs_dim=45 actor.model.action_dim=17

      Launch the R2 Rubik's cube task:

      .. code-block:: bash

         bash examples/embodiment/run_embodiment.sh mujoco_warp_r2_rubiks_cube_ppo_mlp

      Tune ``env.train.total_num_envs``, ``actor.micro_batch_size``, and ``actor.global_batch_size`` for your GPU memory.

Visualization and Results
-------------------------

Launch TensorBoard from the repository root:

.. code-block:: bash

   tensorboard --logdir ../results --port 6006

Watch ``eval/env/return`` for the mean evaluation episode return and ``env/return`` for training episode returns. See :doc:`Training metrics <../../reference/metrics>` for the shared metric definitions. For standalone checkpoint evaluation, run ``run_embodiment.sh`` with ``runner.only_eval=true`` and ``runner.ckpt_path=/path/to/checkpoint``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Validation
     - Result
   * - One-epoch CI recipe
     - Two parallel worlds complete rollout, advantage computation, and one PPO update on one NVIDIA GPU.
   * - 20-step PPO recipe
     - On one A800, ``env/return`` increased from -268.66 at step 1 to 867.35 at step 20. ``eval/env/return`` was 726.50 at step 10 and 1246.81 at step 20.
   * - R2 cube task
     - On one A800, a scripted joint-space expert completes the turn and the handover in 8 of 8 worlds. A 3-epoch PPO run with 128 worlds completes; success stays at 0, so the task needs longer training than this check.

Video recording is disabled by default. Enable it for evaluation with:

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh mujoco_warp_ppo_mlp \
       env.eval.video_cfg.save_video=true

Evaluation videos are written under the run's ``video/eval`` directory. MJWarp still runs the physics. The environment copies each world's ``qpos``, ``qvel``, and ``ctrl`` into native MuJoCo and renders RGB frames; the video wrapper writes those frames to MP4. Recording adds device-to-host synchronization and per-world rendering, so leave it off for throughput runs. Use ``render_width`` and ``render_height`` for the per-world resolution, and ``video_cfg.fps`` to override the default control frequency.

The first simulation step JIT-compiles MJWarp kernels and can take longer than later steps.

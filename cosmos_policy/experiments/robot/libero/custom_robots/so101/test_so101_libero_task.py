"""Smoke test: wire OnTheGroundSO101 into the simplest libero_object task
("pick up the alphabet soup and place it in the basket") and confirm:
  - the env loads with SO-101 in place of the default Panda,
  - agentview + wrist ("robot0_eye_in_hand") cameras render,
  - the dedicated gripper action dimension (SO101Gripper) actually opens/closes the jaw,
  - the bddl success condition can be evaluated (env.check_success()).

This does not try to actually solve the task via scripted or learned Cartesian control --
an untrained/no-op arm policy has no reason to succeed, and OSC_POSE tracking through
SO-101's <position>-type arm actuators is a separate, pre-existing issue (every robosuite
controller writes computed torques into sim.data.ctrl, which only matches <motor> actuators;
Panda's arm uses <motor>, SO-101's uses <position> to mirror the real servo hardware). This
test only verifies the plumbing: robot, cameras, action space, gripper actuation, success check.

Run with:
    uv run --extra cu128 --group libero --python 3.10 \
        python cosmos_policy/experiments/robot/libero/custom_robots/so101/test_so101_libero_task.py
"""

import os

import imageio
import numpy as np
from libero.libero import benchmark

# Importing this module registers "SO101"/"OnTheGroundSO101" with robosuite.
import cosmos_policy.experiments.robot.libero.custom_robots.so101.so101_robot  # noqa: F401
from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env

_OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict["libero_object"]()
    task = task_suite.get_task(0)  # "pick up the alphabet soup and place it in the basket"
    print(f"Task: {task.name} -- '{task.language}'")

    # robots=["SO101"]: Libero_Floor_Manipulation (the problem class for this bddl file)
    # rewrites this to "OnTheGroundSO101" internally -- see libero_floor_manipulation.py.
    env, task_description = get_libero_env(task, model_family="cosmos_policy", resolution=256, robots=["SO101"])
    print(f"Loaded env, task_description='{task_description}'")
    print(f"Robot in sim: {type(env.robots[0]).__name__}, action_dim={env.env.action_dim}")

    obs = env.reset()
    assert "agentview_image" in obs, "agentview camera did not render"
    assert "robot0_eye_in_hand_image" in obs, "wrist camera did not render"
    print(f"agentview_image shape: {obs['agentview_image'].shape}")
    print(f"robot0_eye_in_hand_image shape: {obs['robot0_eye_in_hand_image'].shape}")

    imageio.imwrite(os.path.join(_OUT_DIR, "libero_task_agentview.png"), obs["agentview_image"][::-1])
    imageio.imwrite(os.path.join(_OUT_DIR, "libero_task_wrist.png"), obs["robot0_eye_in_hand_image"][::-1])
    print("Saved libero_task_agentview.png and libero_task_wrist.png")

    # action = [dx, dy, dz, drx, dry, drz, gripper]: OSC_POSE's 6D pose delta plus SO101Gripper's
    # own dedicated open/close dimension (see so101_gripper.py -- the jaw is a real GripperModel
    # now, not folded into the arm's OSC-controlled joints).
    action_dim = env.env.action_dim
    assert action_dim == 7, f"expected 7D action (6 pose + 1 dedicated gripper dim), got {action_dim}"

    robot = env.robots[0]
    jaw_qpos_idx = robot._ref_gripper_joint_pos_indexes[0]
    zero_pose = np.zeros(6)

    for _ in range(20):
        obs, reward, done, info = env.step(np.concatenate([zero_pose, [0.0]]))

    # Verify the dedicated gripper action dimension actually drives the jaw across its full
    # physical range (-0.1745 open .. 1.7453 closed, per gripper.xml's ctrlrange).
    open_angle = env.env.sim.data.qpos[jaw_qpos_idx]
    for _ in range(50):
        obs, reward, done, info = env.step(np.concatenate([zero_pose, [1.0]]))  # close
    closed_angle = env.env.sim.data.qpos[jaw_qpos_idx]
    for _ in range(50):
        obs, reward, done, info = env.step(np.concatenate([zero_pose, [-1.0]]))  # open
    reopened_angle = env.env.sim.data.qpos[jaw_qpos_idx]
    print(f"jaw angle: start={open_angle:.3f} -> after close action={closed_angle:.3f} -> after open action={reopened_angle:.3f}")
    assert closed_angle > 1.5, f"gripper close action (+1) did not close the jaw: {closed_angle}"
    assert reopened_angle < 0.0, f"gripper open action (-1) did not open the jaw: {reopened_angle}"

    success = env.check_success()
    print(f"check_success() returned: {success} (expected False -- no-op actions can't solve the task)")
    assert isinstance(success, (bool, np.bool_))

    print("SUCCESS: SO-101 is wired into the libero_object task, cameras render, the dedicated")
    print("gripper action opens/closes the jaw, and the bddl success condition evaluates.")
    env.close()


if __name__ == "__main__":
    main()

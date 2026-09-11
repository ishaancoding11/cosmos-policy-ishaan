"""Smoke test: load SO-101 into a simple robosuite scene and drive it with direct joint
(qpos) control, verifying the joints actually move and settle near the commanded targets.

Run with:
    uv run --extra cu128 --group libero --python 3.10 \
        python cosmos_policy/experiments/robot/libero/custom_robots/so101/test_so101_joint_control.py
"""

import numpy as np
import robosuite as suite

# Importing this module registers "SO101"/"OnTheGroundSO101" with robosuite.
import cosmos_policy.experiments.robot.libero.custom_robots.so101.so101_robot  # noqa: F401


def main():
    env = suite.make(
        env_name="Lift",
        robots="SO101",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
    )
    env.reset()

    robot = env.robots[0]
    # Arm (5 joints) and gripper (1 joint) are now separate robosuite models -- SO101Gripper
    # is a real GripperModel merged onto the arm's eef body, not an extra arm joint -- so
    # their qpos indexes and actuator names live on robot.robot_model and robot.gripper
    # respectively.
    joint_indexes = list(robot._ref_joint_pos_indexes) + list(robot._ref_gripper_joint_pos_indexes)
    n_joints = len(joint_indexes)
    print(f"Loaded SO101 with {n_joints} joints, qpos indexes: {joint_indexes}")
    assert n_joints == 6, f"expected 6 joints (5 arm + 1 gripper jaw), got {n_joints}"

    start_qpos = env.sim.data.qpos[joint_indexes].copy()
    print("Start qpos:", start_qpos)

    # Command a joint delta via JOINT_POSITION-style raw actuator ctrl and step the sim
    # directly (bypassing the controller/action-space plumbing, which is LIBERO's concern,
    # not this test's -- we just want to confirm the actuators move the right joints).
    target_qpos = start_qpos + np.array([0.3, -0.2, 0.2, -0.15, 0.25, 0.3])
    actuator_names = list(robot.robot_model.actuators) + list(robot.gripper.actuators)
    ctrl_indexes = [env.sim.model.actuator_name2id(name) for name in actuator_names]
    print("Actuator names:", actuator_names)

    for _ in range(200):
        env.sim.data.ctrl[ctrl_indexes] = target_qpos
        env.sim.step()

    end_qpos = env.sim.data.qpos[joint_indexes].copy()
    print("End qpos:", end_qpos)
    print("Target qpos:", target_qpos)

    err = np.abs(end_qpos - target_qpos)
    print("Abs error per joint:", err)
    assert np.all(err < 0.05), f"joints did not converge to target: error={err}"

    print("SUCCESS: SO-101 loaded in robosuite Lift env, and both arm and gripper joint")
    print("position control work (gripper is now a real GripperModel, see so101_gripper.py).")
    env.close()


if __name__ == "__main__":
    main()

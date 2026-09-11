"""Scripted pick-and-place attempt: SO-101 reaches for the alphabet soup can in the
libero_object task ("pick up the alphabet soup and place it in the basket"), closes its
gripper on it, lifts, moves over the basket, and releases.

This bypasses env.step()'s OSC_POSE action interface entirely and drives the arm through
direct joint-space position control instead: test_so101_joint_control.py already showed
SO-101's <position>-type arm actuators track direct qpos targets well, but a live OSC_POSE
probe (see conversation, not checked into a test file) showed the controller's torque output
written into those same position actuators makes a joint saturate at its limit within ~20
steps and never recovers -- expected, since OSC_POSE computes torques assuming <motor>
actuators, and a torque-scale number fed to a <position> actuator is read as an absolute
angle target. So each waypoint below is solved as a small inverse-kinematics problem (damped
least squares on the eef site's Jacobian, position-only -- SO-101 has 5 DOF and is not fully
6-DOF pose controllable) and then physically driven there via direct actuator ctrl, exactly
like the validated joint-control test.

Note on the robot's base position: LIBERO's floor domain (bddl_base_domain.py's
`_arena_type == "floor"` branch, which libero_object uses) places the robot at a *fixed*
`base_xpos_offset["empty"]`, not scaled to the robot's size. SO-101's default copied Panda's
value verbatim ((-0.6, 0, 0)), which put the base ~0.5-0.65m from this task's soup/basket --
outside SO-101's real ~0.3m reach, so nothing was ever reachable. so101_robot.py now overrides
"empty" to (-0.15, 0, 0), picked by sweeping candidates against this same IK solve for the
soup and basket positions and keeping the value with the largest convergence margin.

The IK also constrains orientation, not just position -- specifically, it points the
gripper's approach axis straight down (world -Z) so the jaw closes around the can from
directly above instead of swiping in at whatever angle a position-only solve happens to
produce. Empirically (see check_eef_frame diagnostic, not checked into a test file), the
eef site's local +Y axis is the one that points "up away from the object" across the arm's
reachable poses, so the target orientation aligns local +Y with world +Z. SO-101 has 5 DOF,
which exactly matches the 5 scalar constraints of "3D position + 2D axis alignment" (axis
alignment is only a 2-constraint condition -- rotation about the aligned axis itself is
left free, which doesn't matter for grasping a cylindrical can), so this is normally solvable
without a redundant/underdetermined system, unlike a full 6-DOF position+orientation target.

Run with:
    uv run --extra cu128 --group libero --python 3.10 \
        python cosmos_policy/experiments/robot/libero/custom_robots/so101/rollout_so101_pick_place.py
"""

import os

import imageio
import numpy as np
from libero.libero import benchmark

# Importing this module registers "SO101"/"OnTheGroundSO101" with robosuite.
import cosmos_policy.experiments.robot.libero.custom_robots.so101.so101_robot  # noqa: F401
from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env

_OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_EEF_SITE = "gripper0_grip_site"
# The eef site's local +Y axis points "up away from the object" across the arm's reachable
# poses (see module docstring) -- aligning it with world +Z points the gripper straight down.
_LOCAL_UP_AXIS = 1
_WORLD_UP = np.array([0.0, 0.0, 1.0])


def _skew(v):
    """3x3 skew-symmetric matrix of v, such that skew(v) @ x == cross(v, x)."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )


def solve_ik(
    env,
    arm_qpos_idx,
    jnt_range,
    target_pos,
    target_up_axis=_WORLD_UP,
    orient_weight=1.0,
    max_iters=300,
    tol=2e-3,
    orient_tol=0.05,
    damping=0.05,
):
    """Kinematics-only IK (mj_forward, no dynamics): finds arm qpos reaching target_pos with
    the eef's local +Y axis (see _LOCAL_UP_AXIS) aligned with target_up_axis (world +Z by
    default, i.e. gripper pointing straight down for a top-down grasp).

    Position (3 constraints) and axis alignment (2 constraints, since rotation about the
    aligned axis is left free) are stacked into a single damped-least-squares solve using the
    site's position and rotation Jacobians. Set orient_weight=0 to fall back to a pure
    position solve (e.g. if a waypoint turns out to be orientation-unreachable).

    Mutates env.sim.data.qpos/qvel to try candidate configurations, then restores the real
    simulation state before returning -- the caller is responsible for physically driving the
    arm to the returned solution via actuator ctrl.
    """
    saved_qpos = env.sim.data.qpos.copy()
    saved_qvel = env.sim.data.qvel.copy()
    target_up_axis = target_up_axis / np.linalg.norm(target_up_axis)

    q = env.sim.data.qpos[arm_qpos_idx].copy()
    for _ in range(max_iters):
        env.sim.data.qpos[arm_qpos_idx] = q
        env.sim.forward()
        cur_pos = env.sim.data.get_site_xpos(_EEF_SITE).copy()
        pos_err = target_pos - cur_pos

        cur_up_axis = env.sim.data.get_site_xmat(_EEF_SITE).reshape(3, 3)[:, _LOCAL_UP_AXIS].copy()
        orient_err = target_up_axis - cur_up_axis

        if np.linalg.norm(pos_err) < tol and np.linalg.norm(orient_err) < orient_tol:
            break

        jacp = env.sim.data.get_site_jacp(_EEF_SITE)[:, arm_qpos_idx]
        jacr = env.sim.data.get_site_jacr(_EEF_SITE)[:, arm_qpos_idx]
        # d(cur_up_axis)/dq ~= -skew(cur_up_axis) @ jacr @ dq (a fixed body vector's world
        # direction changes as omega x axis under an angular velocity omega = jacr @ dq).
        J_orient = -_skew(cur_up_axis) @ jacr

        J = np.vstack([jacp, orient_weight * J_orient])
        err = np.concatenate([pos_err, orient_weight * orient_err])

        JJt = J @ J.T + (damping**2) * np.eye(J.shape[0])
        dq = J.T @ np.linalg.solve(JJt, err)
        q = np.clip(q + dq, jnt_range[:, 0], jnt_range[:, 1])

    env.sim.data.qpos[:] = saved_qpos
    env.sim.data.qvel[:] = saved_qvel
    env.sim.forward()
    return q


def main():
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict["libero_object"]()
    task = task_suite.get_task(0)  # "pick up the alphabet soup and place it in the basket"
    print(f"Task: {task.name} -- '{task.language}'")

    env, task_description = get_libero_env(task, model_family="cosmos_policy", resolution=256, robots=["SO101"])
    print(f"Loaded env, task_description='{task_description}'")

    obs = env.reset()
    robot = env.robots[0]
    arm_qpos_idx = list(robot._ref_joint_pos_indexes)
    arm_ctrl_idx = [env.sim.model.actuator_name2id(name) for name in robot.robot_model.actuators]
    jnt_range = np.array([env.sim.model.jnt_range[env.sim.model.joint_name2id(j)] for j in robot.robot_model.joints])

    gripper_ctrl_idx = env.sim.model.actuator_name2id(robot.gripper.actuators[0])
    gripper_range = env.sim.model.actuator_ctrlrange[gripper_ctrl_idx]
    # Empirically the jaw closes toward the low end of its ctrlrange and opens toward the
    # high end -- the opposite of the naive "low=open, high=closed" assumption -- confirmed by
    # rendering both extremes and checking which one drives the jaw into the grasped object.
    GRIP_CLOSED, GRIP_OPEN = gripper_range[0], gripper_range[1]

    soup_pos = obs["alphabet_soup_1_pos"].copy()
    basket_pos = obs["basket_1_pos"].copy()
    print(f"soup_pos={soup_pos}  basket_pos={basket_pos}  robot base_pos={robot.base_pos}")

    # (label, eef target position, gripper ctrl target, minimum hold steps once there)
    #
    # Grasp height (soup_pos + 0.10) was found empirically, not assumed: descending toward
    # soup_pos + 0.02 (2cm above the object's own origin) never got there -- the eef site
    # physically stalls around z=soup_pos+0.11, because at that reach distance it's SO-101's
    # own forearm/wrist link that first contacts the can (robot0_g11_col in sim contacts), not
    # the gripper's jaw. A rendered frame at soup_pos+0.10 confirmed the jaw sits right around
    # the can at that height, so that's used as the grasp point instead of a blind guess.
    waypoints = [
        ("reach above soup", soup_pos + np.array([0, 0, 0.20]), GRIP_OPEN, 40),
        ("descend to soup", soup_pos + np.array([0, 0, 0.10]), GRIP_OPEN, 40),
        ("close gripper", soup_pos + np.array([0, 0, 0.10]), GRIP_CLOSED, 60),
        ("lift", soup_pos + np.array([0, 0, 0.28]), GRIP_CLOSED, 40),
        ("move above basket", basket_pos + np.array([0, 0, 0.28]), GRIP_CLOSED, 40),
        ("lower into basket", basket_pos + np.array([0, 0, 0.18]), GRIP_CLOSED, 40),
        ("release", basket_pos + np.array([0, 0, 0.18]), GRIP_OPEN, 60),
        ("retreat", basket_pos + np.array([0, 0, 0.30]), GRIP_OPEN, 40),
    ]

    frames = []

    def capture():
        agentview = env.sim.render(camera_name="agentview", height=256, width=256)[::-1]
        wrist = env.sim.render(camera_name="robot0_eye_in_hand", height=256, width=256)[::-1]
        frames.append(np.concatenate([agentview, wrist], axis=1))

    # A position-servo joint takes time proportional to how far it must physically travel --
    # jumping straight to a distant target in a fixed, small step count causes it to still be
    # mid-swing when the phase ends (see conversation: fixed 100-150 step counts left ~0.1-0.5m
    # eef tracking error on the two largest transitions). So each phase's travel time scales
    # with the joint-space distance from where the arm actually is, then a ramped (not
    # step-discontinuous) ctrl target is used to reach it smoothly, plus a fixed hold afterward.
    STEPS_PER_RADIAN = 350
    MIN_TRAVEL_STEPS, MAX_TRAVEL_STEPS = 60, 450

    for label, target_pos, grip_target, hold_steps in waypoints:
        q_target = solve_ik(env, arm_qpos_idx, jnt_range, target_pos)
        q_start = env.sim.data.qpos[arm_qpos_idx].copy()
        travel_steps = int(np.clip(STEPS_PER_RADIAN * np.linalg.norm(q_target - q_start), MIN_TRAVEL_STEPS, MAX_TRAVEL_STEPS))

        for i in range(travel_steps):
            alpha = (i + 1) / travel_steps
            env.sim.data.ctrl[arm_ctrl_idx] = q_start + alpha * (q_target - q_start)
            env.sim.data.ctrl[gripper_ctrl_idx] = grip_target
            env.sim.step()
            capture()
        for _ in range(hold_steps):
            env.sim.data.ctrl[arm_ctrl_idx] = q_target
            env.sim.data.ctrl[gripper_ctrl_idx] = grip_target
            env.sim.step()
            capture()

        actual_pos = env.sim.data.get_site_xpos(_EEF_SITE).copy()
        actual_up_axis = env.sim.data.get_site_xmat(_EEF_SITE).reshape(3, 3)[:, _LOCAL_UP_AXIS]
        tilt_deg = np.degrees(np.arccos(np.clip(np.dot(actual_up_axis, _WORLD_UP), -1.0, 1.0)))
        soup_now = env.sim.data.get_body_xpos("alphabet_soup_1_main").copy()
        print(
            f"{label:20s} travel_steps={travel_steps:4d} target={target_pos} actual_eef={actual_pos} "
            f"err={np.linalg.norm(target_pos - actual_pos):.4f} tilt_from_top_down={tilt_deg:.1f}deg "
            f"soup_pos={soup_now}"
        )

    out_path = os.path.join(_OUT_DIR, "so101_pick_place.mp4")
    imageio.mimwrite(out_path, frames, fps=30, quality=8)
    print(f"Saved {len(frames)}-frame pick-and-place video to {out_path}")

    final_soup_pos = env.sim.data.get_body_xpos("alphabet_soup_1_main").copy()
    lifted = final_soup_pos[2] > soup_pos[2] + 0.03
    in_basket_xy = np.linalg.norm(final_soup_pos[:2] - basket_pos[:2]) < 0.12
    print(f"final soup_pos={final_soup_pos}  lifted_from_start={lifted}  ended_near_basket_xy={in_basket_xy}")
    print(f"check_success() returned: {env.check_success()}")
    env.close()


if __name__ == "__main__":
    main()

"""Runs a short SO-101 episode in the libero_object task with scripted actions and saves an
agentview + wrist side-by-side rollout video, as a final visual confirmation that the robot,
cameras, and dedicated gripper action all work together over a real episode (not just single
steps, like test_so101_libero_task.py checks).

The arm motion here is a slow scripted sweep, not an attempt to solve the task -- OSC_POSE
tracking through SO-101's <position>-type arm actuators is a separate, pre-existing issue (see
test_so101_libero_task.py's docstring), so this is not expected to pick up the object.

Run with:
    uv run --extra cu128 --group libero --python 3.10 \
        python cosmos_policy/experiments/robot/libero/custom_robots/so101/rollout_so101_video.py
"""

import os

import imageio
import numpy as np
from libero.libero import benchmark

# Importing this module registers "SO101"/"OnTheGroundSO101" with robosuite.
import cosmos_policy.experiments.robot.libero.custom_robots.so101.so101_robot  # noqa: F401
from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env

_OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_N_STEPS = 150


def main():
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict["libero_object"]()
    task = task_suite.get_task(0)  # "pick up the alphabet soup and place it in the basket"
    print(f"Task: {task.name} -- '{task.language}'")

    env, task_description = get_libero_env(task, model_family="cosmos_policy", resolution=256, robots=["SO101"])
    print(f"Loaded env, task_description='{task_description}'")

    obs = env.reset()
    frames = []
    rng = np.random.default_rng(0)

    for t in range(_N_STEPS):
        # Slow scripted sweep on the first two pose dims, sinusoidal gripper open/close, plus
        # a little noise so the episode isn't perfectly periodic.
        pose = np.zeros(6)
        pose[0] = 0.3 * np.sin(2 * np.pi * t / _N_STEPS)
        pose[2] = 0.2 * np.cos(2 * np.pi * t / _N_STEPS)
        pose += rng.normal(scale=0.02, size=6)
        gripper = 1.0 if (t // 30) % 2 == 0 else -1.0
        action = np.concatenate([pose, [gripper]])

        obs, reward, done, info = env.step(action)

        agentview = obs["agentview_image"][::-1]
        wrist = obs["robot0_eye_in_hand_image"][::-1]
        frames.append(np.concatenate([agentview, wrist], axis=1))

        if done:
            break

    out_path = os.path.join(_OUT_DIR, "so101_rollout.mp4")
    imageio.mimwrite(out_path, frames, fps=20, quality=8)
    print(f"Saved {len(frames)}-frame rollout video to {out_path}")

    success = env.check_success()
    print(f"check_success() returned: {success} (not expected to succeed -- scripted sweep, not a solved policy)")
    env.close()


if __name__ == "__main__":
    main()

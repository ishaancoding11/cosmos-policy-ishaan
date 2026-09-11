"""Runs the same scripted SO-101 pick-and-place attempt as rollout_so101_pick_place.py, but
additionally pipes the real rollout frames through the Cosmos Policy world model
(nvidia/Cosmos-Policy-LIBERO-Predict2-2B) to generate predicted future-frame hallucinations,
and saves a side-by-side "real vs. predicted" video alongside a plain replay -- the same two
video types run_libero_eval.py produces for a normal LIBERO eval episode.

The checkpoint was trained on Panda arm demonstrations, not SO-101, so its *actions* are not
expected to be meaningful here (and are discarded entirely -- SO-101 is still driven by the
same scripted IK waypoints as rollout_so101_pick_place.py). Its *future-frame predictions*
are queried anyway, purely to see what an out-of-distribution world model hallucinates when
shown a robot morphology it has never seen. SO-101's gripper is also 1-DOF (vs. Panda's 2-DOF
mirrored fingers), so its proprio is padded to the expected 9-dim shape by duplicating the
single jaw value -- again just a shape-compatibility shim, not a claim of correctness.

Run with:
    uv run --extra cu128 --group libero --python 3.10 \
        python cosmos_policy/experiments/robot/libero/custom_robots/so101/rollout_so101_with_future_img.py
"""

import os

import numpy as np
from libero.libero import benchmark

# Importing this module registers "SO101"/"OnTheGroundSO101" with robosuite.
import cosmos_policy.experiments.robot.libero.custom_robots.so101.so101_robot  # noqa: F401
from cosmos_policy.experiments.robot.cosmos_utils import get_action, get_model, init_t5_text_embeddings_cache, load_dataset_stats
from cosmos_policy.experiments.robot.libero.custom_robots.so101.rollout_so101_pick_place import _EEF_SITE, solve_ik
from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env, save_rollout_video, save_rollout_video_with_future_image_predictions
from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig

# How many replay-video frames elapse between world-model queries. Our capture cadence is one
# frame per raw physics step (30fps video), not one frame per LIBERO control step -- 30 frames
# is ~1 real second at that capture rate, which roughly matches the chunk_size=16 @ 16fps
# horizon the model was trained to predict across. This is purely a video-composition cadence
# (how often a new "predicted future" column appears); it's independent of cfg.chunk_size,
# which must stay at the model's actual trained value for the latent layout to decode correctly.
QUERY_STRIDE = 30


def build_cfg() -> PolicyEvalConfig:
    return PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_libero__inference_only",
        ckpt_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
        config_file="cosmos_policy/config/config.py",
        use_wrist_image=True,
        use_proprio=True,
        normalize_proprio=True,
        unnormalize_actions=True,
        dataset_stats_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json",
        t5_text_embeddings_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl",
        trained_with_image_aug=True,
        chunk_size=16,
        num_open_loop_steps=16,
        use_jpeg_compression=True,
        flip_images=True,
        num_denoising_steps_action=5,
        task_suite_name="libero_object",
    )


def get_current_observation(env):
    """Reads current primary/wrist images and proprio directly from sim state (no env.step()
    needed -- SO-101 is driven by direct actuator ctrl, not the OSC_POSE action interface)."""
    obs = env.env._get_observations(force_update=True)
    primary_image = obs["agentview_image"][::-1]
    wrist_image = obs["robot0_eye_in_hand_image"][::-1]
    gripper_qpos = np.atleast_1d(obs["robot0_gripper_qpos"])
    if gripper_qpos.shape[0] == 1:
        # SO-101's single-jaw gripper is 1-DOF; the checkpoint expects Panda's 2-DOF mirrored
        # fingers. Duplicate the single value to match the trained proprio dimensionality.
        gripper_qpos = np.concatenate([gripper_qpos, gripper_qpos])
    proprio = np.concatenate([gripper_qpos, obs["robot0_eef_pos"], obs["robot0_eef_quat"]]).astype(np.float32)
    return primary_image, wrist_image, proprio


def main():
    cfg = build_cfg()

    print("Loading Cosmos Policy world model (checkpoint trained on Panda, not SO-101)...")
    model, cosmos_config = get_model(cfg)
    dataset_stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)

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
    # See rollout_so101_pick_place.py: the jaw closes toward the low end of its ctrlrange and
    # opens toward the high end.
    GRIP_CLOSED, GRIP_OPEN = gripper_range[0], gripper_range[1]

    soup_pos = obs["alphabet_soup_1_pos"].copy()
    basket_pos = obs["basket_1_pos"].copy()
    print(f"soup_pos={soup_pos}  basket_pos={basket_pos}  robot base_pos={robot.base_pos}")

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

    replay_images = []
    replay_wrist_images = []
    future_image_predictions_list = []

    STEPS_PER_RADIAN = 350
    MIN_TRAVEL_STEPS, MAX_TRAVEL_STEPS = 60, 450

    query_idx = 0

    def maybe_query_world_model():
        nonlocal query_idx
        if len(replay_images) % QUERY_STRIDE != 0:
            return
        primary_image, wrist_image, proprio = get_current_observation(env)
        observation = {"primary_image": primary_image, "wrist_image": wrist_image, "proprio": proprio}
        action_return_dict = get_action(
            cfg,
            model,
            dataset_stats,
            observation,
            task_description,
            seed=42 + query_idx,
            randomize_seed=False,
            num_denoising_steps_action=cfg.num_denoising_steps_action,
            generate_future_state_and_value_in_parallel=True,
        )
        future_image_predictions_list.append(action_return_dict["future_image_predictions"])
        print(
            f"World model query {query_idx} (frame {len(replay_images)}): "
            f"predicted value = {action_return_dict['value_prediction']:.4f}"
        )
        query_idx += 1

    def capture():
        primary = env.sim.render(camera_name="agentview", height=256, width=256)[::-1]
        wrist = env.sim.render(camera_name="robot0_eye_in_hand", height=256, width=256)[::-1]
        replay_images.append(primary)
        replay_wrist_images.append(wrist)
        maybe_query_world_model()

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

        print(f"{label:20s} travel_steps={travel_steps:4d} -- {len(replay_images)} frames captured so far")

    success = env.check_success()
    print(f"check_success() returned: {success}")

    save_rollout_video(
        replay_images,
        idx=1,
        success=success,
        task_description=task_description,
    )

    future_primary_image_predictions = [x["future_image"] for x in future_image_predictions_list]
    future_wrist_image_predictions = [x["future_wrist_image"] for x in future_image_predictions_list]
    save_rollout_video_with_future_image_predictions(
        replay_images,
        idx=1,
        success=success,
        task_description=task_description,
        chunk_size=cfg.chunk_size,
        num_open_loop_steps=QUERY_STRIDE,
        rollout_wrist_images=replay_wrist_images,
        future_primary_image_predictions=future_primary_image_predictions,
        future_wrist_image_predictions=future_wrist_image_predictions,
        show_diff=False,
    )

    env.close()


if __name__ == "__main__":
    main()

# SO-101 Integration

This fork adds the [SO-101](https://github.com/TheRobotStudio/SO-ARM100) low-cost 5-DOF
hobbyist arm as a robosuite/LIBERO robot, so it can stand in for the default Franka Panda
in LIBERO scenes. The long-term goal (see the top-level [README](../README.md)) is
automating wet-lab pick-and-place with a real SO-101 arm; this integration is the
simulation-side groundwork for that.

<p align="center">
  <img src="../media/gifs/so101-pick-place.gif" width="600" alt="SO-101 arm performing a scripted pick-and-place of a soup can into a basket">
  <br>
  <sub><b>Scripted IK pick-and-place</b> — see <a href="#a-real-unresolved-limitation-osc_pose-doesnt-work">why this is scripted, not policy-driven</a>. Sped up 7×; <a href="../media/videos/so101-pick-place.mp4">full video</a>.</sub>
</p>

**Contents:** [Where the code lives](#where-the-code-lives) ·
[How SO-101 is modeled](#how-so-101-is-modeled) ·
[A real, unresolved limitation: OSC_POSE doesn't work](#a-real-unresolved-limitation-osc_pose-doesnt-work) ·
[Running these scripts](#running-these-scripts)

## Where the code lives

```
cosmos_policy/experiments/robot/libero/custom_robots/so101/
├── so101_robot.py                  # SO101 robosuite ManipulatorModel
├── so101_gripper.py                # SO101Gripper robosuite GripperModel
├── robot.xml, gripper.xml          # MJCF model files
├── assets/*.stl (13 meshes)        # copied from the SO-ARM100 submodule
├── test_so101_joint_control.py     # smoke test: direct joint control
├── test_so101_libero_task.py       # smoke test: wired into a LIBERO task
├── rollout_so101_video.py          # scripted-sweep sanity rollout video
├── rollout_so101_pick_place.py     # scripted IK pick-and-place rollout
└── rollout_so101_with_future_img.py  # same pick-and-place + world-model queries
```

The mesh assets in `assets/` are copies of files from the
[SO-ARM100](../SO-ARM100) submodule's `Simulation/SO101/assets/` directory (pinned at
commit `7629d2a`), adapted for use as a robosuite/MuJoCo robot model rather than the
original URDF/OnShape assembly.

`libero_utils.py`'s `get_libero_env()` gained a `robots=None` parameter (defaulting to
LIBERO's own default, `["Panda"]`) so that SO-101 can be requested explicitly:
`get_libero_env(task, model_family, robots=["SO101"])`.

## How SO-101 is modeled

* **5 DOF, not 6.** SO-101 is kinematically underactuated for full 6-DOF Cartesian pose
  control. Some end-effector orientations reachable by Panda simply aren't reachable here
  — this is inherent to the hardware, not a bug in the integration.
* **Gripper split out as its own `GripperModel`.** On the real arm, the single jaw is part
  of the same kinematic chain as the arm. For robosuite to give it a dedicated open/close
  action dimension (the way Panda's two-finger gripper works), the jaw body/joint/actuator
  was pulled out of `robot.xml` into `gripper.xml` and wrapped in `SO101Gripper`
  (`so101_gripper.py`). It has 1 DOF, one actuator, and `format_action` is a plain
  passthrough.
* **`base_xpos_offset` was re-tuned for LIBERO's floor domain.** LIBERO's floor-domain
  problems (e.g. `libero_object` tasks) place the robot base at a fixed offset rather than
  one scaled to the robot's reach. SO-101's default copy of Panda's offset put the base
  ~0.5–0.65m from the scene's objects — well outside SO-101's real ~0.3m reach, so nothing
  was ever reachable. The `"empty"` offset was re-picked by sweeping candidate offsets
  against a Jacobian IK solve for the objects in `libero_object` task 0 and keeping the
  value with the largest convergence margin on both sides. The `"bins"`/`"table"` offsets
  are untouched copies of Panda's values and have **not** been validated the same way —
  see the TODO list in the top-level README.
* **Registration mechanics.** `ROBOT_CLASS_MAPPING`/`GRIPPER_MAPPING` (robosuite's
  hand-maintained lookup dicts) needed explicit entries for `"SO101"`/`"OnTheGroundSO101"`
  and `"SO101Gripper"` — robosuite's `RobotModelMeta` auto-registers the model classes
  themselves, but not these wrapper-class lookups. `OnTheGroundSO101` is an otherwise
  identical subclass that exists only because LIBERO's floor-domain problem class rewrites
  any requested `robots=["SO101"]` to `"OnTheGroundSO101"` internally.

## A real, unresolved limitation: OSC_POSE doesn't work

LIBERO's standard eval path drives robots through robosuite's `OSC_POSE` controller, which
computes joint torques and writes them into `sim.data.ctrl` — this assumes `<motor>`-type
actuators. Panda's MJCF uses `<motor>` actuators; SO-101's MJCF uses `<position>`-type
actuators instead, to mirror the real servo hardware. A torque-scale number written into a
`<position>` actuator is read as an absolute angle target, which saturates a joint at its
limit within ~20 simulation steps and never recovers.

**Consequence: the trained Cosmos Policy checkpoint has not yet been used to drive SO-101
end-to-end via its own predicted actions.** The rollout scripts below work around this by
driving the arm through direct joint-space position control instead:

* `test_so101_joint_control.py` — confirms direct qpos-target control works at all (6
  joints: 5 arm + 1 gripper, converge within 0.05 rad of target).
* `test_so101_libero_task.py` — confirms SO-101 is correctly wired into a LIBERO scene:
  cameras render (`agentview`, `robot0_eye_in_hand`), the action space is 7D (6-DOF pose
  delta + 1 dedicated gripper dimension), the gripper actually opens/closes, and
  `env.check_success()` evaluates. Saves `libero_task_agentview.png` /
  `libero_task_wrist.png`. Does not attempt to solve the task.

  <p align="center">
    <img src="../media/images/so101-agentview.png" width="260" alt="SO-101 agentview camera render">
    &nbsp;&nbsp;
    <img src="../media/images/so101-wrist-cam.png" width="260" alt="SO-101 wrist camera render">
    <br><sub>Agentview (left) and wrist camera (right) rendered through SO-101, confirming both cameras work.</sub>
  </p>

* `rollout_so101_video.py` — a slow scripted sweep + oscillating gripper, purely to
  confirm a full episode runs and saves a side-by-side agentview+wrist video
  (`so101_rollout.mp4`). Not expected to succeed — and doesn't try to.

  <p align="center">
    <img src="../media/gifs/so101-rollout-sweep.gif" width="480" alt="SO-101 scripted sinusoidal sweep smoke test">
    <br><sub>Full-length GIF of the scripted sweep (<a href="../media/videos/so101-rollout-sweep.mp4">source video</a>).</sub>
  </p>
* `rollout_so101_pick_place.py` — solves each waypoint of a pick-and-place sequence (reach,
  descend, grasp, lift, move, lower, release, retreat) as a small damped-least-squares IK
  problem (position + "gripper points straight down" orientation constraint) against the
  real alphabet-soup/basket positions read from the sim, then drives the arm there via
  direct actuator control. Saves `so101_pick_place.mp4`. This is a scripted demonstration
  that the arm is physically capable of the motion — not the trained policy controlling
  the arm.
* `rollout_so101_with_future_img.py` — runs the same scripted pick-and-place, but
  additionally queries the trained Cosmos Policy world model
  (`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`, trained on Panda demonstrations) every 30
  captured frames for its future-frame and value predictions. The model's own *actions*
  are discarded entirely (SO-101 is still driven by the scripted IK waypoints) — only its
  world-model predictions are recorded, specifically to see what a Panda-trained world
  model predicts when shown an embodiment it has never seen. See
  [EXPERIMENTS.md](EXPERIMENTS.md#4-out-of-distribution-embodiment-generalization-so-101)
  for what this is testing. SO-101's 1-DOF gripper proprio is padded (duplicated) to match
  the 2-DOF shape the checkpoint expects — a shape-compatibility shim, not a claim that the
  padded value is meaningful.

**Closing this gap — getting a working closed-loop controller so the policy's own
predicted actions can actually drive SO-101 — is the main piece of unfinished work here.**
See the TODO list in the top-level README.

## Running these scripts

```bash
uv run --extra cu128 --group libero --python 3.10 \
    python cosmos_policy/experiments/robot/libero/custom_robots/so101/<script>.py
```

Each script is a standalone smoke test or demo, not a `python -m` CLI with flags.

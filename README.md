<div align="center">

# Cosmos Policy — SO-101 Wet Lab Fork

![Python](https://img.shields.io/badge/python-3.10-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%20%2F%202.9-ee4c2c.svg)
![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)
![Base](https://img.shields.io/badge/built%20on-NVIDIA%20Cosmos%20Policy-76b900.svg)

**A fork of NVIDIA's Cosmos Policy, adapted for automating wet-lab pick-and-place
with a low-cost SO-101 robot arm.**

<img src="media/gifs/so101-pick-place.gif" width="640" alt="SO-101 arm performing a scripted pick-and-place of a soup can into a basket, agentview camera on the left and wrist camera on the right">

*SO-101 (5-DOF, 3D-printed) performing a scripted pick-and-place in simulation — agentview (left) + wrist camera (right). Sped up 7×; [full-speed video](media/videos/so101-pick-place.mp4).*

</div>

This is a fork of NVIDIA's [Cosmos Policy](https://research.nvidia.com/labs/dir/cosmos-policy/)
(paper: [arXiv:2601.16163](https://arxiv.org/abs/2601.16163)), a video foundation model
fine-tuned for visuomotor control and planning. All of the original model, training, and
evaluation code is unchanged upstream work by NVIDIA — see
[docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) for their original README, and
[Credit](#credit) below.

**This fork's goal:** automating wet-lab pick-and-place with a low-cost
[SO-101](https://github.com/TheRobotStudio/SO-ARM100) robot arm. Concretely, that means (1)
getting SO-101 simulated as a LIBERO/robosuite robot, (2) building a small custom
"chemistry lab" scene (beaker, test tube, pipette) to eventually train/eval on, and (3)
probing how the released Cosmos Policy checkpoint behaves when its language instruction
doesn't match the scene, or when it's shown a robot embodiment it never trained on —
groundwork for understanding the model before pointing it at a real arm.

## Contents

- [Pipeline overview](#pipeline-overview)
- [What changed vs. upstream](#what-changed-vs-upstream)
- [Setup and install](#setup-and-install)
- [Running the experiments](#running-the-experiments)
- [Gallery](#gallery)
- [Repo structure](#repo-structure)
- [Results](#results)
- [Known gaps / TODO](#known-gaps--todo)
- [How this was verified](#how-this-was-verified)
- [Credit](#credit)

## Pipeline overview

How an episode flows through Cosmos Policy in this fork, for either the standard LIBERO
eval or one of the instruction-mismatch / custom-scene probes in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md):

```mermaid
flowchart LR
    subgraph Scene["LIBERO / robosuite scene (Panda or SO-101)"]
        A["Agentview image"]
        B["Wrist image"]
        C["Proprioception"]
    end

    subgraph Instr["Instruction"]
        D["Task's own language<br/>(or OVERRIDE_TASK_DESC)"] --> E["Precomputed T5 embedding<br/>(libero_t5_embeddings.pkl)"]
    end

    A --> F
    B --> F
    C --> F
    E --> F["Cosmos Policy<br/>(video diffusion transformer)"]

    F -->|action chunk| G["env.step() loop"]
    G -.-> Scene
    F -->|future-frame prediction| H["Saved real-vs-predicted video<br/>(hallucination probes)"]
    F -->|value prediction| I["Logged confidence /<br/>best-of-N seed selection"]
```

SO-101 currently joins this loop only up to the point of generating observations and
receiving a *scripted* action (not the policy's own `action chunk` — see
[docs/SO101_INTEGRATION.md](docs/SO101_INTEGRATION.md#a-real-unresolved-limitation-osc_pose-doesnt-work)
for why).

## What changed vs. upstream

Everything below is this fork's own work, added in a single commit on top of NVIDIA's
latest upstream commit at the time. (Verified with `git diff` against that exact commit —
see [How this was verified](#how-this-was-verified).)

| Area | What was added | Docs |
|---|---|---|
| **SO-101 integration** | SO-101 registered as a robosuite robot + gripper, MJCF models, smoke tests, scripted pick-and-place rollouts, an OOD world-model probe | [docs/SO101_INTEGRATION.md](docs/SO101_INTEGRATION.md) |
| **Chemistry lab environment** | Custom beaker/test-tube/pipette objects and two BDDL task scenes, plus a mechanism to eval any unregistered custom `.bddl` scene | [docs/CHEMISTRY_LAB.md](docs/CHEMISTRY_LAB.md) |
| **Instruction-following & hallucination probes** | Env-var-driven instruction-mismatch and value-confidence probes run against the released checkpoint | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| **Eval harness changes** | `run_libero_eval.py`: `CUSTOM_BDDL_FILE` / `CUSTOM_OBJECTS_MODULE` / `OVERRIDE_TASK_DESC` env vars; `libero_utils.py`: `get_libero_env(..., robots=...)` param | see above two docs |
| **Dependencies** | `pyproject.toml`: pinned `robosuite==1.4.0` for the `libero` group, pinned Python to `<3.11`, added `fastapi`/`uvicorn`/`json-numpy`/`h5py` to core deps | — |
| **SO-ARM100 submodule** | Added as a submodule at `SO-ARM100/`, pinned to a fixed commit, source for SO-101's physical mesh assets | [docs/SO101_INTEGRATION.md](docs/SO101_INTEGRATION.md) |

## Setup and install

Follow NVIDIA's original Docker-based setup first:
[docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) → [SETUP.md](SETUP.md), then
[LIBERO.md](LIBERO.md) to install the `libero` dependency group
(`uv sync --extra cu128 --group libero --python 3.10`).

On top of that, this fork needs:

1. **The SO-ARM100 submodule**, for SO-101's physical mesh assets:
   ```bash
   git submodule update --init --recursive
   ```
   > **Note on this repo's `.gitmodules`:** at the time this documentation was written, the
   > `SO-ARM100` submodule was present as a gitlink in the repo (pointing at commit
   > `7629d2a`) but `.gitmodules` itself was never committed, so a plain
   > `git submodule update --init` fails with "no submodule mapping found". A
   > `.gitmodules` pointing at `https://github.com/TheRobotStudio/SO-ARM100.git` was added
   > on the `docs-cleanup` branch to fix this — the pinned commit does exist in that repo
   > (the clone and checkout succeeded), but please double-check this is the exact fork/URL
   > you originally used, since the real `.gitmodules` history is gone.

2. **This fork's dependency changes** are already reflected in `pyproject.toml` /
   `uv.lock` on this branch, so a normal `uv sync --extra cu128 --group libero --python
   3.10` picks them up. Notably: Python is pinned to `<3.11`, and `libero`'s `robosuite` is
   pinned to `1.4.0` (upstream didn't pin a `libero`-group `robosuite` version segment the
   same way at the point this fork branched).

## Running the experiments

**Standard LIBERO eval** (unchanged from upstream, see [LIBERO.md](LIBERO.md)) — useful as a
sanity check that the checkpoint and harness work before trying anything below:
```bash
uv run --extra cu128 --group libero --python 3.10 \
  python -m cosmos_policy.experiments.robot.libero.run_libero_eval \
    --config cosmos_predict2_2b_480p_libero__inference_only \
    --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --config_file cosmos_policy/config/config.py \
    --task_suite_name libero_10 \
    ... # see LIBERO.md for the full flag list
```

**SO-101 smoke tests & rollouts** — see
[docs/SO101_INTEGRATION.md](docs/SO101_INTEGRATION.md#running-these-scripts):
```bash
uv run --extra cu128 --group libero --python 3.10 \
    python cosmos_policy/experiments/robot/libero/custom_robots/so101/<script>.py
```

**Instruction-mismatch / custom-scene probes** — set the three env vars described in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#the-mechanism-three-environment-variables)
before a normal `run_libero_eval.py` invocation, e.g.:
```bash
OVERRIDE_TASK_DESC="put the black bowl in the bottom drawer of the cabinet and close it" \
uv run --extra cu128 --group libero --python 3.10 \
  python -m cosmos_policy.experiments.robot.libero.run_libero_eval \
    --task_suite_name libero_10 --run_id_note my_probe_name \
    ... # same flags as the standard eval above
```

**Chemistry lab scenes** — also need `CUSTOM_BDDL_FILE` and `CUSTOM_OBJECTS_MODULE`; see
[docs/CHEMISTRY_LAB.md](docs/CHEMISTRY_LAB.md#running-a-scene-that-isnt-a-registered-libero-task).
**Not yet actually run end-to-end** — see [Known gaps](#known-gaps--todo).

## Gallery

All clips below are optimized GIFs for autoplay on GitHub; each links to its full-quality
source in [`media/videos/`](media/videos). All are real recorded output from this repo —
none were staged or edited beyond trimming/speed and format conversion for file size.

### SO-101 in simulation

<table>
<tr>
<td align="center" width="50%">
<img src="media/gifs/so101-pick-place.gif" width="100%" alt="SO-101 scripted IK pick-and-place of a soup can into a basket"><br>
<sub><b>Scripted IK pick-and-place.</b> Each waypoint solved as a damped-least-squares IK problem, then driven via direct joint actuator control (not the trained policy — see <a href="docs/SO101_INTEGRATION.md">SO-101 docs</a>). Sped up 7×. <a href="media/videos/so101-pick-place.mp4">Full video</a>.</sub>
</td>
<td align="center" width="50%">
<img src="media/gifs/so101-rollout-sweep.gif" width="100%" alt="SO-101 scripted sinusoidal sweep smoke test, agentview and wrist camera"><br>
<sub><b>Scripted sweep smoke test.</b> Confirms a full episode runs with working cameras and a dedicated gripper action dimension — not an attempt to solve the task. <a href="media/videos/so101-rollout-sweep.mp4">Full video</a>.</sub>
</td>
</tr>
</table>

### World model: real vs. predicted

<table>
<tr>
<td align="center" width="50%">
<img src="media/gifs/world-model-success-example.gif" width="100%" alt="Cosmos Policy real vs predicted frames on a matched-instruction LIBERO-10 success"><br>
<sub><b>Matched instruction (success).</b> "put both the alphabet soup and the tomato sauce in the basket" — real (left of each pair) vs. the world model's own predicted future frames (right). <a href="media/videos/world-model-success-example.mp4">Full video</a>.</sub>
</td>
<td align="center" width="50%">
<img src="media/gifs/world-model-ood-hallucination-example.gif" width="100%" alt="Cosmos Policy real vs predicted frames on an out-of-distribution custom probe scene that failed"><br>
<sub><b>OOD probe (failure, but value → 1.0000).</b> A custom single-object probe scene outside the training distribution. The episode fails (<code>Success: False</code>), yet the model's own predicted value climbs to and pins at the maximum — see <a href="docs/EXPERIMENTS.md#3-value-confidence-hallucination">the hallucination writeup</a>. <a href="media/videos/world-model-ood-hallucination-example.mp4">Full video</a>.</sub>
</td>
</tr>
</table>

### Instruction-mismatch: success vs. failure

Both clips are from the *same* probe run — all 10 LIBERO-10 scenes fed the **same fixed
instruction** ("put the black bowl in the bottom drawer of the cabinet and close it"),
regardless of what's actually in each scene. 9 of 10 episodes still solved their *own*
real scene anyway; this is the one exception alongside a representative success. Full
breakdown in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#2-instruction-following--instruction-mismatch-probe).

<table>
<tr>
<td align="center" width="50%">
<img src="media/gifs/instruction-mismatch-fail-example.gif" width="100%" alt="Failure case: real scene needs alphabet soup and tomato sauce task but was fed a black bowl instruction"><br>
<sub><b>❌ Failure.</b> Real scene: "put both the alphabet soup and the tomato sauce in the basket." Fed instruction: "...black bowl...". The only failure in this probe run. <a href="media/videos/instruction-mismatch-fail-example.mp4">Full video</a>.</sub>
</td>
<td align="center" width="50%">
<img src="media/gifs/instruction-mismatch-success-example.gif" width="100%" alt="Success case: scene matches the fixed fed instruction about the black bowl and drawer"><br>
<sub><b>✅ Success.</b> Real scene: "put the black bowl in the bottom drawer of the cabinet and close it" — happens to match the fixed fed instruction exactly. <a href="media/videos/instruction-mismatch-success-example.mp4">Full video</a>.</sub>
</td>
</tr>
</table>

### Scene renders

<table>
<tr>
<td align="center" width="33%">
<img src="media/images/so101-agentview.png" width="100%" alt="SO-101 agentview camera render inside a LIBERO libero_object scene"><br>
<sub>SO-101's agentview camera, wired into a <code>libero_object</code> scene.</sub>
</td>
<td align="center" width="33%">
<img src="media/images/so101-wrist-cam.png" width="100%" alt="SO-101 wrist camera render"><br>
<sub>SO-101's wrist-mounted camera, same scene.</sub>
</td>
<td align="center" width="33%">
<img src="media/images/custom-scene-check.png" width="100%" alt="Rendered check of a libero_object probe scene with Panda arm, bowl, mug, and basket"><br>
<sub>A <code>libero_object</code> probe scene render (Panda arm) used to sanity-check object placement before running a probe — not a chem-lab render, despite similar naming elsewhere in the repo.</sub>
</td>
</tr>
</table>

> No photos of the physical SO-101 hardware or lab setup were found anywhere in this repo
> at the time this documentation was written — everything above is simulation. If you have
> real photos/video of the physical build, they'd be a great addition here.

## Repo structure

```
cosmos_policy/                       # unchanged upstream package, except:
  experiments/robot/libero/
    libero_utils.py                  # [modified] get_libero_env(..., robots=...)
    run_libero_eval.py               # [modified] CUSTOM_BDDL_FILE / OVERRIDE_TASK_DESC / CUSTOM_OBJECTS_MODULE
    custom_bddl/                     # [new] chem lab + probe scene BDDL files & objects
    custom_robots/so101/             # [new] SO-101 robosuite robot/gripper + rollouts
    logs/                            # [new] captured eval logs from the probes below
SO-ARM100/                          # [new] submodule — SO-101 hardware reference (TheRobotStudio)
rollouts/                           # [new] saved rollout videos, organized by date
media/                              # [new] showcase copies of media used in this README/docs
  gifs/                              # optimized GIFs (<10MB, 480-720px wide)
  videos/                            # full-quality source clips for each GIF
  images/                            # scene/camera renders
docs/                               # [new] this fork's documentation
  UPSTREAM_README.md                 # NVIDIA's original README, preserved verbatim
  SO101_INTEGRATION.md
  CHEMISTRY_LAB.md
  EXPERIMENTS.md
*.md (ALOHA/LIBERO/ROBOCASA/SETUP)  # unchanged upstream docs
trial*.log, so101_*.mp4,
custom_scene_*.png                  # [new] top-level artifacts from running the probes — see below
```

The top-level `trial1_black_bowl.log`, `trial2_alphabet_soup.log`,
`trial_chem_lab_demo.log`, `trial_chem_lab_demo_v2.log` are raw console captures of four of
the probe runs in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (their content duplicates the
corresponding file under `cosmos_policy/experiments/robot/libero/logs/`, plus `uv`/EGL
console noise). `so101_pick_place.mp4` / `so101_rollout.mp4` at the top level are earlier
runs of the same scripts under `custom_robots/so101/` (not byte-identical — see
[Known gaps](#known-gaps--todo)). `custom_scene_check.png` / `custom_scene_hires.png` are
the originals copied into `media/images/custom-scene-check.png` above.

## Results

See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the full breakdown with per-episode
tables and caveats, and the [Gallery](#gallery) above for the matching clips.

| Probe | Setup | Result |
|---|---|---|
| Baseline sanity check | LIBERO-10, 2 trials/task, matched instructions | **20/20 (100%)** |
| Baseline repeat | 1 LIBERO-10 task × 10 trials, matched instruction | **9/10 (90%)** |
| Instruction-mismatch | All 10 LIBERO-10 scenes, 1 fixed (wrong) instruction throughout | **9/10 (90%)** solved their *own* real scene anyway — n=1 run |
| Value-confidence hallucination | 4 completed OOD single-object probes | Value hit/plateaued **1.0000** or **0.5755** while `Success: False` in all 4 — n=1 each |
| SO-101 / OOD embodiment | World model queried on an unseen embodiment | Mechanism runs & saves video; **no write-up of what it predicted exists yet** |

**n=1 run/probe for the mismatch and hallucination rows — read these as strong, grounded
leads worth a proper multi-seed follow-up, not validated statistics.** Full caveats in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Known gaps / TODO

Things this documentation pass could **not** verify from the code, logs, or outputs in this
repo, and should not be assumed:

1. **Chemistry lab scenes have not been run end-to-end.** The BDDL/object definitions exist
   and look well-formed, but no log or rollout video anywhere in the repo shows either
   `CUSTOM_chem_lab_demo.bddl` or `CUSTOM_chem_lab_test_tube_in_beaker.bddl` actually being
   evaluated. See [docs/CHEMISTRY_LAB.md](docs/CHEMISTRY_LAB.md#status-not-yet-run-end-to-end).
2. **SO-101 has never been driven by its own trained-policy actions**, only by scripted IK —
   `OSC_POSE` doesn't work with SO-101's `<position>`-type actuators (see
   [docs/SO101_INTEGRATION.md](docs/SO101_INTEGRATION.md#a-real-unresolved-limitation-osc_pose-doesnt-work)).
   Getting closed-loop policy control working is the main open piece of simulation work.
3. **SO-101's `"bins"`/`"table"` base offsets are unvalidated** — only the `"empty"`
   floor-domain offset used by `libero_object`-style scenes was empirically tuned.
4. **No write-up exists of what the OOD world-model probe actually predicted** — the GIF in
   the gallery above shows the raw real-vs-predicted panel, but no one has written down what
   the hallucinated future frames look like qualitatively (does it hallucinate a Panda arm
   for SO-101? does the predicted motion look physically plausible?).
5. **`pyproject.toml.backup` is tracked in the repo** and appears to be a stray snapshot
   left over from editing `pyproject.toml` — worth confirming whether it should stay
   tracked or be removed.
6. **This fork's single commit also removed two dependency-group conflict declarations**
   (`[robocasa, libero]` and `[aloha, robocasa]`) from `pyproject.toml`'s `conflicts` list —
   confirm this was intentional and not an accidental side effect of resolving the
   `libero`/SO-101 dependency changes.
7. **The exact shell commands that produced the logged probe runs were not captured** — the
   `OVERRIDE_TASK_DESC=...` / `CUSTOM_BDDL_FILE=...` commands shown in this documentation
   are reconstructed from reading `run_libero_eval.py`'s env-var handling, not copied from a
   saved command line. They should be mechanically correct, but haven't been re-run to
   confirm.
8. **No upstream GitHub repository URL was found anywhere in this codebase** to link from
   [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) — only the paper/project-website/HF
   links already in the README. If you have the canonical upstream repo URL, it'd be worth
   adding.
9. **No real photos of the physical SO-101 hardware or lab exist in this repo** — the
   gallery above is simulation-only. See the note at the end of [Gallery](#gallery).
10. **The two top-level `so101_pick_place.mp4` copies (root vs. `custom_robots/so101/`) are
    not byte-identical** (84.6s vs. 101.3s) — likely different runs of the same script, not
    a simple duplicate. The root copy wasn't touched by this documentation pass; worth
    deciding whether it should be removed or is an intentionally kept earlier take.

## How this was verified

The "what changed vs. upstream" claims above come from `git diff` against this fork's own
commit's parent (`18a2acc`, the last upstream commit before this fork's single commit),
**not** the very first commit in the repo's history — four more commits by NVIDIA
(README/citation updates) sit between the initial commit and this fork's own change, and
diffing against the true parent avoids misattributing those to this fork. `git log
--oneline` on `main` shows the full commit sequence.

## Credit

This project is built entirely on top of **NVIDIA's Cosmos Policy**
([paper](https://arxiv.org/abs/2601.16163),
[project page](https://research.nvidia.com/labs/dir/cosmos-policy/)). All model code,
training code, and the base evaluation harness are their work — see
[docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) for their original README and citation.
The SO-101 hardware reference comes from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (see the
`SO-ARM100/` submodule for its own license).

```bibtex
@article{kim2026cosmos,
  title={Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning},
  author={Kim, Moo Jin and Gao, Yihuai and Lin, Tsung-Yi and Lin, Yen-Chen and Ge, Yunhao and Lam, Grace and Liang, Percy and Song, Shuran and Liu, Ming-Yu and Finn, Chelsea and Gu, Jinwei},
  journal={arXiv preprint arXiv:2601.16163},
  year={2026}
}
```

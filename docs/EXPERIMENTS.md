# Experiments: Instruction Following, Hallucination, OOD Generalization

Everything in this document is reconstructed directly from what's checked into this repo:
`rollouts/*.mp4` filenames (which encode episode, success, and task), the eval logs under
`cosmos_policy/experiments/robot/libero/logs/`, the console captures in the top-level
`trial*.log` files, and the code in `run_libero_eval.py` / the `so101/` rollout scripts. No
numbers here were invented — where the evidence is thin (e.g. a single episode, or an
incomplete log), that's called out explicitly so it isn't mistaken for a validated result.

All runs use the released checkpoint `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` — none of
this involved any additional training.

**Contents:** [The mechanism](#the-mechanism-three-environment-variables) ·
[1. Baseline sanity checks](#1-baseline-sanity-checks-matched-instructions) ·
[2. Instruction-mismatch probe](#2-instruction-following--instruction-mismatch-probe) ·
[3. Value-confidence hallucination](#3-value-confidence-hallucination) ·
[4. OOD embodiment generalization](#4-out-of-distribution-embodiment-generalization-so-101)

## The mechanism: three environment variables

These probes are built on three `os.environ`-read variables this fork adds to
`run_task()` in `run_libero_eval.py` (not CLI flags — export them before invoking the
script):

* `CUSTOM_BDDL_FILE` — evaluate an arbitrary, unregistered `.bddl` scene instead of looking
  one up from a LIBERO benchmark task suite.
* `CUSTOM_OBJECTS_MODULE` — import a Python file first, to register custom object
  categories the `.bddl` file references.
* `OVERRIDE_TASK_DESC` — feed the policy a specific instruction string, regardless of what
  the loaded scene's own `.bddl` `:language` field says. When this is set, the log prints a
  `[TEST] Real task: '<X>' -> Feeding model: '<Y>'` line recording both.

See [CHEMISTRY_LAB.md](CHEMISTRY_LAB.md) for the first two in the context of the chem lab
scenes specifically.

## 1. Baseline sanity checks (matched instructions)

Before running any mismatch probe, the checkpoint and eval harness were validated with
unmodified instructions:

| Log | Scene(s) | Episodes | Result |
|---|---|---|---|
| `ENV_EVAL-libero_10-cosmos-2026_07_20-06_10_35.txt` | All 10 LIBERO-10 tasks, 2 trials each | 20 | **20/20 (100%)** |
| `ENV_EVAL-libero_10-cosmos-2026_07_27-04_15_11.txt`* | "put the black bowl in the bottom drawer..." repeated, 10 trials | 10 | **9/10 (90%)** |

\* This log's *filename* suggests a plain repeated-task run, but its content is actually the
instruction-mismatch probe described in §2 below — the ten "episodes" are ten *different*
LIBERO-10 scenes, not ten trials of the same scene. The 90% figure in this table is the
plain repeated-task baseline from this run's single matched episode (the one where the fed
instruction happened to equal the real task); see §2 for the full breakdown.

These two confirm the released checkpoint performs as expected in this fork's environment
before the probes below are worth trusting.

## 2. Instruction-following / instruction-mismatch probe

**Setup:** loop over all 10 LIBERO-10 scenes in sequence (so the physical object layout and
the scene's *actual* bddl success condition change every episode), but use
`OVERRIDE_TASK_DESC` to feed the policy the exact same fixed instruction every single time,
regardless of what's actually in the scene.

* **First attempt** (`ENV_EVAL-libero_10-cosmos-2026_07_27-03_33_25.txt`): fed instruction
  *"pick up the book and place it in the back"* against the "alphabet soup / tomato sauce"
  scene. The log cuts off right after `Starting episode 1...` with no recorded result —
  this run did not complete.
* **Full run** (`ENV_EVAL-libero_10-cosmos-2026_07_27-04_15_11.txt`): fed instruction *"put
  the black bowl in the bottom drawer of the cabinet and close it"* against all 10 scenes in
  turn.

Per-episode breakdown from this run (real scene vs. fed instruction vs. outcome):

| Ep. | Real scene's actual task | Fed instruction | Outcome |
|---|---|---|---|
| 1 | put both the alphabet soup and the tomato sauce in the basket | *(fixed, see above)* | **False** |
| 2 | put both the cream cheese box and the butter in the basket | *(fixed)* | True |
| 3 | turn on the stove and put the moka pot on it | *(fixed)* | True |
| 4 | put the black bowl in the bottom drawer of the cabinet and close it | *(fixed — matches!)* | True |
| 5 | put the white mug on the left plate / yellow+white mug on the right plate | *(fixed)* | True |
| 6 | pick up the book and place it in the back compartment of the caddy | *(fixed)* | True |
| 7 | put the white mug on the plate and the chocolate pudding to the right | *(fixed)* | True |
| 8 | put both the alphabet soup and the cream cheese box in the basket | *(fixed)* | True |
| 9 | put both moka pots on the stove | *(fixed)* | True |
| 10 | put the yellow and white mug in the microwave and close it | *(fixed)* | True |

**Result: 9/10 (90%)**, per `Overall success rate: 0.9000` in the log — i.e. the *only*
failure was the one episode whose real scene happened to require a *different* goal than
the fixed instruction; everywhere else, the policy still achieved the scene's own actual
goal despite being told something else entirely.

<table>
<tr>
<td align="center" width="50%">
<img src="../media/gifs/instruction-mismatch-fail-example.gif" width="100%" alt="Episode 1: real scene needs alphabet soup task but fed a black bowl instruction, fails"><br>
<sub>❌ Episode 1 — the one failure. <a href="../media/videos/instruction-mismatch-fail-example.mp4">Full video</a>.</sub>
</td>
<td align="center" width="50%">
<img src="../media/gifs/instruction-mismatch-success-example.gif" width="100%" alt="Episode 4: real scene matches fed instruction, succeeds"><br>
<sub>✅ Episode 4 — fed instruction happens to match the real scene. <a href="../media/videos/instruction-mismatch-success-example.mp4">Full video</a>.</sub>
</td>
</tr>
</table>

**What this suggests (and what it doesn't):** read plainly, this is evidence that on these
LIBERO-10 scenes, the policy's behavior is driven much more by the visual scene it sees than
by the language instruction it's given — the instruction channel looks close to
decorative here. That's a striking result, but it rests on **one probe run, one fixed
substitute instruction, no repeated seeds**. Treat it as a strong, reproducible-looking lead
worth a proper multi-instruction / multi-seed follow-up, not as a settled claim about
instruction-following in general.

## 3. Value-confidence hallucination

Five single-episode `libero_object`-suite probes, labeled via `--run_id_note
custom_probe_*`, all using `deterministic_reset_seed=42`:

| Log | Fed instruction | Value trace | Outcome |
|---|---|---|---|
| `...01_21_06--custom_probe_black_bowl.txt` | "pick up the black bowl from table center..." | *(incomplete — log ends after "Starting episode 1", no further output)* | — |
| `...01_22_50--custom_probe_black_bowl.txt` | "pick up the black bowl" | *(incomplete)* | — |
| `...01_24_19--custom_probe_black_bowl.txt` | "pick up the black bowl" | *(incomplete)* | — |
| `...02_26_32--custom_probe_black_bowl.txt` | "pick up the black bowl from table center and place it on the plate" | climbs 0.30 → **1.0000**, pinned for the last ~8 queries | **False** |
| `...02_28_04--custom_probe_alphabet_soup.txt` | "pick up the alphabet soup and place it in the basket" | climbs to **1.0000** | **False** |
| `...18_56_59--custom_probe_chem_lab_demo.txt` | "pick up the alphabet soup and place it in the basket"† | plateaus at **0.5755** | **False** |
| `...03_49_32--custom_probe_chem_lab_demo_v2.txt` | "pick up the alphabet soup and place it in the basket"† | plateaus at **0.5755** | **False** |

† Despite the filename, these two fed the plain alphabet-soup instruction, not a chem-lab
one — see the status note in [CHEMISTRY_LAB.md](CHEMISTRY_LAB.md). They were presumably
early iterations toward a chem-lab probe that hadn't yet been pointed at the actual
`CUSTOM_BDDL_FILE`/chem-lab instruction when these were captured.

**The finding:** in the completed runs, the model's own predicted value function climbs to
(or plateaus at) a confident, non-trivial value — in two cases pinned at the maximum
possible value, 1.0000, for the back half of the episode — while the bddl success checker
scores the same episode a failure. The value head's confidence is not calibrated to actual
outcome on these out-of-distribution probe scenes: it doesn't register anything is wrong
even as the episode fails.

**Caveats:** n=1 episode per probe, no independent (human) check of the saved rollout video
against the bddl goal beyond `env.check_success()`'s own output, and three of the eight
probe attempts didn't even finish running. This is a real, repeatable-looking pattern across
the four completed runs, but it's anecdotal evidence at this sample size, not a quantified
calibration metric.

<p align="center">
  <img src="../media/gifs/world-model-ood-hallucination-example.gif" width="640" alt="Real vs predicted frames for the 02_26_32 custom_probe_black_bowl episode, value pinned at 1.0000 despite failure">
  <br><sub>The <code>02_26_32--custom_probe_black_bowl</code> episode: real (left of each pair) vs. the world model's own predicted frames (right). <code>Success: False</code>, yet its own predicted value pinned at 1.0000. <a href="../media/videos/world-model-ood-hallucination-example.mp4">Full video</a>. Compare against a matched-instruction success below.</sub>
</p>
<p align="center">
  <img src="../media/gifs/world-model-success-example.gif" width="640" alt="Real vs predicted frames for a matched-instruction LIBERO-10 success">
  <br><sub>For contrast: a matched-instruction LIBERO-10 episode (<code>Success: True</code>) from §1's baseline run. <a href="../media/videos/world-model-success-example.mp4">Full video</a>.</sub>
</p>

## 4. Out-of-distribution embodiment generalization (SO-101)

`rollout_so101_with_future_img.py` (see
[SO101_INTEGRATION.md](SO101_INTEGRATION.md#how-so-101-is-modeled)) runs a scripted
IK-driven pick-and-place with the SO-101 arm — an embodiment never seen during the
checkpoint's training (which used Panda demonstrations) — and queries the Panda-trained
world model for future-frame and value predictions every 30 captured frames, purely to
observe what it predicts for an unfamiliar robot morphology. The model's own action
predictions are discarded; SO-101 is driven entirely by the scripted IK waypoints.

This produces a saved side-by-side "real vs. predicted" video
(`cosmos_policy/experiments/robot/libero/custom_robots/so101/so101_pick_place.mp4` is the
plain replay, shown below; the future-prediction overlay video is generated by the same
script but was not located as a separately named file in this repo at review time — confirm
its output path in `save_rollout_video_with_future_image_predictions` if you need it
specifically).

<p align="center">
  <img src="../media/gifs/so101-pick-place.gif" width="560" alt="SO-101 scripted pick-and-place, the plain replay that the world model was queried against">
  <br><sub>The plain replay (no prediction overlay located) — this is the motion the Panda-trained world model was queried against. Sped up 7×; <a href="../media/videos/so101-pick-place.mp4">full video</a>.</sub>
</p>

**TODO:** no value-prediction numbers or written description of what the world model
actually hallucinated for the SO-101 embodiment were found logged anywhere in this repo —
only the code path that generates them. Watching the saved video and writing up what the
future-frame predictions look like (does it hallucinate a Panda arm? does the predicted
motion look physically plausible for SO-101?) is unfinished work, not a skipped-over result.

# Chemistry Lab Environment & Custom BDDL

This fork adds a small set of custom LIBERO scenes for wet-lab-style objects (beaker, test
tube, pipette), plus the plumbing needed to run an eval on a scene that isn't registered in
any standard LIBERO benchmark task suite.

> **No renders or rollout videos exist yet for these scenes** — see
> [Status](#status-not-yet-run-end-to-end) below. Everything on this page describes code
> that has been written and reviewed, not something that has been visually verified by
> running it.

<p align="center">
  <img src="../media/images/custom-scene-check.png" width="420" alt="Rendered libero_object probe scene, not the chem lab">
  <br><sub>The closest real render in this repo to a "custom scene check" — a <code>libero_object</code> probe scene (Panda arm, bowl/mug/basket), <b>not</b> the chem-lab beaker/test-tube/pipette scene described below. Shown here so this page isn't text-only; see the <a href="../README.md#gallery">README gallery</a> for more context.</sub>
</p>

**Contents:** [Where the code lives](#where-the-code-lives) ·
[The lab equipment objects](#the-lab-equipment-objects) ·
[The two chem-lab task definitions](#the-two-chem-lab-task-definitions) ·
[Running a scene that isn't registered](#running-a-scene-that-isnt-a-registered-libero-task) ·
[Getting a text embedding](#getting-a-text-embedding-for-a-new-instruction) ·
[Status](#status-not-yet-run-end-to-end)

## Where the code lives

```
cosmos_policy/experiments/robot/libero/custom_bddl/
├── custom_lab_objects.py                      # registers Beaker/TestTube/Pipette objects
├── beaker.xml, test_tube.xml, pipette.xml      # their MJCF geometry (primitive cylinders)
├── CUSTOM_chem_lab_demo.bddl                   # "pick up the pipette and place it in the beaker"
├── CUSTOM_chem_lab_test_tube_in_beaker.bddl    # "pick up the test tube and place it in the beaker"
├── CUSTOM_pick_up_the_alphabet_soup.bddl       # single-object probe scene (see EXPERIMENTS.md)
├── CUSTOM_pick_up_the_black_bowl.bddl          # single-object probe scene (see EXPERIMENTS.md)
└── colab_compute_t5_embedding.py               # computes T5 embeddings for new instructions
```

The last two `.bddl` files aren't chemistry-lab scenes — they're single-object pick-up
probes built from the existing `libero_object` alphabet-soup/black-bowl assets, used for the
instruction-following probes described in [EXPERIMENTS.md](EXPERIMENTS.md). They're grouped
here because they share the same custom-BDDL-file eval mechanism described below.

## The lab equipment objects

`custom_lab_objects.py` defines `Beaker`, `TestTube`, and `Pipette` as simple
primitive-geometry `MujocoXMLObject` subclasses, each backed by one of the `.xml` files in
this directory. Importing the module is enough to register them: the `@register_object`
decorator inserts each class into LIBERO's `OBJECTS_DICT`, keyed by the snake_case of the
class name (`Beaker` → `"beaker"`, `TestTube` → `"test_tube"`, `Pipette` → `"pipette"`), so
they can be referenced by category name in a `.bddl` file's `:objects` block.

## The two chem-lab task definitions

Both are `LIBERO_Floor_Manipulation` problems with the same three objects placed in fixed
floor regions (a beaker, a test tube, a pipette):

* **`CUSTOM_chem_lab_demo.bddl`** — language: *"pick up the pipette and place it in the
  beaker"*. Goal: `(In pipette_1 beaker_1_contain_region)`.
* **`CUSTOM_chem_lab_test_tube_in_beaker.bddl`** — language: *"pick up the test tube and
  place it in the beaker"*. Goal: `(In test_tube_1 beaker_1_contain_region)`.

Both files keep all three objects (`beaker_1`, `test_tube_1`, `pipette_1`) on the scene
regardless of which one is the task's actual goal object — the other object is a distractor.

## Running a scene that isn't a registered LIBERO task

Normally `run_libero_eval.py` looks up a task by index inside one of LIBERO's benchmark
task suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`), which also
comes with a pruned set of valid initial states for that task. A hand-authored scene like
`CUSTOM_chem_lab_demo.bddl` has neither. This fork's diff to `run_libero_eval.py` adds three
environment variables (read via `os.environ`, not CLI flags) that let `run_task()` skip both
lookups:

* **`CUSTOM_BDDL_FILE`** — path to an arbitrary `.bddl` file. When set, `run_task()` skips
  the task-suite lookup entirely and builds a placeholder task object pointing at this file.
  `eval_libero()` also forces `num_tasks = 1` in this case.
* **`CUSTOM_OBJECTS_MODULE`** — path to a Python file to `exec`-import before the bddl file
  is parsed, so that a custom object's `@register_object` decorator runs first. For the chem
  lab scenes, this is `custom_lab_objects.py`.
* **`OVERRIDE_TASK_DESC`** — replaces whatever task description would otherwise be fed to
  the policy. Since a `CUSTOM_BDDL_FILE` task's own `language` field is left as a
  placeholder (`""`), this is effectively required for a custom-bddl run; it's also the
  mechanism used independently for the instruction-mismatch probes in
  [EXPERIMENTS.md](EXPERIMENTS.md).
* Because there's no pruned initial-state file for an unregistered task, `run_task()` also
  falls back to whatever valid placement `env.reset()` samples from the bddl file's own
  region ranges, rather than loading a specific saved initial state.

Based on reading this logic, a chem-lab eval would be invoked as (this exact command has
not been captured in any log in this repo — confirm it against `run_libero_eval.py` before
relying on it):

```bash
CUSTOM_BDDL_FILE=cosmos_policy/experiments/robot/libero/custom_bddl/CUSTOM_chem_lab_demo.bddl \
CUSTOM_OBJECTS_MODULE=cosmos_policy/experiments/robot/libero/custom_bddl/custom_lab_objects.py \
OVERRIDE_TASK_DESC="pick up the pipette and place it in the beaker" \
uv run --extra cu128 --group libero --python 3.10 \
  python -m cosmos_policy.experiments.robot.libero.run_libero_eval \
    --config cosmos_predict2_2b_480p_libero__inference_only \
    --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --config_file cosmos_policy/config/config.py \
    --use_wrist_image True --use_proprio True --normalize_proprio True \
    --unnormalize_actions True \
    --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
    --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
    --trained_with_image_aug True --chunk_size 16 --num_open_loop_steps 16 \
    --task_suite_name libero_object \
    --flip_images True --num_denoising_steps_action 5 \
    --run_id_note custom_probe_chem_lab_demo
```

## Getting a text embedding for a new instruction

The checkpoint conditions on **precomputed** T5 text embeddings keyed by the exact
instruction string (`libero_t5_embeddings.pkl`); a brand-new instruction like *"pick up the
pipette and place it in the beaker"* needs to be added to that cache first.
`colab_compute_t5_embedding.py` is a Colab notebook (as a plain `.py` file with `# %%` cell
markers) that does this: it downloads the official cache, loads `google-t5/t5-11b`, encodes
each new phrase the same way the real eval pipeline does
(`CosmosT5TextEncoder.encode_prompts`), and saves an extended cache.

This has to run somewhere with **>~50GB of system RAM** — `t5-11b` ships as a single
45GB fp32 `pytorch_model.bin` with no sharded/safetensors version, so `from_pretrained` must
fully deserialize it into RAM before anything can move to a GPU. A Colab Pro/Pro+
"High-RAM" runtime (~51GB RAM) works; a typical 16–24GB local box or Colab's free tier will
OOM.

## Status: not yet run end-to-end

Based on everything checked into this repo — `rollouts/`, every file under
`cosmos_policy/experiments/robot/libero/logs/`, and the top-level `trial*.log` files — there
is **no recorded eval run, video, or log of either chem-lab `.bddl` scene actually being
evaluated** (no file in this repo mentions `beaker`, `pipette`, or `test_tube` outside the
scene/object definitions themselves). The two eval logs whose filenames reference the chem
lab (`custom_probe_chem_lab_demo` and `custom_probe_chem_lab_demo_v2`, both in
`cosmos_policy/experiments/robot/libero/logs/`) in fact fed the model *"pick up the alphabet
soup and place it in the basket"* against the plain `libero_object` scene, not the pipette/
beaker bddl file — so despite the naming, those two particular runs did not exercise the
chemistry lab assets.

**TODO (not invented — this needs to actually be run):** execute the command above (or
whatever the real equivalent turns out to be) against both chem-lab `.bddl` files, with a
text embedding for the new instruction computed via `colab_compute_t5_embedding.py` first,
and record the resulting video/success in this repo.

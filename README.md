# Toy Blocks Collection: how we collected data, trained and verified

[中文版 README](README_zh.md)

Based on the course repository [HCIS-lab/physical-ai26-course-project](https://github.com/HCIS-lab/physical-ai26-course-project).

This README reproduces our newest model **M5** (ACT trained from scratch) and its dataset **`nodwell_v4`**: collecting the data, training, verifying the data and evaluating. The earlier models M1-M4 and their datasets are only offered for download (see [Earlier models](#earlier-models-m1-m4-download-only)).

## Pick your path

| I want to... | Go to |
|---|---|
| Check our result quickly (download M5 and run it in the simulator) | Setup, then **Part A** |
| Redo everything for M5: collect `nodwell_v4`, train, verify the data, evaluate | Setup, then **Part B** |
| Use the earlier models M1-M4 or their datasets | [Earlier models](#earlier-models-m1-m4-download-only) |

## Two shells

Two terminals are used, as in the course repository. Open each from the repository root.

| Shell | Open with | Used for |
|---|---|---|
| simulator shell | `make launch-sim` | collecting data, evaluating (anything that starts Isaac Sim) |
| general shell | `make launch-gen` | training, merging, verifying |

`exit` leaves a shell. Every step below says which shell to use.

## Setup (once)

The experiments ran on Linux with two NVIDIA RTX 3090 24 GB GPUs.

Before installing, make sure these tools are available. Nothing below runs without them:

```bash
uv --version
make --version
ffmpeg -version
nvidia-smi
```

Then:

```bash
git clone https://github.com/fangfangirl/toyblocks_select.git && cd toyblocks_select
git submodule update --init          # Isaac Lab
make install-gen                     # general environment
make install-sim                     # simulator environment
```

Afterwards, open the environment you need from the repository root (each command starts a new shell with that environment activated; `exit` leaves it):

```bash
make launch-gen                      # general shell: training, merging, verifying
make launch-sim                      # simulator shell: collecting data, evaluating
```

More details (Docker, troubleshooting) are in `docs/getting_started.md`.

## Part A. Run the M5 checkpoint (simulator shell)

Download M5 and run the official public scenario for 20 episodes.

```bash
hf download jimmy0214/act_nodwell_v4_scratch_72000_bs16x2 --include "checkpoints/072000/pretrained_model/*" --local-dir checkpoints/M5
OUT=outputs/eval_m5_downloaded SCENARIOS=public scripts/eval_m5.sh checkpoints/M5/checkpoints/072000/pretrained_model
```

## Part B. Reproduce M5 and the `nodwell_v4` dataset

### B0. Set your GPUs

The collection, training and evaluation scripts read the variable `GPUS` (evaluation: `GPU`), a list of GPU indices (`nvidia-smi` shows them). The defaults are `"0 1"` for collection and training and `0` for evaluation. Set it once in each shell before running anything in Part B:

```bash
export GPUS="0"          # one GPU
export GPUS="0 1"        # two GPUs; collection starts one worker per GPU, training uses all of them
```

With a different number of GPUs, collection only changes in speed. Training uses batch size 16 per GPU, so the total batch size is 16 x (number of GPUs) (32 for M5) and results can differ a little.

### B1. Collect the data (simulator shell)

```bash
scripts/collect_nodwell_v4.sh
```

This is `nodwell_v4`: 809 episodes, 2,309,227 frames at 60 fps. All settings are inside the script:

- The scripted demonstrator picks the green, blue and red block in that order and places them in the storage box; short hover pauses only (no long dwell before grasping, `TOYBLOCKS_NODWELL=1`).
- Block start positions: x 3.21-3.60 m, y 0.64-1.05 m, split into 12 x 12 cells, filled by a balanced sampler to 5 episodes per inner cell and 7 per cell on the outer ring; the closest two blocks start at least 6 cm apart (root positions). Lighting (intensity 2500-8000, color temperature 3000-6500 K) is drawn at random per episode.
- One background worker runs on each GPU in `GPUS` (see B0). The command returns at once; the workers keep running and stop by themselves when every cell is full. With 2 GPUs this takes about 24 hours.
- Each worker saves its own dataset: `datasets/toyblocks_nodwell_v4_w0`, `_w1`, ...
- Collection is random, so a new run has the same settings and coverage targets but not the same episodes. To use the same data, download the dataset (below).

**Or download our dataset** (skip the merge in B2). The scripts read the dataset from `datasets/toyblocks_nodwell_v4`:

```bash
hf download --repo-type dataset jimmy0214/toyblocks_nodwell_v4 --local-dir datasets/toyblocks_nodwell_v4
```

### B2. Merge and train M5 (general shell)

```bash
# Join the per-worker datasets into one (skip this if you downloaded the dataset)
scripts/merge_collected.sh toyblocks_nodwell_v4

# M5: ACT from scratch on nodwell_v4, 72,000 steps
scripts/train_act_v4.sh
```

| Item | Value |
|---|---|
| Policy | ACT (LeRobot `act`), ImageNet ResNet18 backbone, everything else from scratch; predicts 100 actions and executes 100 during training (`chunk_size=100`, `n_action_steps=100`), KL weight 10 |
| Learning rate | 2e-5 (backbone 2e-5) |
| Batch size | 16 per GPU on 2 GPUs (32 in total) |
| Steps | 72,000 (about 1 epoch), a checkpoint every 6,000 steps; about 7.5 hours on 2 x RTX 3090 |
| Other | seed 42, no image augmentation |
| Result folder | `outputs/train/act_nodwell_v4_scratch_72000_bs16x2`; the final checkpoint is `checkpoints/072000` |

After training, the script switches the `config.json` of every saved checkpoint to temporal ensemble (`n_action_steps=1`, `temporal_ensemble_coeff=0.01`), which is how M5 is evaluated in B4; `train_config.json` still records the training settings. The script stops if the dataset folder is missing (it tells you how to collect or download it) or if the result folder already exists. `STEPS` and `BATCH` can be overridden for a quick test, for example `STEPS=200 scripts/train_act_v4.sh` (use a fresh result folder afterwards).

### B3. Verify the data with the course tool (general shell)

```bash
uv run python scripts/store.py ingest --dataset datasets/toyblocks_nodwell_v4
uv run python scripts/store.py verify --store stores/toyblocks_nodwell_v4 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl
```

`verify` prints, for each requirement file, how many cells are covered. Our two requirements:
- positions x 3.21-3.60 m, y 0.64-1.05 m, split into 12 x 12 cells, at least 3 episodes per cell, for each of the three blocks;
- lighting intensity 2500-8000 and temperature 3000-6500 K, split into 5 x 5 cells, at least 5 episodes per cell.

For our `nodwell_v4` the result is `covered 144/144 cells (>= 3 each)` for the green, blue and red block, `covered 25/25 cells (>= 5 each)` for the lighting, and `RESULT: coverage spec met` for both. Two warnings appear: in episode 80 (blue block) and episode 756 (green block) the start position lies just outside the required area (by less than 0.1 mm and by about 3 mm), so those two positions are not counted; every cell is still covered.

To compare rollout success inside and outside the coverage, use a rollout log from B4 (`scripts/rollout.py` writes `outputs/rollout/<timestamp>.jsonl`):

```bash
uv run python scripts/store.py compare --store stores/toyblocks_nodwell_v4 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl --rollout-log <rollout log>
```

For the 48-episode `full_space` run of B4 this reports all 48 runs in distribution on both axes.

### B4. Evaluate M5 (simulator shell)

```bash
scripts/eval_m5.sh
```

The script evaluates the final checkpoint (`checkpoints/072000`) with temporal ensemble (the checkpoint's `config.json` must have `"n_action_steps": 1` and `"temporal_ensemble_coeff": 0.01`; the M5 checkpoint and the checkpoints written by `train_act_v4.sh` both do, otherwise the script stops). It runs the official public scenario and 20 scenarios of our own, one after another on one GPU (`GPU=0` by default), all with seed 42. Videos, `analysis.csv` and a log of every scenario are written to `outputs/eval_m5/<scenario>`, and the table to `outputs/eval_m5/RESULT.md`. The 48-episode scenarios take about 2 hours each on one GPU. Finished scenarios are skipped when you run the script again.

Options (environment variables): `SCENARIOS="public full_space"` runs only those scenarios (the table then goes to `RESULT_partial.md`), `ROUNDS=5` sets the number of episodes of every scenario to 5 for a quick check, and `OUT=<folder>` changes the output folder (use a new folder when you evaluate a different checkpoint, otherwise finished scenarios of the old one are reused).

To evaluate another checkpoint (for example the downloaded M5 of Part A), give the folder with its `config.json` as the first argument and use a new `OUT` folder. A quick check with 2 episodes per scenario:

```bash
ROUNDS=2 OUT=outputs/eval_m5_downloaded scripts/eval_m5.sh checkpoints/M5/checkpoints/072000/pretrained_model
```

**Our own scenarios.** `eval/toy_blocks_scenarios_eval.py` defines 21 scenarios: the public one, `public`, and 20 of our own. Choose one with `SCENARIO=<name>` and switch the task file; `scripts/eval_m5.sh` does this for you:

| Group | Names | What changes (everything else stays as in the public scenario) |
|---|---|---|
| Position | `wide_pos`, `full_space`, `pos_out` | blocks placed in a wider area: +-12 cm, the whole training range, +-17 cm |
| Light, inside the training range | `ct_3000`, `ct_6500` | color temperature fixed at 3000 K or 6500 K |
| Light, outside the training range | `dark_ood`, `bright_ood`, `ct_warm_ood`, `ct_cool_ood`, `ext_dark`, `ext_bright`, `ct_1500`, `ct_15000`, `color_light` | much darker or brighter light, extreme color temperature, colored light |
| Orientation | `yaw_big`, `yaw_ext` | blocks rotated by up to 0.5 rad or 1.5 rad |
| Spacing | `near_6_8`, `near_8_10`, `far_10` | nearest distance between blocks 6-8 cm, 8-10 cm, or at least 10 cm |
| Combined | `hard_combo` | wide positions, dim light and warm color temperature together |

The exact ranges are in the `SCENARIOS` table at the top of that file. `near_6_8` and `near_8_10` draw block positions again, with a different random draw each time, until the nearest gap between the blocks lies in the band.

**M5 results** (temporal ensemble, checkpoint 072000, seed 42).

| Scenario | Episodes | Succeeded |
|---|---|---|
| `public` (official) | 20 | 20 |
| `near_6_8` | 48 | 48 |
| `full_space` | 48 | 47 |
| `ext_dark` | 48 | 46 |
| `wide_pos` | 48 | 39 |
| `hard_combo` | 48 | 39 |
| `pos_out` | 48 | 32 |
| `near_8_10`, `far_10` | 20 each | 20 each |
| `yaw_big` | 20 | 19 |
| `yaw_ext` | 20 | 5 |
| `ct_3000`, `ct_6500`, `ct_warm_ood`, `ct_cool_ood`, `ct_1500`, `ct_15000`, `dark_ood`, `bright_ood`, `ext_bright`, `color_light` | 20 each | 20 each |

In the wide-position scenarios almost every failure is the red block (picked last).

## Where our code is

| Topic | Files |
|---|---|
| Scripted demonstrator | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` |
| Collection range, spacing, success check | `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`, `.../utils/domain_randomization.py` |
| Balanced sampling (12 x 12 cells) | `packages/simulator/src/simulator/utils/balanced_sampling.py` (test: `tests/test_balanced_sampling.py`) |
| Collection scripts | `scripts/collect_nodwell_v4.sh`, `scripts/datagen/generate.py`, `collect_toyblocks.sh`, `collect_toyblocks_multi.sh`, `scripts/merge_collected.sh` |
| Training (M5) | `scripts/train_act_v4.sh` |
| Data verification | `my_specs/` (our two requirement files), course tool `scripts/store.py` |
| Evaluation | `scripts/eval_m5.sh`, `scripts/rollout.py`, `scripts/rollout_analysis.py`, `eval/toy_blocks_scenarios_eval.py` |

## Resources

M5 and `nodwell_v4` are on Hugging Face under `jimmy0214`:

- Dataset: [`toyblocks_nodwell_v4`](https://huggingface.co/datasets/jimmy0214/toyblocks_nodwell_v4) (809 episodes)
- Checkpoint: [`act_nodwell_v4_scratch_72000_bs16x2`](https://huggingface.co/jimmy0214/act_nodwell_v4_scratch_72000_bs16x2) (M5; `config.json` is already set to temporal ensemble)

## Earlier models (M1-M4, download only)

M1-M4 and their datasets are only provided for download; this README does not reproduce them. Their data were collected before we changed the collection code (pick order blue, red, green and a closest block gap of 10 cm; the current code uses green, blue, red and 6 cm), so collecting them again with the current code would give different data. These repositories are on Hugging Face under `fangfang777`.

Datasets:
- [`toyblocks_wide_v2`](https://huggingface.co/datasets/fangfang777/toyblocks_wide_v2)
- [`toyblocks_nodwell_v3`](https://huggingface.co/datasets/fangfang777/toyblocks_nodwell_v3)

Checkpoints:

| Model | What | Repository |
|---|---|---|
| M1 | `wide_v2`, from scratch, 75k steps | [`act_M1_wide_v2_scratch_75k`](https://huggingface.co/fangfang777/act_M1_wide_v2_scratch_75k) |
| M2 | M1, 40k more steps on `wide_v2` (control) | [`act_M2_wide_v2_finetune_control`](https://huggingface.co/fangfang777/act_M2_wide_v2_finetune_control) |
| M3 | M1, 40k steps on `nodwell_v3` | [`act_M3_nodwell_v3_finetune`](https://huggingface.co/fangfang777/act_M3_nodwell_v3_finetune) |
| M4 | `nodwell_v3`, from scratch, 115k steps | [`act_M4_nodwell_v3_scratch`](https://huggingface.co/fangfang777/act_M4_nodwell_v3_scratch) |

To run one of them in the simulator, download it and use the same command as for M5 in Part A.

# Toy Blocks Collection: how we collected data, trained and verified

Based on the course repository [HCIS-lab/physical-ai26-course-project](https://github.com/HCIS-lab/physical-ai26-course-project)
(the original README is kept as [COURSE_README.md](COURSE_README.md)). Everything from the course repository is still here; this README only describes
what we changed and how to repeat our experiments for the task **Toy Blocks Collection**.

## The pipeline in one picture

```
 1 collect demos        2 merge + filter        3 train ACT           4 verify data          5 evaluate
 (simulator shell)  ->  (general shell)     ->  (general shell)   ->  (general shell)   ->   (simulator shell)
 wide_v2, nodwell_v3    nodwell_v3: 431 ep      M1, M2, M3, M4        store.py + my_specs    rollout.py
```

Two shells are used, as in the course repository: the **simulator shell** (`make launch-sim`) starts Isaac Sim (collection and evaluation);
the **general shell** (`make launch-gen`) is for everything else (training, merging, verification).

## What we changed (and where)

| Topic | Files |
|---|---|
| Scripted demonstrator | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` |
| Collection range, spacing, success check | `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`, `.../utils/domain_randomization.py` |
| Balanced sampling (12 x 12 cells) | `packages/simulator/src/simulator/utils/balanced_sampling.py` (test: `tests/test_balanced_sampling.py`) |
| Collection scripts | `scripts/datagen/generate.py`, `collect_toyblocks.sh`, `collect_toyblocks_multi.sh` |
| Training | `scripts/train_base.sh` (M1), `scripts/finetune_after_collect.sh` (M2, M3), `scripts/train_scratch.sh` (M4) |
| Data verification | `my_specs/` (our two requirement files), course tool `scripts/store.py` |
| Evaluation | `scripts/rollout.py`, `scripts/rollout_analysis.py`, `eval/toy_blocks_scenarios_eval.py`, `scripts/eval_suite.sh` |

## Before you start

- Linux with NVIDIA RTX GPUs (RT cores are needed for rendering; see `COURSE_README.md` for the course's requirements). We used 3 x RTX 3090 24 GB and about 100 GB of free disk.
- `fangfang777` in the commands is only a folder name under `./datasets/`. Keep it as it is: the scripts expect it, and nothing is uploaded. Collection and training need no Hugging Face or W&B account.
- A Hugging Face login (`hf auth login`) is needed only to download our published datasets or checkpoints (see Resources). Weights & Biases logging is off by default (`WANDB=1` turns it on after `wandb login`).
- GPU indices (`GPUS="0 1 3"`, the default in the collection scripts) are the GPUs to use; set `GPUS` to match your machine. One collection worker runs per index.

## Step 0. Install

```bash
git clone <this repository> && cd <this repository>
git submodule update --init          # Isaac Lab
make install-gen                     # general environment  -> .venv
make install-sim                     # simulator environment -> .venv-sim
```

More details (Docker, Brev, troubleshooting) are in `docs/getting_started.md`.
Open a shell with `make launch-sim` (simulator) or `make launch-gen` (general); `exit` leaves it. Run every command below from the repository root.

## Step 1. Collect demonstrations (simulator shell)

All settings are already in the two scripts, so you only paste one command per dataset. Open the simulator shell (`make launch-sim`) and run from the repository root:

```bash
scripts/collect_wide_v2.sh        # wide_v2: 12 episodes per inner cell, 20 on the outer ring (about 2085 episodes)
scripts/collect_nodwell_v3.sh     # nodwell_v3: 3 episodes per cell (about 448 attempts, 443 successful)
```

Use `GPUS="0 1 2" scripts/collect_wide_v2.sh` to pick other GPUs. The script starts one background worker per GPU and returns at once. Each worker saves its own dataset (`datasets/fangfang777/toyblocks_wide_v2_w0`, `_w1`, ...). They stop by themselves when every cell is full, which takes many hours (days for `wide_v2`).

- Progress: `grep -a '[balance]' outputs/collect/w*/*.log | tail`.
- Stop early: `kill -INT <pid>` on your own `generate.py` processes (find them with `pgrep -af generate.py`). Run the same script again later to continue from what was saved. Do not use `collect_toyblocks_multi.sh stop` if other people run `generate.py` on the same machine.
- The episodes are randomized, so a new run gives the same settings and the same coverage targets, but not the identical episodes. Our exact datasets are on Hugging Face (see Resources).

## Step 2. Merge and filter (general shell)

`scripts/finetune_after_collect.sh` first merges the per-worker datasets, then removes episodes with a still period longer than 60 frames (1 s), and then trains M3 (Step 3).
The script's header lists every variable you can override. To only merge the per-worker datasets (for example `wide_v2`, which M1 trains on), run in the general shell:

```bash
scripts/merge_collected.sh toyblocks_wide_v2
```

The 431 episodes we trained on are listed in `train_data/act_nodwell_ft75k.episodes` (episode indices of the merged `nodwell_v3`).

## Step 3. Train (general shell)

| Model | What | Command | Result |
|---|---|---|
| M1 | ACT from scratch on `wide_v2`, 270k steps (we use 75k) | `scripts/train_base.sh` | `outputs/train/act_wide_v2_base` |
| M3 | finetune M1-75k on `nodwell_v3`, 40k steps | `SKIP_WAIT=1 SKIP_FULL_CHECK=1 scripts/finetune_after_collect.sh` | `outputs/train/act_nodwell_ft75k` |
| M2 | control: same finetune on `wide_v2` | `NAME=toyblocks_wide_v2 SRC=toyblocks_wide_v2 RUN=outputs/train/act_wide_ft75k_ctrl scripts/finetune_after_collect.sh` | `outputs/train/act_wide_ft75k_ctrl` |
| M4 | ACT from scratch on `nodwell_v3` only, 115k steps | `scripts/train_scratch.sh` | `outputs/train/act_nodwell_scratch` |

Common settings: batch size 8 per GPU on 3 GPUs, seed 42, no image augmentation, KL weight 10, chunk size 100. Learning rate 2e-5 for M1 and M4, 1e-5 for M2 and M3.
Run M1 first: M2 and M3 start from its 75k checkpoint (`outputs/train/act_wide_v2_base/checkpoints/075000`). Training logs are written next to each run (`<run>.log`).

## Step 4. Verify the datasets with the course tool (general shell)

```bash
uv run python scripts/store.py ingest --dataset datasets/fangfang777/toyblocks_wide_v2
uv run python scripts/store.py verify --store stores/toyblocks_wide_v2 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl
```

Repeat with `toyblocks_nodwell_v3`. The report says which cells pass: `verify` prints one report per spec with the number of covered cells.
Our two requirements: object positions in x 3.21-3.60 m, y 0.64-1.05 m split into 12 x 12 cells with at least 3 episodes per cell; lighting (intensity 2500-8000, temperature 3000-6500 K) split into 5 x 5 cells with at least 5 episodes per cell.

To compare rollout success inside and outside the coverage, use the log written by Step 5:

```bash
uv run python scripts/store.py compare --store stores/toyblocks_wide_v2 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl --rollout-log <rollout log>
```

## Step 5. Evaluate (simulator shell)

One checkpoint on the public scenario (16 episodes, seed 42):

```bash
python scripts/rollout.py --task eval/toy_blocks_collection_eval.py --policy_type lerobot-act \
    --policy_checkpoint_path <checkpoint dir>/pretrained_model --eval_rounds 16 --seed 42 \
    --device cuda --enable_cameras --headless --video_dir <output dir>/videos
```

- We evaluate with **temporal ensemble**: before running, edit the checkpoint's `config.json` to `"n_action_steps": 1` and `"temporal_ensemble_coeff": 0.01` (this is what `scripts/eval_suite.sh` does automatically).
- Our custom scenarios (wide positions, dark, bright, ...): use `--task eval/toy_blocks_scenarios_eval.py` and set `SCENARIO=<name>` (the names are in that file).
- The whole set of evaluations in the report (four models, seeds 42-45, custom scenarios, inference modes) is `scripts/eval_suite.sh`; results go to `outputs/eval/<model>_<step>__<scenario>__<mode>__seed<seed>/videos/analysis.csv`.

## Resources

All repositories are on Hugging Face under `fangfang777` and are gated: log in (`hf auth login`) and accept the access terms on the repository page before downloading.

Datasets:
- [`toyblocks_wide_v2`](https://huggingface.co/datasets/fangfang777/toyblocks_wide_v2)
- [`toyblocks_nodwell_v3`](https://huggingface.co/datasets/fangfang777/toyblocks_nodwell_v3)

Checkpoints (ACT; `config.json` is already set to temporal ensemble):

| Model | Repository |
|---|---|
| M1 | [`act_M1_wide_v2_scratch_75k`](https://huggingface.co/fangfang777/act_M1_wide_v2_scratch_75k) |
| M2 | [`act_M2_wide_v2_finetune_control`](https://huggingface.co/fangfang777/act_M2_wide_v2_finetune_control) |
| M3 (submitted) | [`act_M3_nodwell_v3_finetune`](https://huggingface.co/fangfang777/act_M3_nodwell_v3_finetune) |
| M4 | [`act_M4_nodwell_v3_scratch`](https://huggingface.co/fangfang777/act_M4_nodwell_v3_scratch) |

## Notes

The commands were written from the scripts we ran; the repository was reorganised afterwards and the commands were not re-run on a fresh machine.
Comments inside some scripts are in Chinese.

# Toy Blocks Collection: how we collected data, trained and verified

[中文版 README](README_zh.md)

Based on the course repository [HCIS-lab/physical-ai26-course-project](https://github.com/HCIS-lab/physical-ai26-course-project)
(the original README is kept as [COURSE_README.md](COURSE_README.md)). Everything from the course repository is still here; this README only describes
what we changed and how to repeat our experiments for the task **Toy Blocks Collection**.

## Pick your path

| I want to... | Go to |
|---|---|
| Check our result quickly (download a trained model and run it in the simulator) | Setup, then **Part A** |
| Redo everything: collect data, train, verify, evaluate | Setup, then **Part B** |

## Two shells

Two terminals are used, as in the course repository. Open each from the repository root.

| Shell | Open with | Used for |
|---|---|---|
| simulator shell | `make launch-sim` | collecting data, evaluating (anything that starts Isaac Sim) |
| general shell | `make launch-gen` | training, merging, verifying |

`exit` leaves a shell. Every step below says which shell to use.

## Setup (once)

You need Linux and NVIDIA RTX GPUs (see `COURSE_README.md`). We used 3 x RTX 3090 24 GB and about 100 GB of free disk.

```bash
git clone https://github.com/fangfangirl/toyblocks_select.git && cd toyblocks_select
git submodule update --init          # Isaac Lab
make install-gen                     # general environment
make install-sim                     # simulator environment
```

More details (Docker, troubleshooting) are in `docs/getting_started.md`.

Accounts: collection and training need none. Only downloading our datasets or checkpoints needs a Hugging Face login (`hf auth login`, then accept the access terms on the repository page, because they are gated). The name `fangfang777` that appears in the commands is just a folder name under `datasets/`; keep it as it is.

## Part A. Run our trained model (simulator shell)

M3 is the model we submit. Download it and run 16 episodes of the public scenario:

```bash
hf download fangfang777/act_M3_nodwell_v3_finetune --local-dir checkpoints/M3
python scripts/rollout.py --task eval/toy_blocks_collection_eval.py --policy_type lerobot-act \
    --policy_checkpoint_path checkpoints/M3 --eval_rounds 16 --seed 42 \
    --device cuda --enable_cameras --headless --video_dir outputs/eval_demo/videos
```

The downloaded `config.json` is already set to temporal ensemble, so nothing needs editing. The videos and an `analysis.csv` (one row per episode, with success or failure) are written to `outputs/eval_demo/videos`.

## Part B. Reproduce everything

### B0. Choose your GPUs (do this first)

Every collection, training and evaluation script reads the variable `GPUS`, a list of GPU indices (`nvidia-smi` shows them). The default is `"0 1 3"` (the GPUs we used). Set it once in each shell before running anything in Part B:

```bash
export GPUS="0"          # one GPU
export GPUS="0 1"        # two GPUs; collection starts one worker per GPU, training uses all of them
```

Keep one GPU free for your display if it is connected to one. With a different number of GPUs, collection only changes in speed. Training uses batch size 8 per GPU, so the total batch size is 8 x (number of GPUs) and results can differ a little from ours.

### B1. Collect data (simulator shell)

All settings are inside the two scripts. Paste one command per dataset:

```bash
# about 2085 episodes: 12 per inner cell, 20 on the outer ring
scripts/collect_wide_v2.sh

# about 448 attempts: 3 per cell
scripts/collect_nodwell_v3.sh
```

- One background worker runs on each GPU in `GPUS` (see B0).
- The command returns at once; the workers keep running and stop by themselves when every cell is full. This takes many hours (days for `wide_v2`).
- Each worker saves its own dataset: `datasets/fangfang777/toyblocks_wide_v2_w0`, `_w1`, ...
- Progress: `grep -a '[balance]' outputs/collect/w*/*.log | tail`.
- Stop early with `kill -INT <pid>` on your own `generate.py` processes (`pgrep -af generate.py` lists them). Running the same script again continues from what was saved. Do not use `collect_toyblocks_multi.sh stop` if other people run `generate.py` on the same machine.
- Collection is random, so a new run has the same settings and coverage targets but not the same episodes. For our exact episodes, download the datasets (see Resources).

### B2. Merge and train (general shell)

Run in this order; M2 and M3 start from the M1 checkpoint.

```bash
# Join the per-worker datasets of wide_v2 into one
scripts/merge_collected.sh toyblocks_wide_v2

# M1: wide_v2 from scratch (we use its 75k-step checkpoint)
scripts/train_base.sh

# M3: merge nodwell_v3, drop episodes with a still period over 1 s (431 left), finetune M1-75k for 40k steps
SKIP_WAIT=1 SKIP_FULL_CHECK=1 scripts/finetune_after_collect.sh

# M2 (control): the same finetune, on wide_v2
NAME=toyblocks_wide_v2 SRC=toyblocks_wide_v2 RUN=outputs/train/act_wide_ft75k_ctrl scripts/finetune_after_collect.sh

# M4: nodwell_v3 from scratch, 115k steps
scripts/train_scratch.sh
```

| Model | What | Result folder | Learning rate |
|---|---|---|---|
| M1 | `wide_v2`, from scratch, 270k steps (75k used) | `outputs/train/act_wide_v2_base` | 2e-5 |
| M2 | M1-75k, 40k more steps on `wide_v2` | `outputs/train/act_wide_ft75k_ctrl` | 1e-5 |
| M3 | M1-75k, 40k steps on `nodwell_v3` | `outputs/train/act_nodwell_ft75k` | 1e-5 |
| M4 | `nodwell_v3`, from scratch, 115k steps | `outputs/train/act_nodwell_scratch` | 2e-5 |

Common settings: batch size 8 per GPU on 3 GPUs, seed 42, no image augmentation, KL weight 10, chunk size 100. Logs are written next to each run (`<run>.log`). The 431 episodes M3 and M4 train on are listed in `train_data/act_nodwell_ft75k.episodes`.

The M3 script stops at its quality check if fewer than 300 episodes remain. If you collected fewer, lower the limit, for example `MIN_EPS=100 scripts/finetune_after_collect.sh`. The merge works with any number of workers: `scripts/merge_collected.sh` and `finetune_after_collect.sh` pick up every `<name>_w0`, `_w1`, ... that exists (we tested 1 and 3 workers). If you collected your own `nodwell_v3`, M3's script chooses the episodes itself (it drops long still periods), so your count can differ from 431. `train_scratch.sh` (M4) reads the episode list that the M3 run writes (`outputs/train/act_nodwell_ft75k.episodes`), so run M3 first; without that file it trains on all episodes. To reproduce our exact M4 from our downloaded `nodwell_v3`, first copy our list: `cp train_data/act_nodwell_ft75k.episodes outputs/train/`.

### B3. Verify the data with the course tool (general shell)

```bash
uv run python scripts/store.py ingest --dataset datasets/fangfang777/toyblocks_wide_v2
uv run python scripts/store.py verify --store stores/toyblocks_wide_v2 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl
```

Repeat with `toyblocks_nodwell_v3`. `verify` prints, for each requirement file, how many cells are covered. Our two requirements:
- positions x 3.21-3.60 m, y 0.64-1.05 m, split into 12 x 12 cells, at least 3 episodes per cell;
- lighting intensity 2500-8000 and temperature 3000-6500 K, split into 5 x 5 cells, at least 5 episodes per cell.

To compare rollout success inside and outside the coverage, use a rollout log from B4:

```bash
uv run python scripts/store.py compare --store stores/toyblocks_wide_v2 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl --rollout-log <rollout log>
```

### B4. Evaluate (simulator shell)

`scripts/eval_suite.sh` runs every evaluation in the report (four models, seeds 42-45, our custom scenarios, different inference modes) and sets temporal ensemble for you. Results go to `outputs/eval/<model>_<step>__<scenario>__<mode>__seed<seed>/videos/analysis.csv`.

To run one model by hand, use the command from Part A with your own checkpoint folder (`outputs/train/<run>/checkpoints/<step>/pretrained_model`). Before running, edit that folder's `config.json` to `"n_action_steps": 1` and `"temporal_ensemble_coeff": 0.01`.

**Our own scenarios.** Besides the course's public scenario, `eval/toy_blocks_scenarios_eval.py` defines 20 scenarios of our own. Choose one with `SCENARIO=<name>` and switch the task file:

```bash
SCENARIO=full_space python scripts/rollout.py --task eval/toy_blocks_scenarios_eval.py --policy_type lerobot-act \
    --policy_checkpoint_path checkpoints/M3 --eval_rounds 16 --seed 42 \
    --device cuda --enable_cameras --headless --video_dir outputs/eval_demo/full_space
```

| Group | Names | What changes (everything else stays as in the public scenario) |
|---|---|---|
| Position | `wide_pos`, `full_space`, `pos_out` | blocks placed in a wider area: +-12 cm, the whole training range, +-17 cm |
| Light, inside the training range | `ct_3000`, `ct_6500` | color temperature fixed at 3000 K or 6500 K |
| Light, outside the training range | `dark_ood`, `bright_ood`, `ct_warm_ood`, `ct_cool_ood`, `ext_dark`, `ext_bright`, `ct_1500`, `ct_15000`, `color_light` | much darker or brighter light, extreme color temperature, colored light |
| Orientation | `yaw_big`, `yaw_ext` | blocks rotated by up to 0.5 rad or 1.5 rad |
| Spacing | `near_8_10`, `far_10` | nearest distance between blocks 8-10 cm, or at least 10 cm |
| Combined | `hard_combo` | wide positions, dim light and warm color temperature together |

The exact ranges are in the `SCENARIOS` table at the top of that file.

## Where our code is

| Topic | Files |
|---|---|
| Scripted demonstrator | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` |
| Collection range, spacing, success check | `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`, `.../utils/domain_randomization.py` |
| Balanced sampling (12 x 12 cells) | `packages/simulator/src/simulator/utils/balanced_sampling.py` (test: `tests/test_balanced_sampling.py`) |
| Collection scripts | `scripts/datagen/generate.py`, `collect_toyblocks.sh`, `collect_toyblocks_multi.sh` |
| Training | `scripts/train_base.sh` (M1), `scripts/finetune_after_collect.sh` (M2, M3), `scripts/train_scratch.sh` (M4) |
| Data verification | `my_specs/` (our two requirement files), course tool `scripts/store.py` |
| Evaluation | `scripts/rollout.py`, `scripts/rollout_analysis.py`, `eval/toy_blocks_scenarios_eval.py`, `scripts/eval_suite.sh` |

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

The commands were written from the scripts we ran; the repository was reorganised afterwards and the commands were not re-run on a fresh machine. Comments inside some scripts are in Chinese.

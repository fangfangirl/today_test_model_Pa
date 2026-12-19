#!/usr/bin/env bash
# M5: train ACT from scratch on the merged toyblocks_nodwell_v4 dataset.
#   scripts/train_act_v4.sh
# Effective batch = BATCH x number of GPUs (BATCH default 16 per GPU; we used 2 GPUs = 32).
# STEPS env var changes the number of steps (default 72000).
# Trained with chunk_size=100, n_action_steps=100; after a successful run, the saved checkpoint config.json files
# are rewritten to temporal ensemble (n_action_steps=1, coeff=0.01) so they can be evaluated directly.
cd "$(dirname "$0")/.." || exit 1
GPUS=${GPUS:-"0 1"}   # GPU indices to train on, e.g. GPUS="0" for a single GPU
n=$(echo $GPUS | wc -w); multi=(); [ "$n" -gt 1 ] && multi=(--multi_gpu --num_processes="$n")
STEPS=${STEPS:-72000}; BATCH=${BATCH:-16}
RUN=outputs/train/act_nodwell_v4_scratch_72000_bs16x2
[ -e $RUN ] && { echo "$RUN already exists"; exit 1; }
HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$PWD/datasets}
if [ ! -f "$HF_LEROBOT_HOME/toyblocks_nodwell_v4/meta/info.json" ]; then
    echo "Dataset not found: $HF_LEROBOT_HOME/toyblocks_nodwell_v4"
    echo "Get it either by:"
    echo "  - collecting + merging: scripts/collect_nodwell_v4.sh, then scripts/merge_collected.sh toyblocks_nodwell_v4"
    echo "  - downloading: hf download --repo-type dataset jimmy0214/toyblocks_nodwell_v4 --local-dir datasets/toyblocks_nodwell_v4"
    exit 1
fi
mkdir -p "$(dirname $RUN)"
HF_LEROBOT_HOME=$HF_LEROBOT_HOME HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS// /,} .venv/bin/accelerate launch "${multi[@]}" .venv/bin/lerobot-train \
    --dataset.repo_id=toyblocks_nodwell_v4 \
    --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
    --policy.chunk_size=100 --policy.n_action_steps=100 --policy.kl_weight=10.0 \
    --policy.input_features='{"observation.state": {"type":"STATE","shape":[9]}, "observation.images.front": {"type":"VISUAL","shape":[3,480,640]}, "observation.images.wrist": {"type":"VISUAL","shape":[3,480,640]}}' \
    --batch_size=$BATCH --steps=$STEPS --save_freq=6000 --num_workers=8 --seed=42 \
    --output_dir=$RUN --job_name=act_nodwell_v4_scratch_72000_bs16x2 --wandb.enable=false > $RUN.log 2>&1
rc=$?; echo "training finished exit=$rc"
if [ $rc -eq 0 ]; then
    python3 - "$RUN" <<'PY' || echo "WARNING: failed to rewrite checkpoint config.json files"
import glob, json, sys
for f in glob.glob(sys.argv[1] + "/checkpoints/*/pretrained_model/config.json"):
    c = json.load(open(f)); c["n_action_steps"] = 1; c["temporal_ensemble_coeff"] = 0.01
    json.dump(c, open(f, "w"), indent=2)
PY
    echo "saved config.json files switched to temporal ensemble for evaluation (training used n_action_steps=100; train_config.json untouched)"
fi
exit $rc

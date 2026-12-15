#!/usr/bin/env bash
# M1: train ACT from scratch on toyblocks_wide_v2 (270k steps, checkpoint every 5k; we use the 75k checkpoint).
#   scripts/train_base.sh
cd "$(dirname "$0")/.." || exit 1
GPUS=${GPUS:-"0 1 3"}   # GPU indices to train on, e.g. GPUS="0" for a single GPU
n=$(echo $GPUS | wc -w); multi=(); [ "$n" -gt 1 ] && multi=(--multi_gpu --num_processes="$n")
RUN=outputs/train/act_wide_v2_base
[ -e $RUN ] && { echo "$RUN already exists"; exit 1; }
HF_LEROBOT_HOME=$PWD/datasets HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS// /,} .venv/bin/accelerate launch "${multi[@]}" .venv/bin/lerobot-train \
    --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
    --dataset.repo_id=fangfang777/toyblocks_wide_v2 \
    --steps=270000 --batch_size=8 --save_freq=5000 --num_workers=8 --seed=42 \
    --output_dir=$RUN --job_name=act_wide_v2_base --wandb.enable=false > $RUN.log 2>&1

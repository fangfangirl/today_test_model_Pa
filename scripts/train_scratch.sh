#!/usr/bin/env bash
# 只用 nodwell_v3（431 集）從零訓練 ACT，設定和原本的 base 訓練相同（lr 2e-5、batch 8×3）。
# 115000 步 = 新模型的總步數（75k + 40k）。用法：setsid nohup scripts/train_scratch.sh [要等的 pid] > outputs/train_scratch.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
while [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; do sleep 120; done
GPUS=${GPUS:-"0 1 3"}   # GPU indices to train on, e.g. GPUS="0" for a single GPU
n=$(echo $GPUS | wc -w); multi=(); [ "$n" -gt 1 ] && multi=(--multi_gpu --num_processes="$n")
# Episode list written by the M3 run (finetune_after_collect.sh); without it, train on all episodes.
LIST=outputs/train/act_nodwell_ft75k.episodes
eps=(); if [ -s $LIST ]; then eps=(--dataset.episodes="$(cat $LIST)"); else echo "$LIST not found (run M3 first): using all episodes"; fi
RUN=outputs/train/act_nodwell_scratch
[ -e $RUN ] && { echo "$RUN 已存在"; exit 1; }
echo "$(date '+%m-%d %H:%M') 開始訓練"
HF_LEROBOT_HOME=$PWD/datasets HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS// /,} .venv/bin/accelerate launch "${multi[@]}" .venv/bin/lerobot-train \
    --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
    --dataset.repo_id=fangfang777/toyblocks_nodwell_v3 "${eps[@]}" \
    --steps=115000 --batch_size=8 --save_freq=5000 --num_workers=8 --seed=42 \
    --output_dir=$RUN --job_name=act_nodwell_scratch \
    --wandb.enable=false > $RUN.log 2>&1
echo "$(date '+%m-%d %H:%M') 訓練結束 exit=$?"

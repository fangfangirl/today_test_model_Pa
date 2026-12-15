#!/usr/bin/env bash
# Collect the wide_v2 dataset with the settings we used (12 episodes per inner cell, 20 on the outer ring).
# Run in the simulator shell.  GPUS="0 1 2" scripts/collect_wide_v2.sh   to pick your own GPUs (one worker each).
cd "$(dirname "$0")/.." || exit 1
exec scripts/datagen/collect_toyblocks_multi.sh fangfang777/toyblocks_wide_v2 "${GPUS:-0 1 3}" 12 20

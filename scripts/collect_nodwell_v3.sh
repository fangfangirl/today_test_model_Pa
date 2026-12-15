#!/usr/bin/env bash
# Collect the nodwell_v3 dataset with the settings we used (3 episodes per cell).
# Run in the simulator shell.  GPUS="0 1 2" scripts/collect_nodwell_v3.sh   to pick your own GPUs (one worker each).
cd "$(dirname "$0")/.." || exit 1
export TOYBLOCKS_NODWELL=1 COLLECT_INHIBITED=1
exec scripts/datagen/collect_toyblocks_multi.sh fangfang777/toyblocks_nodwell_v3 "${GPUS:-0 1 3}" 3 3

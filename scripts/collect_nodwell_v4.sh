#!/usr/bin/env bash
# Collect the nodwell_v4 dataset (used to train M5) with the settings we used.
#   Pick order: green, blue, red.  Closest block gap: 6 cm (set in the repo's env cfg).
#   5 episodes per inner cell, 7 on the outer ring of the 12x12 grid.
#   We collected 809 episodes with 2 GPUs in about 24 h.
# Run in the simulator shell.  GPUS="0 1 2" scripts/collect_nodwell_v4.sh   to pick your own GPUs (one worker each).
# Per-worker datasets: datasets/toyblocks_nodwell_v4_w0, _w1, ...
# Merge afterwards with:  scripts/merge_collected.sh toyblocks_nodwell_v4
cd "$(dirname "$0")/.." || exit 1
export TOYBLOCKS_NODWELL=1 COLLECT_INHIBITED=1
exec scripts/datagen/collect_toyblocks_multi.sh toyblocks_nodwell_v4 "${GPUS:-0 1}" 5 7

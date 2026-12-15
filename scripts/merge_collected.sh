#!/usr/bin/env bash
# Merge the per-worker datasets (<name>_w0, _w1, ...) into one.  Usage: scripts/merge_collected.sh toyblocks_wide_v2
cd "$(dirname "$0")/.." || exit 1
[ -n "${1:-}" ] || { echo "usage: merge_collected.sh toyblocks_wide_v2"; exit 1; }
N=${1:?usage: merge_collected.sh toyblocks_wide_v2 | toyblocks_nodwell_v3}
ids=$(for d in $(ls -d ${HF_LEROBOT_HOME:-$PWD/datasets}/fangfang777/${N}_w[0-9]* | sort -V); do printf "'fangfang777/%s'," "$(basename "$d")"; done)
HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$PWD/datasets} HF_HUB_OFFLINE=1 .venv/bin/lerobot-edit-dataset --repo_id "fangfang777/$N" \
    --operation.type merge --operation.repo_ids "[${ids%,}]"

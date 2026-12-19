#!/usr/bin/env bash
# Merge the per-worker datasets (<name>_w0, _w1, ...) in $HF_LEROBOT_HOME (default datasets/) into <name>.  Usage: scripts/merge_collected.sh toyblocks_nodwell_v4
cd "$(dirname "$0")/.." || exit 1
N=${1:?usage: merge_collected.sh toyblocks_nodwell_v4}
H=${HF_LEROBOT_HOME:-$PWD/datasets}
# .backup folders (<name>_w<i>.backup) are ignored: only exact <name>_w<digits> dirs are merged.
ids=$(for d in $(ls -d "$H/${N}"_w[0-9]* 2>/dev/null | sort -V); do b=$(basename "$d"); [[ $b =~ ^${N}_w[0-9]+$ ]] && printf "'%s'," "$b"; done)
[ -n "$ids" ] || { echo "no per-worker dataset $H/${N}_w* found"; exit 1; }
HF_LEROBOT_HOME=$H HF_HUB_OFFLINE=1 .venv/bin/lerobot-edit-dataset --repo_id "$N" \
    --operation.type merge --operation.repo_ids "[${ids%,}]"

#!/usr/bin/env bash
# Collect toy blocks demonstrations with several workers at once. GPUS lists one GPU index per
# worker, so a GPU can appear twice ("1 1 2 2 3 3" = two workers on each of GPU 1, 2, 3). Every
# worker has its own dataset (<REPO_ID>_w0, _w1, ... in the order of the list); the workers share
# one coverage count file, so together they fill the cells, and stop by themselves when every
# cell reached its target.
#
#   scripts/datagen/collect_toyblocks_multi.sh REPO_ID [GPUS] [BASE_TARGET] [EDGE_TARGET]
#   scripts/datagen/collect_toyblocks_multi.sh fangfang777/toyblocks_wide_v2 "1 2 3" 12 20
#   scripts/datagen/collect_toyblocks_multi.sh fangfang777/toyblocks_wide_v2 "1 1 2 2 3 3" 12 20
#
#   MULTI_EXTRA="--num_envs 2" scripts/datagen/collect_toyblocks_multi.sh ...   # several envs inside each worker (see HANDOFF_COLLECTION.md)
#   scripts/datagen/collect_toyblocks_multi.sh stop     # finish cleanly (about a minute)
#
# Afterwards merge the per-GPU datasets into one (see 改進紀錄.md). Run it again after a stop: the
# workers continue from what they saved, and the shared counts file keeps the totals.
set -u
cd "$(dirname "$0")/../.." || exit 1

if [ "${1:-}" = stop ]; then exec scripts/datagen/collect_toyblocks.sh stop; fi

REPO_ID=${1:?usage: collect_toyblocks_multi.sh REPO_ID [GPUS] [BASE_TARGET] [EDGE_TARGET]}
GPUS=${2:-"0 1 2"}
BASE=${3:-12}
EDGE=${4:-20}
STATE=outputs/collect/shared_counts_${REPO_ID//\//_}.json

rm -f outputs/collect/stop
export COLLECT_MULTI=1 COLLECT_BALANCE_TARGET=$BASE
export COLLECT_EXTRA="--balance_grid 12 --balance_edge_target $EDGE --balance_state $PWD/$STATE ${MULTI_EXTRA:-}"
mkdir -p outputs/collect

w=${WORKER_START:-0}   # WORKER_START=3 adds workers w3, w4, ... to a collection that is already running
for gpu in $GPUS; do
    # Show the worker only its own GPU: with --device cuda:N Isaac Sim still renders on GPU 0.
    CUDA_VISIBLE_DEVICES="$gpu" COLLECT_DEVICE=cuda COLLECT_LOGS="outputs/collect/w$w" \
        setsid nohup scripts/datagen/collect_toyblocks.sh "${REPO_ID}_w$w" 100000 50 \
        > "outputs/collect/worker_w$w.log" 2>&1 &
    echo "worker $w: GPU $gpu, dataset ${REPO_ID}_w$w, log outputs/collect/worker_w$w.log"
    w=$((w + 1))
    sleep "${START_GAP:-60}"   # loading the scene takes 3-5 CPU cores for ~1 minute; start one after the other so the peaks do not add up
done
echo "Shared counts: $STATE   (watch: grep -a '\[balance\]' outputs/collect/w*/*.log | tail)"

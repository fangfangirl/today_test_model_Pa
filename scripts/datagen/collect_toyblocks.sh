#!/usr/bin/env bash
# Record toy blocks demonstrations in chunks, restarting the simulator between chunks to free memory.
#
#   scripts/datagen/collect_toyblocks.sh [REPO_ID] [TARGET_EPISODES] [ATTEMPTS_PER_CHUNK]
#   scripts/datagen/collect_toyblocks.sh fangfang777/toyblocks_wide_v1 300 50
#
#   scripts/datagen/collect_toyblocks.sh stop     # finish cleanly; the episode in progress is dropped
#
# Run it again after any stop: it continues from the episodes already saved.
# After every good chunk the dataset is copied to <dataset>.backup, because a crash during
# recording can leave the dataset unreadable.
set -u

STOP_FILE="$(cd "$(dirname "$0")/../.." && pwd)/outputs/collect/stop"
if [ "${1:-}" = stop ]; then
    mkdir -p "$(dirname "$STOP_FILE")" && touch "$STOP_FILE"
    # SIGINT lets generate.py finalize the dataset before it exits.
    pkill -INT -f '^python scripts/datagen/generate.py' && echo "Stopping, wait about a minute." || echo "Nothing is recording."
    exit 0
fi

REPO_ID=${1:-fangfang777/toyblocks_wide_v1}
TARGET=${2:-300}
CHUNK=${3:-50}

# Keep the machine awake while collecting.
if [ -z "${COLLECT_INHIBITED:-}" ] && command -v systemd-inhibit >/dev/null; then
    export COLLECT_INHIBITED=1
    exec systemd-inhibit --what=sleep:idle --why="recording demonstrations" "$0" "$@"
fi

cd "$(dirname "$0")/../.." || exit 1
# shellcheck disable=SC1091
set +u; source scripts/sim_env.sh >/dev/null; set -u

DATA="$HF_LEROBOT_HOME/$REPO_ID"
LOGS=${COLLECT_LOGS:-outputs/collect}
mkdir -p "$LOGS"
exec 9>"$LOGS/lock"
flock -n 9 || { echo "A collection is already running."; exit 1; }
[ -z "${COLLECT_MULTI:-}" ] && rm -f "$STOP_FILE"

saved() {
    [ -f "$DATA/meta/info.json" ] || { echo 0; return; }
    python -c "import json,sys; print(json.load(open(sys.argv[1]))['total_episodes'])" "$DATA/meta/info.json"
}

empty_chunks=0
while true; do
    before=$(saved) || { echo "Cannot read $DATA. Restore it from $DATA.backup."; exit 1; }
    [ "$before" -ge "$TARGET" ] && break
    attempts=$((TARGET - before))
    [ "$attempts" -gt "$CHUNK" ] && attempts=$CHUNK
    resume=()
    [ -d "$DATA" ] && resume=(--resume)
    log="$LOGS/$(date +%Y%m%d-%H%M%S).log"
    echo "$(date +%H:%M) saved $before/$TARGET, next $attempts attempts, log $log"

    # generate.py counts --num_demos from the episodes already saved.
    PYTHONUNBUFFERED=1 python scripts/datagen/generate.py \
        --task HCIS-ToyBlocksCollection-SingleArm-v0 --device "${COLLECT_DEVICE:-cuda}" --enable_cameras --headless \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id "$REPO_ID" \
        --balance --balance_target "${COLLECT_BALANCE_TARGET:-3}" ${COLLECT_EXTRA:-} --num_demos $((before + attempts)) "${resume[@]}" >"$log" 2>&1
    status=$?

    after=$(saved) || { echo "Dataset unreadable after exit $status. Restore it from $DATA.backup."; exit 1; }
    grep -a "\[balance\]" "$log" | tail -1
    echo "$(date +%H:%M) chunk exit $status, +$((after - before)) episodes, $after saved"

    if [ "$status" -eq 0 ] && [ "$after" -gt "$before" ]; then
        rm -rf "$DATA.backup" && cp -r "$DATA" "$DATA.backup"
        empty_chunks=0
    fi
    grep -aq "every cell reached its target" "$log" && { echo "Every cell is full: $after episodes saved."; exit 0; }
    [ -f "$STOP_FILE" ] && { echo "Stopped on request: $after episodes saved."; exit 0; }
    if [ "$status" -ne 0 ] || [ "$after" -le "$before" ]; then
        empty_chunks=$((empty_chunks + 1))
        if [ "$empty_chunks" -ge 2 ]; then
            echo "Two bad chunks in a row, stopping. Check $log."
            exit 1
        fi
    fi
done
echo "Done: $(saved) episodes in $DATA"

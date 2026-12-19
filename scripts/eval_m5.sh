#!/usr/bin/env bash
# Evaluate one M5 checkpoint with temporal ensemble, one scenario after another on one GPU.
#   scripts/eval_m5.sh [CKPT_DIR]   (default: the 072000 checkpoint of scripts/train_act_v4.sh; a downloaded one such as checkpoints/M5/checkpoints/072000/pretrained_model also works)
# CKPT_DIR/config.json must already have "n_action_steps": 1 and "temporal_ensemble_coeff": 0.01 (the M5 checkpoint and the output of train_act_v4.sh do); otherwise the script prints what to set and exits.
# Env: GPU=0  OUT=outputs/eval_m5 (a different checkpoint needs a different OUT, e.g. `OUT=outputs/eval_m5_downloaded scripts/eval_m5.sh checkpoints/M5/checkpoints/072000/pretrained_model`, otherwise finished scenarios of the old checkpoint are reused)
#    SCENARIOS="public full_space" (subset)  ROUNDS=<n> (override the episode count of every scenario, e.g. for a quick check)
# Run in the simulator shell.  The 48-episode scenarios take about 2 h each on one GPU.
# Results: "$OUT"/<scenario>/videos/analysis.csv, "$OUT"/RESULT.md ("$OUT"/RESULT_partial.md when SCENARIOS or ROUNDS is set)
cd "$(dirname "$0")/.." || exit 1
CKPT=${1:-outputs/train/act_nodwell_v4_scratch_72000_bs16x2/checkpoints/072000/pretrained_model}
python3 - "$CKPT/config.json" <<'PY' || exit 1
import json, sys
try:
    c = json.load(open(sys.argv[1]))
except OSError as e:
    sys.exit(f"{e}\nset \"n_action_steps\": 1 and \"temporal_ensemble_coeff\": 0.01 in that config.json")
if c.get('n_action_steps') != 1 or c.get('temporal_ensemble_coeff') != 0.01:
    sys.exit(f"{sys.argv[1]}: n_action_steps={c.get('n_action_steps')}, temporal_ensemble_coeff={c.get('temporal_ensemble_coeff')}; set \"n_action_steps\": 1 and \"temporal_ensemble_coeff\": 0.01")
PY
CKPT=$(realpath "$CKPT")
GPU=${GPU:-0}; OUT=${OUT:-outputs/eval_m5}
# scenario:episodes
ALL="public:20 near_6_8:48 full_space:48 ext_dark:48 wide_pos:48 hard_combo:48 pos_out:48 near_8_10:20 far_10:20 yaw_big:20 yaw_ext:20
ct_3000:20 ct_6500:20 ct_warm_ood:20 ct_cool_ood:20 ct_1500:20 ct_15000:20 dark_ood:20 bright_ood:20 ext_bright:20 color_light:20"

mkdir -p "$OUT"

set +u; source scripts/sim_env.sh || { echo "sourcing scripts/sim_env.sh failed"; exit 1; }; set -u
episodes() { awk -F, 'NR>1 && !seen[$1]++ {n++; if ($2=="succeeded") k++} END {print k+0, n+0}' "$1/videos/analysis.csv" 2>/dev/null || echo 0 0; }  # succeeded, episodes (one row per object)
lines=()
for e in $ALL; do
    s=${e%:*}; n=${ROUNDS:-${e#*:}}
    [ -n "${SCENARIOS:-}" ] && [[ " $SCENARIOS " != *" $s "* ]] && continue
    read -r k m < <(episodes "$OUT/$s")
    if [ "${m:-0}" -lt "$n" ]; then
        task=eval/toy_blocks_scenarios_eval.py; [ $s = public ] && task=eval/toy_blocks_collection_eval.py
        SCENARIO=$s OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y CUDA_VISIBLE_DEVICES="$GPU" python scripts/rollout.py \
            --task $task --policy_type lerobot-act --policy_checkpoint_path "$CKPT" --eval_rounds $n --seed 42 \
            --device cuda --enable_cameras --headless --video_dir "$OUT/$s/videos" < /dev/null > "$OUT/$s.log" 2>&1
        rc=$?; [ $rc -eq 0 ] || echo "$s rollout exit=$rc"
        read -r k m < <(episodes "$OUT/$s")
    fi
    echo "$s $k/$m"; lines+=("$s $k/$m")
done
R=RESULT.md; [ -n "${SCENARIOS:-}${ROUNDS:-}" ] && R=RESULT_partial.md
{ echo "| scenario | succeeded/episodes |"; echo "|---|---|"
  for l in "${lines[@]}"; do echo "| ${l% *} | ${l#* } |"; done; } > "$OUT/$R"

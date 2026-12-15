#!/usr/bin/env bash
# 收集結束後自動接續：合併 -> 排除長停頓、品質檢查 -> 從 75k finetune -> 公開情境評估。不上傳、不推送任何東西。
#   setsid nohup scripts/finetune_after_collect.sh > outputs/finetune_after_collect.log 2>&1 &
# 任一步失敗就停下；重跑同一指令會跳過已完成的步驟。
# 可用環境變數覆蓋：NAME RUN SRC GPUS STEPS SAVE BATCH WORKERS LR MIN_EPS MAX_STILL EVAL=0 WANDB=1 MAX_MEDIAN(保留停頓的對照組設很大)
set -u
cd "$(dirname "$0")/.." || exit 1

NAME=${NAME:-toyblocks_nodwell_v3}
SRC=${SRC:-$(cd "${HF_LEROBOT_HOME:-$PWD/datasets}/fangfang777" 2>/dev/null && ls -d ${NAME}_w[0-9]* 2>/dev/null | sort -V | tr "\n" " ")}   # every per-worker dataset found, however many workers were used
RUN=${RUN:-outputs/train/act_nodwell_ft75k}
BASE_CK=outputs/train/act_wide_v2_base/checkpoints/075000/pretrained_model
BASE_EVAL=outputs/eval_act_wide_v2
OUT=${OUT:-outputs/eval_act_ft_nodwell}
GPUS=${GPUS:-"0 1 3"}            # GPU 2 接螢幕，不用
STEPS=${STEPS:-40000}
SAVE=${SAVE:-5000}
BATCH=${BATCH:-8}
WORKERS=${WORKERS:-8}
LR=${LR:-1e-5}
MIN_EPS=${MIN_EPS:-300}
MAX_STILL=${MAX_STILL:-60}         # 最長靜止超過這麼多格(60 格 = 1 秒)的集數不拿來訓練
die() { echo "$(date +%H:%M) 停止：$*"; exit 1; }
say() { echo "$(date +%m-%d\ %H:%M) $*"; }

# ---------- 1. 等收集結束 ----------
say "等收集結束"
while [ "${SKIP_WAIT:-0}" != 1 ] && ps -eo args | grep -qE '^python scripts/datagen/generate\.py|^bash scripts/datagen/collect_toyblocks\.sh'; do sleep 120; done
if [ "${SKIP_FULL_CHECK:-0}" != 1 ]; then
    grep -q "^Every cell is full" outputs/collect/worker_w*.log \
        || die "收集程序都不在了，但沒有任何一個回報「格子收滿」，可能是當掉。看 outputs/collect/worker_w*.log"
fi

# 合併和訓練用 .venv；.venv-sim 的 torchcodec 讀不了訓練影片，模擬器環境到評估時才載入
export HF_LEROBOT_HOME=$PWD/datasets
free -g | sed -n 2p; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; df -h . | tail -1
[ "$(df --output=avail -BG . | tail -1 | tr -dc 0-9)" -ge 40 ] || die "SSD 剩不到 40 GB"

# ---------- 2. 合併 ----------
MERGED=$HF_LEROBOT_HOME/fangfang777/$NAME
total() { .venv/bin/python -c "import json,sys;print(sum(json.load(open(f'{d}/meta/info.json'))['total_episodes'] for d in sys.argv[1:]))" "$@"; }
want=$(total $(for r in $SRC; do echo "$HF_LEROBOT_HOME/fangfang777/$r"; done)) || die "讀不到來源集數"
if [ ! -d "$MERGED" ]; then
    say "合併 $want 集"
    list=$(for r in $SRC; do printf "'fangfang777/%s'," "$r"; done)
    HF_HUB_OFFLINE=1 .venv/bin/lerobot-edit-dataset --repo_id "fangfang777/$NAME" \
        --operation.type merge --operation.repo_ids "[${list%,}]" || die "合併失敗"
fi
got=$(total "$MERGED") || die "合併後的資料集讀不到"
[ "$got" = "$want" ] || die "合併後 $got 集，應該是 $want 集。刪掉 $MERGED 再重跑"

# ---------- 3. 排除停頓太長的集數，再檢查其餘（正常是最長靜止 39-45 格；舊資料是 181/257 格） ----------
say "檢查資料品質"
mkdir -p "$(dirname "$RUN")"
.venv/bin/python - "$MERGED" "$MIN_EPS" "$MAX_STILL" "$RUN.episodes" "${MAX_MEDIAN:-45}" <<'PY' || die "資料品質不合格"
import glob, sys
import numpy as np, pandas as pd
root, min_eps, max_still, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
df = pd.concat(pd.read_parquet(f, columns=['episode_index', 'action', 'observation.state'])
               for f in sorted(glob.glob(f'{root}/data/*/*.parquet')))
keep, drop, runs, speed = [], [], [], []
for ep, g in df.groupby('episode_index'):
    a, s = np.stack(g.action.values), np.stack(g['observation.state'].values)
    still = (np.abs(np.diff(a[:, :7], axis=0)).max(1) < 1e-4) & (np.abs(np.diff(s[:, :7], axis=0)).max(1) < 1e-3)
    best = cur = 0
    for x in still:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    if best > max_still:
        drop.append(int(ep))
        continue
    keep.append(int(ep))
    runs.append(best)
    for t in np.where(np.diff((a[:, 7] > 0).astype(int)) == -1)[0] + 1:
        speed.append(np.abs(np.diff(s[t - 10:t + 1, :7], axis=0)).max(1).mean() * 60)
fast = np.mean(np.array(speed) > 0.05)
print(f'排除停頓超過 {max_still} 格的 {len(drop)} 集: {drop}')
print(f'用 {len(keep)} 集；最長靜止 中位 {np.median(runs):.0f} / 最大 {max(runs)} 格；合爪時手臂速度 >0.05 rad/s 佔 {fast:.1%}')
assert len(keep) >= min_eps, f'集數少於 {min_eps}'
assert np.median(runs) <= int(sys.argv[5]), '停頓太長'
assert fast <= 0.10, '太多次手臂還在動就合爪'
open(out, 'w').write(str(keep).replace(' ', ''))
PY

# ---------- 4. finetune ----------
FINAL=$RUN/checkpoints/$(printf %06d "$STEPS")/pretrained_model
if [ ! -f "$FINAL/model.safetensors" ]; then
    [ -e "$RUN" ] && die "$RUN 已存在但沒訓練完；改名或移走後再跑"
    n=$(echo $GPUS | wc -w)
    multi=(); [ "$n" -gt 1 ] && multi=(--multi_gpu --num_processes="$n")
    wb=(--wandb.enable=false)
    [ "${WANDB:-0}" = 1 ] && wb=(--wandb.enable=true --wandb.project=toyblocks-act --wandb.disable_artifact=true)
    # 沒有排除任何集數時不傳清單：LeRobot 用上千集的清單過濾幾百萬幀會非常慢
    eps=()
    [ "$(tr -cd , < "$RUN.episodes" | awk '{print length+1}')" = "$got" ] || eps=(--dataset.episodes="$(cat "$RUN.episodes")")
    say "finetune $STEPS 步（GPU $GPUS），log: $RUN.log"
    CUDA_VISIBLE_DEVICES=$(echo $GPUS | tr ' ' ,) HF_HUB_OFFLINE=1 .venv/bin/accelerate launch "${multi[@]}" .venv/bin/lerobot-train \
        --policy.path="$BASE_CK" --policy.device=cuda --policy.push_to_hub=false \
        --policy.optimizer_lr="$LR" --policy.optimizer_lr_backbone="$LR" \
        --dataset.repo_id="fangfang777/$NAME" "${eps[@]}" \
        --steps="$STEPS" --batch_size="$BATCH" --save_freq="$SAVE" --num_workers="$WORKERS" --seed=42 \
        --output_dir="$RUN" --job_name="$(basename "$RUN")" "${wb[@]}" > "$RUN.log" 2>&1 || die "訓練失敗，看 $RUN.log"
    [ -f "$FINAL/model.safetensors" ] || die "訓練結束但沒有 $FINAL"
fi
[ "${EVAL:-1}" = 1 ] || { say "EVAL=0，到此結束"; exit 0; }

# ---------- 5. 評估：seed 42 掃全部 checkpoint，最好的再跑 seed 43-45 跟原 75k 比 ----------
set +u; source scripts/sim_env.sh >/dev/null 2>&1; set -u
mkdir -p "$OUT"
rate() { # <資料夾> -> "成功 集數"
    python - "$1" <<'PY'
import csv, sys
try: e = {r['episode']: r['status'] for r in csv.DictReader(open(sys.argv[1] + '/videos/analysis.csv'))}
except OSError: e = {}
print(sum(v == 'succeeded' for v in e.values()), len(e))
PY
}
evaluate() { # <gpu> <ckpt 步數目錄> <seed>   （temporal ensemble，公開情境，16 集）
    local d=$OUT/s$2_seed$3 k n
    read -r k n < <(rate "$d")
    [ "$n" -ge 16 ] && return 0
    mkdir -p "$d"; cp -r "$RUN/checkpoints/$2/pretrained_model" "$d/"
    python - "$d/pretrained_model/config.json" <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c['n_action_steps'] = 1; c['temporal_ensemble_coeff'] = 0.01
json.dump(c, open(p, 'w'), indent=2)
PY
    OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y CUDA_VISIBLE_DEVICES=$1 python scripts/rollout.py \
        --task eval/toy_blocks_collection_eval.py --policy_type lerobot-act --policy_checkpoint_path "$d/pretrained_model" \
        --eval_rounds 16 --seed "$3" --device cuda --enable_cameras --headless --video_dir "$d/videos" > "$d/rollout.log" 2>&1
    say "GPU$1 $(basename "$d") 結束 exit=$? 成功/集數=$(rate "$d")"
}
run_jobs() { # "步數:seed" ...  分給各 GPU；啟動錯開，避免 rollout 記錄檔撞名
    local gpus=($GPUS) jobs=("$@") i g
    for i in "${!gpus[@]}"; do
        ( sleep $((i * 5))
          for ((g = i; g < ${#jobs[@]}; g += ${#gpus[@]})); do evaluate "${gpus[$i]}" "${jobs[$g]%:*}" "${jobs[$g]#*:}"; done ) &
    done
    wait
}

steps=$(ls "$RUN/checkpoints" | grep -E '^[0-9]+$' | sort)
say "評估 checkpoint：$(echo $steps)"
run_jobs $(for s in $steps; do echo "$s:42"; done)
best=$(for s in $steps; do read -r k n < <(rate "$OUT/s${s}_seed42"); [ "$n" -ge 16 ] && echo "$k $s"; done | sort -k1,1n -k2,2n | tail -1 | cut -d' ' -f2)
[ -n "$best" ] || die "沒有任何 checkpoint 跑完評估"
say "seed 42 最好：$best，加跑 seed 43-45"
run_jobs "$best:43" "$best:44" "$best:45"

# 比較只用 seed 43-45（seed 42 拿來挑 checkpoint，算進去會偏高）
{
    echo "# finetune（75k + $NAME $(tr -cd , < "$RUN.episodes" | awk '{print length+1}') 集）評估"
    echo; echo "公開情境、60 秒、temporal ensemble。"
    echo; echo "| checkpoint（seed 42） | 成功/集數 |"; echo "|---|---|"
    for s in $steps; do read -r k n < <(rate "$OUT/s${s}_seed42"); echo "| $s | $k/$n |"; done
    fk=0 fn=0 bk=0 bn=0
    for seed in 43 44 45; do
        read -r k n < <(rate "$OUT/s${best}_seed$seed"); fk=$((fk + k)); fn=$((fn + n))
        read -r k n < <(rate "$BASE_EVAL/s75_te_seed$seed"); bk=$((bk + k)); bn=$((bn + n))
    done
    echo; echo "seed 43-45：finetune $best = $fk/$fn，原本 75k = $bk/$bn"
} > "$OUT/RESULT.md"
cat "$OUT/RESULT.md"
say "全部完成：$OUT/RESULT.md"

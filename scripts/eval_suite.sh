#!/usr/bin/env bash
# Evaluation suite: public scenario, custom scenarios and inference modes for the four models (base = M1, new = M3, ctrl = M2, scratch = M4).
# 用法：setsid nohup scripts/eval_suite.sh > outputs/eval.log 2>&1 &
cd "$(dirname "$0")/.."
source scripts/sim_env.sh >/dev/null 2>&1
OUT=outputs/eval; CLAIMS=$OUT/.claims${ONLY:+_only}; mkdir -p $OUT; rm -rf $CLAIMS; mkdir $CLAIMS

# 工作格式：模型 步數 情境 模式(te/步數) seed 集數
jobs() {
    echo "new 040000 bright_ood te 42 12"; echo "new 040000 ext_bright te 42 16"   # 超亮燈光補測
    for s in 42 43 44 45; do echo "new 040000 public te $s 16"; echo "base 075000 public te $s 16"; done
    for s in 42 43 44 45; do echo "ctrl 005000 public te $s 16"; done   # 對照組只測原本最好的 checkpoint
    for c in 005000 010000 015000 020000 025000 030000 035000 040000; do echo "new $c public te 42 16"; done
    for c in 025000 050000 065000 070000 080000 085000 100000 150000 200000 270000; do echo "base $c public te 42 16"; done
    for h in 100 10 25 50; do echo "new 040000 public $h 43 16"; done
    for h in 100 25; do echo "base 075000 public $h 43 16"; done
    for h in 100; do echo "new 040000 public $h 44 16"; echo "new 040000 public $h 45 16"; done
    for m in "new 040000" "base 075000"; do
        for s in near_8_10:16 far_10:16 full_space:16 ext_dark:16 wide_pos:12 hard_combo:12 dark_ood:12 ct_warm_ood:12 ct_cool_ood:12 ct_3000:12; do
            echo "$m ${s%:*} te 42 ${s#*:}"; done
        for s in near_8_10 far_10 full_space; do echo "$m $s te 43 16"; done
        echo "$m full_space te 44 16"
    done
    echo "base 075000 bright_ood te 42 12"; echo "base 075000 ext_bright te 42 16"   # 原本模型的超亮兩組
    if [[ ${ONLY:-} == *scratch* ]]; then   # 從零訓練，訓練完才有 checkpoint，只在指定時列出
        for s in 42 43 44 45; do echo "scratch 115000 public te $s 16"; done
        for c in 005000 010000 020000 040000 075000; do echo "scratch $c public te 42 16"; done
        for s in near_8_10:16 far_10:16 full_space:16 ext_dark:16 wide_pos:12 hard_combo:12 dark_ood:12 ct_warm_ood:12 ct_cool_ood:12 ct_3000:12 bright_ood:12 ext_bright:16; do
            echo "scratch 115000 ${s%:*} te 42 ${s#*:}"; done
        for s in near_8_10 far_10 full_space; do echo "scratch 115000 $s te 43 16"; done
        echo "scratch 115000 full_space te 44 16"
    fi
}
ckpt() { case $1 in new) echo outputs/train/act_nodwell_ft75k;; base) echo outputs/train/act_wide_v2_base;; ctrl) echo outputs/train/act_wide_ft75k_ctrl;; scratch) echo outputs/train/act_nodwell_scratch;; esac; }
episodes() { awk -F, 'NR>1 && !seen[$1]++ {n++; if ($2=="succeeded") k++} END {print k+0, n+0}' "$1/videos/analysis.csv" 2>/dev/null || echo 0 0; }  # 成功 集數（一集有 3 列，一顆方塊一列）
finished() { local k n; read -r k n < <(episodes "$1"); [ "${n:-0}" -ge "$2" ]; }

worker() { # <gpu>
    while read -r m c scen mode seed n; do
        name=${m}_${c}__${scen}__${mode}__seed$seed; d=$OUT/$name
        finished $d $n && continue
        mkdir $CLAIMS/$name 2>/dev/null || continue
        src=$(realpath "$(ckpt $m)/checkpoints/$c/pretrained_model"); extra=()
        mkdir -p $d
        if [ $mode = te ]; then
            rm -rf $d/pretrained_model; cp -rs $src $d/pretrained_model   # 只放 symlink，不複製權重
            rm $d/pretrained_model/config.json
            python - $src/config.json $d/pretrained_model/config.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c['n_action_steps'] = 1; c['temporal_ensemble_coeff'] = 0.01
json.dump(c, open(sys.argv[2], 'w'), indent=2)
PY
            policy=$d/pretrained_model
        else
            policy=$src; extra=(--policy_action_horizon $mode)
        fi
        task=eval/toy_blocks_collection_eval.py; [ $scen != public ] && task=eval/toy_blocks_scenarios_eval.py
        SCENARIO=$scen OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y CUDA_VISIBLE_DEVICES=$1 python scripts/rollout.py \
            --task $task --policy_type lerobot-act --policy_checkpoint_path $policy "${extra[@]}" \
            --eval_rounds $n --seed $seed --device cuda --enable_cameras --headless --video_dir $d/videos < /dev/null > $d/rollout.log 2>&1
        echo "$(date '+%m-%d %H:%M') GPU$1 $name exit=$? 成功/集數=$(episodes $d)"
    done < <(jobs | grep -E "${ONLY:-.}")
}
i=0; for g in ${GPUS:-0 1 3}; do (sleep $i; worker $g) & i=$((i + 7)); done  # 錯開啟動，避免 rollout 紀錄檔撞名
wait; echo ALL_DONE

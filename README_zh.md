# Toy Blocks Collection：資料收集、訓練與驗證

[English README](README.md)

本專案以課程的 repository（[HCIS-lab/physical-ai26-course-project](https://github.com/HCIS-lab/physical-ai26-course-project)）為基礎，原本的 README 保留為 [COURSE_README.md](COURSE_README.md)。課程提供的內容都還在，這份 README 只說明我們針對 **Toy Blocks Collection** 任務做了什麼，以及如何重現實驗。

## 選擇路線

| 我想要… | 請看 |
|---|---|
| 快速確認結果（下載我們訓練好的模型，在模擬器裡跑） | 環境安裝，再看 **Part A** |
| 完整重做：收資料、訓練、驗證、評估 | 環境安裝，再看 **Part B** |

## 兩種 shell

和課程 repository 一樣會用到兩個終端機，都從 repository 根目錄開啟。

| Shell | 開啟方式 | 用途 |
|---|---|---|
| simulator shell | `make launch-sim` | 收資料、評估（凡是要啟動 Isaac Sim 的） |
| general shell | `make launch-gen` | 訓練、合併、驗證 |

輸入 `exit` 離開 shell。下面每個步驟都會標明要用哪一個。

## 環境安裝（只需一次）

需要 Linux 與 NVIDIA RTX 顯卡（需求見 `COURSE_README.md`）。我們用 3 張 RTX 3090 24 GB，約 100 GB 空閒硬碟。

```bash
git clone https://github.com/fangfangirl/toyblocks_select.git && cd toyblocks_select
git submodule update --init          # Isaac Lab
make install-gen                     # general 環境
make install-sim                     # simulator 環境
```

更多說明（Docker、疑難排解）見 `docs/getting_started.md`。

帳號：收資料與訓練都不需要帳號。只有下載我們的資料集或 checkpoint 才需要登入 Hugging Face（`hf auth login`，並在該頁面同意存取條款，因為它們是 gated）。指令裡出現的 `fangfang777` 只是 `datasets/` 底下的資料夾名稱，請保持原樣。

## Part A. 執行我們訓練好的模型（simulator shell）

M3 是我們提交的模型。下載後在公開情境跑 16 集：

```bash
hf download fangfang777/act_M3_nodwell_v3_finetune --local-dir checkpoints/M3
python scripts/rollout.py --task eval/toy_blocks_collection_eval.py --policy_type lerobot-act \
    --policy_checkpoint_path checkpoints/M3 --eval_rounds 16 --seed 42 \
    --device cuda --enable_cameras --headless --video_dir outputs/eval_demo/videos
```

下載的 `config.json` 已經設為 temporal ensemble，不需要再改。影片和 `analysis.csv`（每集一列，記錄成功或失敗）會寫到 `outputs/eval_demo/videos`。

## Part B. 完整重現

### B0. 先設定你的 GPU

收集、訓練、評估的腳本都讀同一個變數 `GPUS`，內容是 GPU 編號清單（用 `nvidia-smi` 查看）。預設是 `"0 1 3"`（我們用的 GPU）。在 Part B 的每個 shell 開始前，先設定一次：

```bash
export GPUS="0"          # 只有一張 GPU
export GPUS="0 1"        # 兩張 GPU；收集每張卡一個 worker，訓練會用到全部
```

如果有 GPU 接螢幕，請留一張給顯示。GPU 數量不同時，收集只是速度不同；訓練是每張 GPU batch size 8，所以總 batch size 是 8 × GPU 數量，結果可能和我們的略有差異。

### B1. 收集資料（simulator shell）

所有設定都寫在兩個腳本裡，每個資料集貼一行指令即可：

```bash
# 約 2085 集：內側每格 12 集，外圈 20 集
scripts/collect_wide_v2.sh

# 約 448 次嘗試：每格 3 集
scripts/collect_nodwell_v3.sh
```

- `GPUS` 裡的每張 GPU 各跑一個背景 worker（見 B0）。
- 指令會立刻返回，worker 在背景繼續跑，每一格收滿後自動停止。需要很多小時（`wide_v2` 要好幾天）。
- 每個 worker 存自己的資料集：`datasets/fangfang777/toyblocks_wide_v2_w0`、`_w1`…
- 查看進度：`grep -a '[balance]' outputs/collect/w*/*.log | tail`。
- 想提早結束，對自己的 `generate.py` 程序送 `kill -INT <pid>`（用 `pgrep -af generate.py` 找）。再執行同一個腳本會從已存的部分接著收。如果同一台機器上有別人也在跑 `generate.py`，不要用 `collect_toyblocks_multi.sh stop`。
- 收集過程是隨機的，重跑會得到相同的設定與覆蓋目標，但不是相同的每一集。要用我們原本的資料，請直接下載資料集（見 Resources）。

### B2. 合併與訓練（general shell）

請照順序執行；M2 和 M3 以 M1 的 checkpoint 為起點。

```bash
# 把 wide_v2 各 worker 的資料集合併成一個
scripts/merge_collected.sh toyblocks_wide_v2

# M1：wide_v2 從零訓練（使用它的 75k 步 checkpoint）
scripts/train_base.sh

# M3：合併 nodwell_v3，排除停頓超過 1 秒的集數（剩 431 集），再用 M1-75k 微調 40k 步
SKIP_WAIT=1 SKIP_FULL_CHECK=1 scripts/finetune_after_collect.sh

# M2（對照組）：同樣的微調，但用 wide_v2
NAME=toyblocks_wide_v2 SRC=toyblocks_wide_v2 RUN=outputs/train/act_wide_ft75k_ctrl scripts/finetune_after_collect.sh

# M4：nodwell_v3 從零訓練，115k 步
scripts/train_scratch.sh
```

| 模型 | 內容 | 輸出資料夾 | 學習率 |
|---|---|---|---|
| M1 | `wide_v2` 從零訓練，270k 步（使用 75k） | `outputs/train/act_wide_v2_base` | 2e-5 |
| M2 | M1-75k 在 `wide_v2` 上再訓練 40k 步 | `outputs/train/act_wide_ft75k_ctrl` | 1e-5 |
| M3 | M1-75k 在 `nodwell_v3` 上微調 40k 步 | `outputs/train/act_nodwell_ft75k` | 1e-5 |
| M4 | `nodwell_v3` 從零訓練，115k 步 | `outputs/train/act_nodwell_scratch` | 2e-5 |

共同設定：每張 GPU batch size 8、共 3 張 GPU，seed 42，不做影像增強，KL 權重 10，chunk size 100。紀錄檔寫在每個訓練資料夾旁（`<run>.log`）。M3 和 M4 訓練用的 431 集列在 `train_data/act_nodwell_ft75k.episodes`。

M3 的腳本在品質檢查時，如果剩下的集數少於 300 就會停下來。收得比較少的話，請調低下限，例如 `MIN_EPS=100 scripts/finetune_after_collect.sh`。合併支援任意數量的 worker：`scripts/merge_collected.sh` 與 `finetune_after_collect.sh` 會自動找出所有存在的 `<名稱>_w0`、`_w1`…（我們測過 1 個和 3 個 worker）。如果你自己收了 `nodwell_v3`，M3 的腳本會自己挑集數（排除停頓過長的），所以集數可能不是 431。`train_scratch.sh`（M4）讀的是 M3 訓練時寫出的集數清單（`outputs/train/act_nodwell_ft75k.episodes`），所以請先跑 M3；沒有這個檔案時會用全部集數訓練。要用我們下載的 `nodwell_v3` 重現完全相同的 M4，請先複製我們的清單：`cp train_data/act_nodwell_ft75k.episodes outputs/train/`。

### B3. 用課程工具驗證資料（general shell）

```bash
uv run python scripts/store.py ingest --dataset datasets/fangfang777/toyblocks_wide_v2
uv run python scripts/store.py verify --store stores/toyblocks_wide_v2 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl
```

對 `toyblocks_nodwell_v3` 重複一次。`verify` 會針對每個需求檔列出已覆蓋的格數。我們的兩個需求：
- 位置 x 3.21–3.60 m、y 0.64–1.05 m，切成 12 × 12 格，每格至少 3 集；
- 光線強度 2500–8000、色溫 3000–6500 K，切成 5 × 5 格，每格至少 5 集。

要比較覆蓋範圍內外的 rollout 成功率，使用 B4 產生的 rollout 紀錄：

```bash
uv run python scripts/store.py compare --store stores/toyblocks_wide_v2 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl --rollout-log <rollout log>
```

### B4. 評估（simulator shell）

`scripts/eval_suite.sh` 會跑報告裡所有的評估（四個模型、seed 42–45、我們自訂的情境、不同推論方式），並自動設定 temporal ensemble。結果寫到 `outputs/eval/<model>_<step>__<scenario>__<mode>__seed<seed>/videos/analysis.csv`。

手動跑單一模型：使用 Part A 的指令，換成你自己的 checkpoint 資料夾（`outputs/train/<run>/checkpoints/<step>/pretrained_model`）。執行前，把該資料夾的 `config.json` 改成 `"n_action_steps": 1` 與 `"temporal_ensemble_coeff": 0.01`。

**我們自訂的情境。** 除了課程的公開情境，`eval/toy_blocks_scenarios_eval.py` 另外定義了 20 個情境。用 `SCENARIO=<名稱>` 選擇，並把任務檔換掉：

```bash
SCENARIO=full_space python scripts/rollout.py --task eval/toy_blocks_scenarios_eval.py --policy_type lerobot-act \
    --policy_checkpoint_path checkpoints/M3 --eval_rounds 16 --seed 42 \
    --device cuda --enable_cameras --headless --video_dir outputs/eval_demo/full_space
```

| 類別 | 名稱 | 改變的條件（其餘與公開情境相同） |
|---|---|---|
| 位置 | `wide_pos`、`full_space`、`pos_out` | 積木擺在更大的範圍：±12 cm、整個訓練範圍、±17 cm |
| 光線（訓練範圍內） | `ct_3000`、`ct_6500` | 色溫固定在 3000 K 或 6500 K |
| 光線（訓練範圍外） | `dark_ood`、`bright_ood`、`ct_warm_ood`、`ct_cool_ood`、`ext_dark`、`ext_bright`、`ct_1500`、`ct_15000`、`color_light` | 更暗或更亮的光線、極端色溫、彩色光 |
| 方向 | `yaw_big`、`yaw_ext` | 積木最多旋轉 0.5 rad 或 1.5 rad |
| 間距 | `near_8_10`、`far_10` | 積木最近距離 8–10 cm，或至少 10 cm |
| 綜合 | `hard_combo` | 大範圍位置、暗光、暖色溫同時出現 |

精確的範圍見該檔案開頭的 `SCENARIOS` 表。

## 我們的程式在哪裡

| 主題 | 檔案 |
|---|---|
| 腳本示範器（state machine） | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` |
| 收集範圍、間距、成功判定 | `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`、`.../utils/domain_randomization.py` |
| 均衡取樣（12 × 12 格） | `packages/simulator/src/simulator/utils/balanced_sampling.py`（測試：`tests/test_balanced_sampling.py`） |
| 收集腳本 | `scripts/datagen/generate.py`、`collect_toyblocks.sh`、`collect_toyblocks_multi.sh` |
| 訓練 | `scripts/train_base.sh`（M1）、`scripts/finetune_after_collect.sh`（M2、M3）、`scripts/train_scratch.sh`（M4） |
| 資料驗證 | `my_specs/`（我們的兩個需求檔）、課程工具 `scripts/store.py` |
| 評估 | `scripts/rollout.py`、`scripts/rollout_analysis.py`、`eval/toy_blocks_scenarios_eval.py`、`scripts/eval_suite.sh` |

## Resources

所有 repository 都在 Hugging Face 的 `fangfang777` 底下，且為 gated：下載前請先登入（`hf auth login`），並在 repository 頁面同意存取條款。

資料集：
- [`toyblocks_wide_v2`](https://huggingface.co/datasets/fangfang777/toyblocks_wide_v2)
- [`toyblocks_nodwell_v3`](https://huggingface.co/datasets/fangfang777/toyblocks_nodwell_v3)

Checkpoint（ACT；`config.json` 已設為 temporal ensemble）：

| 模型 | Repository |
|---|---|
| M1 | [`act_M1_wide_v2_scratch_75k`](https://huggingface.co/fangfang777/act_M1_wide_v2_scratch_75k) |
| M2 | [`act_M2_wide_v2_finetune_control`](https://huggingface.co/fangfang777/act_M2_wide_v2_finetune_control) |
| M3（提交版本） | [`act_M3_nodwell_v3_finetune`](https://huggingface.co/fangfang777/act_M3_nodwell_v3_finetune) |
| M4 | [`act_M4_nodwell_v3_scratch`](https://huggingface.co/fangfang777/act_M4_nodwell_v3_scratch) |

## 備註

指令是依照我們實際跑過的腳本寫的；repository 之後做過整理，指令沒有在全新的機器上重新執行過。部分腳本內的註解是中文。

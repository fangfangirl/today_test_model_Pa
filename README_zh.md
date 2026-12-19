# Toy Blocks Collection：資料收集、訓練與驗證

[English README](README.md)

本專案以課程的 repository（[HCIS-lab/physical-ai26-course-project](https://github.com/HCIS-lab/physical-ai26-course-project)）為基礎。

這份 README 重現我們最新的模型 **M5**（從零訓練的 ACT）與它的資料集 **`nodwell_v4`**：收集資料、訓練、驗證資料、評估。較早的模型 M1–M4 與它們的資料集只提供下載（見[較早的模型](#較早的模型m1m4只提供下載)）。

## 選擇路線

| 我想要… | 請看 |
|---|---|
| 快速確認結果（下載 M5，在模擬器裡跑） | 環境安裝，再看 **Part A** |
| 完整重做 M5：收集 `nodwell_v4`、訓練、驗證資料、評估 | 環境安裝，再看 **Part B** |
| 使用較早的模型 M1–M4 或它們的資料集 | [較早的模型](#較早的模型m1m4只提供下載) |

## 兩種 shell

和課程 repository 一樣會用到兩個終端機，都從 repository 根目錄開啟。

| Shell | 開啟方式 | 用途 |
|---|---|---|
| simulator shell | `make launch-sim` | 收資料、評估（凡是要啟動 Isaac Sim 的） |
| general shell | `make launch-gen` | 訓練、合併、驗證 |

輸入 `exit` 離開 shell。下面每個步驟都會標明要用哪一個。

## 環境安裝（只需一次）

實驗運行於 Linux 環境，使用兩張 NVIDIA RTX 3090 24 GB 顯卡。

安裝前請先確認下列工具都可用，否則後續指令都無法運行：

```bash
uv --version
make --version
ffmpeg -version
nvidia-smi
```

接著執行：

```bash
git clone https://github.com/fangfangirl/toyblocks_select.git && cd toyblocks_select
git submodule update --init          # Isaac Lab
make install-gen                     # general 環境
make install-sim                     # simulator 環境
```

安裝完成後，從 repository 根目錄開啟需要的環境（每個指令都會啟動一個已啟用該環境的新 shell，輸入 `exit` 離開）：

```bash
make launch-gen                      # general shell：訓練、合併、驗證
make launch-sim                      # simulator shell：收資料、評估
```

更多說明（Docker、疑難排解）見 `docs/getting_started.md`。

## Part A. 執行 M5 checkpoint（simulator shell）

下載 M5，在官方公開情境跑 20 集。

```bash
hf download jimmy0214/act_nodwell_v4_scratch_72000_bs16x2 --include "checkpoints/072000/pretrained_model/*" --local-dir checkpoints/M5
OUT=outputs/eval_m5_downloaded SCENARIOS=public scripts/eval_m5.sh checkpoints/M5/checkpoints/072000/pretrained_model
```

## Part B. 重現 M5 與 `nodwell_v4` 資料集

### B0. 設定 GPU

收集、訓練、評估的腳本都讀變數 `GPUS`（評估用 `GPU`），內容是 GPU 編號清單（用 `nvidia-smi` 查看）。收集與訓練預設為 `"0 1"`，評估預設為 `0`。在 Part B 的每個 shell 先設定一次：

```bash
export GPUS="0"          # 1 張 GPU
export GPUS="0 1"        # 2 張 GPU；收集每張各跑一個 worker，訓練用全部
```

GPU 數量不同時，收集只影響速度。訓練每張 GPU 的 batch size 是 16，所以總 batch size 是 16 x GPU 張數（M5 為 32），結果會略有差異。

### B1. 收集資料（simulator shell）

```bash
scripts/collect_nodwell_v4.sh
```

這是 `nodwell_v4`：809 集、2,309,227 幀、60 fps。所有設定都寫在腳本裡：

- 腳本示範器依序撿取綠、藍、紅三個積木並放進收納盒；只有短暫的懸停，沒有抓取前的長時間停頓（`TOYBLOCKS_NODWELL=1`）。
- 積木起始位置：x 3.21–3.60 m、y 0.64–1.05 m，切成 12 × 12 格，由均衡取樣器補到內側每格 5 集、外圈每格 7 集；最近兩個積木起始時至少相距 6 cm（根座標）。光線（強度 2500–8000、色溫 3000–6500 K）每集隨機抽取。
- `GPUS` 裡的每張 GPU 各跑一個背景 worker（見 B0）。指令會立刻返回，worker 在背景繼續跑，每一格收滿後自動停止。2 張 GPU 約需 24 小時。
- 每個 worker 存自己的資料集：`datasets/toyblocks_nodwell_v4_w0`、`_w1`…
- 收集過程是隨機的，重跑會得到相同的設定與覆蓋目標，但不是相同的每一集。要用相同的資料，請直接下載資料集（見下）。

**或者下載我們的資料集**（跳過 B2 的合併）。腳本從 `datasets/toyblocks_nodwell_v4` 讀取資料集：

```bash
hf download --repo-type dataset jimmy0214/toyblocks_nodwell_v4 --local-dir datasets/toyblocks_nodwell_v4
```

### B2. 合併與訓練 M5（general shell）

```bash
# 把各 worker 的資料集合併成一個（如果你是下載資料集，請跳過這一步）
scripts/merge_collected.sh toyblocks_nodwell_v4

# M5：在 nodwell_v4 上從零訓練 ACT，72,000 步
scripts/train_act_v4.sh
```

| 項目 | 內容 |
|---|---|
| 模型 | ACT（LeRobot `act`），ImageNet 預訓練 ResNet18 backbone，其餘從零訓練；訓練時預測 100 步、執行 100 步（`chunk_size=100`、`n_action_steps=100`），KL 權重 10 |
| 學習率 | 2e-5（backbone 2e-5） |
| Batch size | 2 張 GPU、每張 16（共 32） |
| 步數 | 72,000（約 1 epoch），每 6,000 步存一個 checkpoint；2 張 RTX 3090 約 7.5 小時 |
| 其他 | seed 42，不做影像增強 |
| 輸出資料夾 | `outputs/train/act_nodwell_v4_scratch_72000_bs16x2`；最終 checkpoint 是 `checkpoints/072000` |

訓練結束後，腳本會把每個已存 checkpoint 的 `config.json` 改成 temporal ensemble（`n_action_steps=1`、`temporal_ensemble_coeff=0.01`），B4 就是用這個設定評估 M5；`train_config.json` 仍記錄訓練時的設定。資料集資料夾不存在時腳本會停下來（並告訴你要收集或下載），輸出資料夾已存在時也會停下來。可以用 `STEPS` 與 `BATCH` 覆蓋做快速測試，例如 `STEPS=200 scripts/train_act_v4.sh`（之後請換一個新的輸出資料夾）。

### B3. 用課程工具驗證資料（general shell）

```bash
uv run python scripts/store.py ingest --dataset datasets/toyblocks_nodwell_v4
uv run python scripts/store.py verify --store stores/toyblocks_nodwell_v4 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl
```

`verify` 會對每個需求檔印出涵蓋了多少格。我們的兩個需求：
- 位置 x 3.21–3.60 m、y 0.64–1.05 m，切成 12 × 12 格，三個積木各自每格至少 3 集；
- 光線強度 2500–8000、色溫 3000–6500 K，切成 5 × 5 格，每格至少 5 集。

我們的 `nodwell_v4` 結果：綠、藍、紅三個積木都是 `covered 144/144 cells (>= 3 each)`，光線是 `covered 25/25 cells (>= 5 each)`，兩個需求都是 `RESULT: coverage spec met`。會出現兩個警告：第 80 集（藍色積木）與第 756 集（綠色積木）的起始位置剛好在需求範圍外（差不到 0.1 mm 與約 3 mm），這兩個位置不計入，但每一格仍然都被涵蓋。

要比較涵蓋範圍內外的 rollout 成功率，使用 B4 產生的 rollout 紀錄（`scripts/rollout.py` 會寫 `outputs/rollout/<timestamp>.jsonl`）：

```bash
uv run python scripts/store.py compare --store stores/toyblocks_nodwell_v4 \
    --spec my_specs/pose_12x12_min3.ttl my_specs/lighting_5x5_min5.ttl --rollout-log <rollout log>
```

對 B4 中 48 集的 `full_space`，結果是 48 次都在兩個軸的涵蓋範圍內。

### B4. 評估 M5（simulator shell）

```bash
scripts/eval_m5.sh
```

腳本用 temporal ensemble 評估最終 checkpoint（`checkpoints/072000`；checkpoint 的 `config.json` 必須是 `"n_action_steps": 1`、`"temporal_ensemble_coeff": 0.01`，M5 與 `train_act_v4.sh` 存下的 checkpoint 都是，否則腳本會停止）：在同一張 GPU（預設 `GPU=0`）上依序跑官方公開情境與 20 個我們自訂的情境，全部 seed 42。每個情境的影片、`analysis.csv` 與紀錄寫到 `outputs/eval_m5/<情境名>`，表格寫到 `outputs/eval_m5/RESULT.md`。48 集的情境每個在一張 GPU 上約 2 小時。再次執行時，已完成的情境會被跳過。

可用的選項（環境變數）：`SCENARIOS="public full_space"` 只跑指定的情境（表格改寫到 `RESULT_partial.md`）、`ROUNDS=5` 把每個情境的集數都改成 5 集做快速檢查、`OUT=<資料夾>` 更換輸出資料夾（評估不同的 checkpoint 時請換新資料夾，否則會沿用舊 checkpoint 已完成的結果）。

要評估其他 checkpoint（例如 Part A 下載的 M5），請把含有 `config.json` 的資料夾當作第一個參數，並換一個新的 `OUT` 資料夾。以下是每個情境只跑 2 集的快速檢查：

```bash
ROUNDS=2 OUT=outputs/eval_m5_downloaded scripts/eval_m5.sh checkpoints/M5/checkpoints/072000/pretrained_model
```

**我們自訂的情境。** `eval/toy_blocks_scenarios_eval.py` 定義了 21 個情境：公開情境 `public` 與 20 個我們自訂的。用 `SCENARIO=<名稱>` 選擇並換掉任務檔；`scripts/eval_m5.sh` 會自動處理：

| 類別 | 名稱 | 改變的條件（其餘與公開情境相同） |
|---|---|---|
| 位置 | `wide_pos`、`full_space`、`pos_out` | 積木擺在更大的範圍：±12 cm、整個訓練範圍、±17 cm |
| 光線（訓練範圍內） | `ct_3000`、`ct_6500` | 色溫固定在 3000 K 或 6500 K |
| 光線（訓練範圍外） | `dark_ood`、`bright_ood`、`ct_warm_ood`、`ct_cool_ood`、`ext_dark`、`ext_bright`、`ct_1500`、`ct_15000`、`color_light` | 更暗或更亮的光線、極端色溫、彩色光 |
| 方向 | `yaw_big`、`yaw_ext` | 積木最多旋轉 0.5 rad 或 1.5 rad |
| 間距 | `near_6_8`、`near_8_10`、`far_10` | 積木最近距離 6–8 cm、8–10 cm，或至少 10 cm |
| 綜合 | `hard_combo` | 大範圍位置、暗光、暖色溫同時出現 |

精確的範圍見該檔案開頭的 `SCENARIOS` 表。`near_6_8` 與 `near_8_10` 會重複抽積木位置（每次亂數不同），直到積木間最近的距離落在該區間。

**M5 結果**（temporal ensemble，checkpoint 072000，seed 42）。

| 情境 | 集數 | 成功 |
|---|---|---|
| `public`（官方） | 20 | 20 |
| `near_6_8` | 48 | 48 |
| `full_space` | 48 | 47 |
| `ext_dark` | 48 | 46 |
| `wide_pos` | 48 | 39 |
| `hard_combo` | 48 | 39 |
| `pos_out` | 48 | 32 |
| `near_8_10`、`far_10` | 各 20 | 各 20 |
| `yaw_big` | 20 | 19 |
| `yaw_ext` | 20 | 5 |
| `ct_3000`、`ct_6500`、`ct_warm_ood`、`ct_cool_ood`、`ct_1500`、`ct_15000`、`dark_ood`、`bright_ood`、`ext_bright`、`color_light` | 各 20 | 各 20 |

大範圍位置的情境中，幾乎所有失敗都是最後才拿的紅色積木。

## 我們的程式在哪裡

| 主題 | 檔案 |
|---|---|
| 腳本示範器（state machine） | `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` |
| 收集範圍、間距、成功判定 | `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py`、`.../utils/domain_randomization.py` |
| 均衡取樣（12 × 12 格） | `packages/simulator/src/simulator/utils/balanced_sampling.py`（測試：`tests/test_balanced_sampling.py`） |
| 收集腳本 | `scripts/collect_nodwell_v4.sh`、`scripts/datagen/generate.py`、`collect_toyblocks.sh`、`collect_toyblocks_multi.sh`、`scripts/merge_collected.sh` |
| 訓練（M5） | `scripts/train_act_v4.sh` |
| 資料驗證 | `my_specs/`（我們的兩個需求檔）、課程工具 `scripts/store.py` |
| 評估 | `scripts/eval_m5.sh`、`scripts/rollout.py`、`scripts/rollout_analysis.py`、`eval/toy_blocks_scenarios_eval.py` |

## Resources

M5 與 `nodwell_v4` 在 Hugging Face 的 `jimmy0214` 底下：

- 資料集：[`toyblocks_nodwell_v4`](https://huggingface.co/datasets/jimmy0214/toyblocks_nodwell_v4)（809 集）
- Checkpoint：[`act_nodwell_v4_scratch_72000_bs16x2`](https://huggingface.co/jimmy0214/act_nodwell_v4_scratch_72000_bs16x2)（M5；`config.json` 已設為 temporal ensemble）

## 較早的模型（M1–M4，只提供下載）

M1–M4 與它們的資料集只提供下載，這份 README 不重現它們。它們的資料是在我們修改收集程式之前收的（撿取順序藍、紅、綠，積木最近間距 10 cm；現在的程式是綠、藍、紅與 6 cm），所以用現在的程式重新收集會得到不同的資料。這些 repository 在 Hugging Face 的 `fangfang777` 底下。

資料集：
- [`toyblocks_wide_v2`](https://huggingface.co/datasets/fangfang777/toyblocks_wide_v2)
- [`toyblocks_nodwell_v3`](https://huggingface.co/datasets/fangfang777/toyblocks_nodwell_v3)

Checkpoint：

| 模型 | 內容 | Repository |
|---|---|---|
| M1 | `wide_v2` 從零訓練，75k 步 | [`act_M1_wide_v2_scratch_75k`](https://huggingface.co/fangfang777/act_M1_wide_v2_scratch_75k) |
| M2 | M1 在 `wide_v2` 上再訓練 40k 步（對照組） | [`act_M2_wide_v2_finetune_control`](https://huggingface.co/fangfang777/act_M2_wide_v2_finetune_control) |
| M3 | M1 在 `nodwell_v3` 上微調 40k 步 | [`act_M3_nodwell_v3_finetune`](https://huggingface.co/fangfang777/act_M3_nodwell_v3_finetune) |
| M4 | `nodwell_v3` 從零訓練，115k 步 | [`act_M4_nodwell_v3_scratch`](https://huggingface.co/fangfang777/act_M4_nodwell_v3_scratch) |

要在模擬器裡跑其中一個，下載後用和 Part A 的 M5 相同的指令。

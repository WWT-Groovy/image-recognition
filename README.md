# image-recognition

影像辨識專案。

## 資料夾結構

```
.
├── configs/            # 超參數設定（YAML）
├── data/               # 只放說明與小型範例，完整資料集不進版控
│   └── samples/
├── notebooks/          # 實驗用 Jupyter Notebook
├── src/
│   └── image_recognition/
│       ├── model/      # 模型定義
│       ├── training/   # 訓練程式
│       └── inference/  # 推論程式
└── requirements.txt
```

## 環境安裝

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 任務：6 類缺陷分類

資料來源是 MVTec AD 2，要把影像分成 6 類：`good`、`異物`、`水量異常`、`瓶身破損`、`瓶蓋未蓋`、`QR碼異常`。

資料放在 `data/train/`，結構與 `train.zip` 相同（`good/` 和 `bad/<缺陷類別>/`），中文資料夾名稱若被解壓成 `#U7570#U7269` 會自動轉回來。

```bash
pip install -e .

# 1. 檢查資料：每類張數、原圖組數、多標籤圖片
python scripts/check_dataset.py data/train

# 2. 交叉驗證（依原圖編號分組，同一物件的不同光線照片不會同時出現在訓練和驗證）
python -m image_recognition.training.train cv --method finetune       # 全模型微調
python -m image_recognition.training.train cv --method linear_probe   # 凍結骨幹＋邏輯迴歸（少樣本）

# 3. 用全部資料訓練最終模型
python -m image_recognition.training.train fit --method finetune

# 4. 把測試集分成 6 類（CSV ＋ 依預測複製到 6 個資料夾）
python -m image_recognition.inference.predict --input data/test --sort-into outputs/sorted
```

### 少樣本（N-way K-shot）實驗

```bash
# 1. 產生資料：每類抽 K 個不同物件各 1 張當 support，其餘物件當 query；3 個種子重複抽
#    （也可以直接把 3shot_seed0.zip ~ 3shot_seed2.zip 解壓到 data/fewshot/）
python scripts/make_fewshot_split.py --data-dir data/train --out data/fewshot --k 3 --seeds 0 1 2 --copy-query

# 2. support 訓練、query 評估，3 個種子自動算平均 ± 標準差
python -m image_recognition.training.fewshot_eval --root data/fewshot --k 3 \
    --backbones resnet18 resnet50 --methods prototype linear_probe finetune

# 3. 把沒有標籤的 TEST 分成 6 類（3 個種子的模型機率平均）
python -m image_recognition.inference.predict --input data/test --sort-into outputs/sorted \
    --checkpoint outputs/fewshot/resnet18_finetune/3shot_seed0/model.pt \
                 outputs/fewshot/resnet18_finetune/3shot_seed1/model.pt \
                 outputs/fewshot/resnet18_finetune/3shot_seed2/model.pt
```

方法：

| 方法 | 做法 | 速度 |
|---|---|---|
| `prototype` | 預訓練特徵，每類 support 的平均當原型，看離哪個原型最近（Prototypical Network 的做法） | 不用訓練，最快 |
| `linear_probe` | 凍結預訓練骨幹，只訓練邏輯迴歸 | 很快 |
| `finetune` | 全模型微調（BCE 多標籤 ＋ 類別權重 ＋ 線上增強），設定在 `configs/fewshot.yaml`；`--sampler balanced` 改用平衡取樣 | 需要 GPU 比較實際 |
| `patchcore` | 只用良品建記憶庫找異常位置（熱圖），再用「異常區塊長什麼樣、在哪裡」以多原型分缺陷種類 | 不用訓練網路，CPU 也跑得動 |

PatchCore 熱圖總覽：

```bash
python scripts/show_heatmaps.py --checkpoint outputs/fscil/wide_resnet50_2_patchcore/3shot_seed0/model.pt \
    --input data/fscil/3shot_seed0/query --out outputs/heatmaps.png
```

目前資料「水量異常」只有 6 個物件，K 最大只能設 5（每類至少留 1 個物件給 query）。

#### FSCIL 式切分（建議）

good、異物資料多，當基礎類別用全部的圖；水量異常、瓶身破損、瓶蓋未蓋、QR碼異常 才用 3-shot。
基礎類別依物件保留 30% 當 query，其餘物件的所有圖都進 support。

```bash
python scripts/make_fewshot_split.py --out data/fscil --k 3 --seeds 0 1 2 \
    --base-classes good 異物 --base-query-ratio 0.3 --copy-query
python -m image_recognition.training.fewshot_eval --root data/fscil --config configs/fscil.yaml \
    --k 3 --backbones resnet18 resnet50 --methods prototype linear_probe finetune --out outputs/fscil
```

#### 結合 finetune 與 PatchCore（每類用最適合的方法）

QR碼異常、瓶身破損交給 PatchCore，其他類別交給 finetune；再加上「空管規則」（找不到液面線 → 水量異常）。

```bash
# 評估（需要先用 fewshot_eval 跑過 finetune 和 patchcore，結果在 outputs/fscil）
python scripts/combine_methods.py --root data/fscil --runs outputs/fscil --empty-tube-rule

# 分類 TEST（* 會自動展開，3 個種子的模型平均）
python -m image_recognition.inference.predict --input data/test --sort-into outputs/sorted \
    --finetune "outputs/fscil/resnet18_finetune/3shot_seed*/model.pt" \
    --patchcore "outputs/fscil/wide_resnet50_2_patchcore/3shot_seed*/model.pt" --empty-tube-rule
```

### 最終模型（目前最好的做法）

整份 train 依「同一支管子」分組做 3 折驗證（`scripts/cv_combined.py`）比較後，最好的是
**finetune ＋ 合成瓶身破損 ＋ 空管規則**（Macro-F1 0.67 → 0.78，瓶身破損召回 0.22 → 0.83）。
有了全部的少數類別照片後，再和 PatchCore 結合反而變差，所以這一版不用 PatchCore。

注意：在人工標註的正式 TEST（366 張）上，這一版準確率 0.839，和舊版（finetune＋PatchCore＋空管規則）的 0.847 差不多，
但正式 TEST 的 7 張瓶身破損一張都沒抓到（舊版 5/7），合成破損在 train 上有效、在 TEST 上沒有轉移過去。

```bash
# 訓練（約 40 分鐘 CPU；有 GPU 會快很多）→ outputs/final/model.pt
python -m image_recognition.training.train fit --config configs/final.yaml

# 分類 TEST
python -m image_recognition.inference.predict --input data/test --sort-into outputs/sorted \
    --finetune outputs/final/model.pt --empty-tube-rule
```

### 在 VS Code（Windows）本機執行

```powershell
git clone https://github.com/WWT-Groovy/image-recognition.git
cd image-recognition
python -m venv .venv
.venv\Scripts\activate
# 有 NVIDIA 顯示卡：先照 https://pytorch.org/get-started/locally/ 的指令裝 GPU 版 torch，再執行下一行
pip install -r requirements.txt
pip install -e .
```

VS Code 右下角選擇 `.venv` 的 Python 直譯器，之後的指令都在 VS Code 的終端機執行。

設計重點：

- **依原圖分組切分**：MVTec AD 2 同一個編號會有 `regular`、`overexposed`、`shift_1` 等多張照片，是同一個物件。隨機切分會讓驗證分數偏高。
- **多標籤**：有 3 張圖同時屬於「瓶蓋未蓋」和「QR碼異常」，所以訓練用 sigmoid ＋ BCE，每類各自判斷；最後輸出機率最高的一類。
- **類別不平衡**：BCE 的 `pos_weight` 依各類張數自動計算（設上限避免爆掉），增強只在訓練時線上做。
- 交叉驗證報告會列出每一類的召回率、不良品漏檢率、良品誤殺率與混淆矩陣。

## 大檔案（資料集與模型權重）

資料集與模型權重**不要直接 commit**，`.gitignore` 已排除 `data/` 內容及常見的權重檔（`.pt`、`.pth`、`.ckpt`、`.onnx`、`.h5` 等）。

請改放在：

- Google Drive、Hugging Face（Datasets / Model Hub）或其他雲端儲存空間
- 或使用 [Git LFS](https://git-lfs.com/)

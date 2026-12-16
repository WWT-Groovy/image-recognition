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

### 少樣本（N-way K-shot）資料集

```bash
# 每類抽 K 個不同物件各 1 張當 support，其餘物件當 query；用 3 個種子重複抽
python scripts/make_fewshot_split.py --data-dir data/train --out data/fewshot --k 1 3 5 --seeds 0 1 2 --copy-query

# 用某一組 support 訓練（結構和原始訓練集相同）
python -m image_recognition.training.train fit --data-dir data/fewshot/5shot_seed0/support
```

目前資料「水量異常」只有 6 個物件，K 最大只能設 5（每類至少留 1 個物件給 query）。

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

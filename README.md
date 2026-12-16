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

## 大檔案（資料集與模型權重）

資料集與模型權重**不要直接 commit**，`.gitignore` 已排除 `data/` 內容及常見的權重檔（`.pt`、`.pth`、`.ckpt`、`.onnx`、`.h5` 等）。

請改放在：

- Google Drive、Hugging Face（Datasets / Model Hub）或其他雲端儲存空間
- 或使用 [Git LFS](https://git-lfs.com/)

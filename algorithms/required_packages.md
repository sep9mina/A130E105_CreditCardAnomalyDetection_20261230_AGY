# 專案執行所需 Python 套件清單

本清單整理 [algorithms/](README.md) 中所有演算法範例程式碼，以及本專案後續建模、網站、API 與報告製作所需的 Python 套件。

## 1. 核心資料處理與建模套件（演算法程式必備）

| 套件名稱 (`pip`) | 匯入名稱 (`import`) | 用途說明 | 對應檔案 |
| --- | --- | --- | --- |
| `numpy` | `numpy` | 數值運算與陣列處理（`scikit-learn` / `xgboost` 等底層相依） | 全部 |
| `pandas` | `pandas` | 讀取 `creditcard.csv`、資料整理與表格操作 | `01`–`15` |
| `scipy` | `scipy` | 科學計算與稀疏矩陣支援 | `scikit-learn` / `umap-learn` / GBDT |
| `scikit-learn` | `sklearn` | 切分、標準化、Pipeline、評估指標，以及 8 種基本/集成模型與 PCA、t-SNE | `01`–`08`, `11`–`15` |
| `imbalanced-learn` | `imblearn` | `SMOTE`、`ADASYN` 重採樣與 `imblearn.pipeline.Pipeline` | `11_smote.md`, `12_adasyn.md` |
| `xgboost` | `xgboost` | `XGBClassifier` 極端梯度提升樹 | `09_xgboost.md`, `13_pca.md`, `15_umap.md` |
| `lightgbm` | `lightgbm` | `LGBMClassifier` 輕量梯度提升機 | `10_lightgbm.md` |
| `umap-learn` | `umap` | `UMAP` 非線性降維（支援 `.transform()`） | `15_umap.md` |
| `matplotlib` | `matplotlib` | 繪製 t-SNE 散佈圖與模型評估圖表 | `14_tsne.md` |
| `seaborn` | `seaborn` | 進階統計視覺化（混淆矩陣、比較圖等） | 評估視覺化 |
| `joblib` | `joblib` | 模型與管線序列化儲存 / 載入 | 建模部署 |

## 2. 網站、API 與報告製作套件（後續任務使用）

| 套件名稱 (`pip`) | 匯入名稱 (`import`) | 用途說明 |
| --- | --- | --- |
| `gradio` | `gradio` | 建立異常偵測互動式網頁介面 |
| `fastapi` | `fastapi` | 建立異常偵測 REST API 服務 |
| `uvicorn` | `uvicorn` | 啟動 FastAPI 的 ASGI 伺服器 |
| `pydantic` | `pydantic` | API 輸入/輸出資料驗證 |
| `python-pptx` | `pptx` | 產生專案成果簡報（PPT） |
| `python-docx` | `docx` | 產生專案說明報告（Word） |
| `pillow` | `PIL` | 圖片處理與嵌入簡報/報告 |

## 安裝指令（僅安裝缺少套件時使用）

```bash
# 完整安裝（若在全新環境）
pip install numpy pandas scipy scikit-learn imbalanced-learn xgboost lightgbm umap-learn matplotlib seaborn joblib

# 僅安裝本機本次缺少的套件（避免重複安裝既有套件）
pip install xgboost lightgbm
```

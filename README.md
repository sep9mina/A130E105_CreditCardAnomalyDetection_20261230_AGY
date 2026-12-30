# 信用卡交易異常偵測專案（A130E105）

本專案使用 `creditcard.csv`（284,807 筆交易、盜刷率 0.1727%）建構信用卡異常偵測模型，涵蓋 **10 種基本分類演算法**（含 4 種 Ensemble Learning）、**SMOTE / ADASYN 過採樣**（共 30 組模型實驗）、**PCA / t-SNE / UMAP 降維比較**，並提供 **Gradio 互動網站**、**FastAPI REST API** 與自動化產出之 **PPTX / DOCX 專案報告**。

> 注意：因 `creditcard.csv` 檔案達 143.8 MB，已透過 `.gitignore` 排除，請自行將資料集放置於專案根目錄後再執行訓練腳本。

## 最佳實驗結果（測試集 56,962 筆，無資料洩漏）

| 指標 | MLP (Original)（第 1 名） | XGBoost (Original)（第 2 名） | Random Forest (SMOTE)（第 3 名） |
| --- | ---: | ---: | ---: |
| **PR-AUC** | **0.8713** | 0.8647 | 0.8544 |
| **F1-Score** | **0.8497** | 0.7190 | 0.7523 |
| **Recall** | 0.8367 | **0.8878** | 0.8367 |
| **Precision** | **0.8632** | 0.6042 | 0.6833 |
| **ROC-AUC** | **0.9799** | 0.9791 | 0.9731 |

## 目錄結構

- `algorithms/`：10 種分類演算法、SMOTE、ADASYN、PCA、t-SNE、UMAP 說明與範例程式（共 15 份＋索引＋套件清單）
- `results/`：30 組結果 CSV、降維比較 CSV、5 張 PNG 圖表、`experiment_summary.md`、最佳模型 `best_model.joblib`、`scaler.joblib` 與測試範例快取
- `run_experiments.py`：完整防洩漏訓練、評估、存檔與繪圖腳本
- `app_gradio.py`：5 分頁互動網站（`http://127.0.0.1:7860`）
- `app_api.py`：REST API 服務（`http://127.0.0.1:8000`，含 `/docs`）
- `generate_reports.py`：自動生成 40 頁 4:3 PPTX 與完整 Word 報告
- `A130E105_CreditCardAnomalyDetection_20261230_AGY.pptx`：成果簡報（40 頁）
- `A130E105_CreditCardAnomalyDetection_20261230_AGY.docx`：完整專案說明報告

## 快速啟動

```bash
# 安裝套件（若為全新環境）
pip install numpy pandas scipy scikit-learn imbalanced-learn xgboost lightgbm umap-learn matplotlib seaborn joblib gradio fastapi uvicorn pydantic python-pptx python-docx pillow

# 重新執行實驗（需先放置 creditcard.csv）
python run_experiments.py

# 啟動 FastAPI 服務
python -m uvicorn app_api:app --host 127.0.0.1 --port 8000

# 啟動 Gradio 網站
python app_gradio.py

# 重新產生 PPTX 與 DOCX 報告
python generate_reports.py
```

## 視覺化預覽

![30 組模型效能比較](results/comparison_30_models.png)
![降維前後效能比較](results/comparison_dr_models.png)

# 本機 Python 環境與套件檢查報告

- **檢查日期**：2026-12-30
- **Python 路徑**：`C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\python.exe`
- **Python 版本**：`3.10.6`
- **pip 版本**：`22.2.1`
- **參考清單**：[algorithms/required_packages.md](algorithms/required_packages.md)

## 1. 核心建模與演算法套件檢查結果

| 套件名稱 (`pip`) | 匯入名稱 | 安裝前狀態 | 安裝後版本 | 本次處理 |
| --- | --- | --- | --- | --- |
| `numpy` | `numpy` | 已安裝 | `2.2.6` | 保留，未重複安裝 |
| `pandas` | `pandas` | 已安裝 | `2.3.3` | 保留，未重複安裝 |
| `scipy` | `scipy` | 已安裝 | `1.15.3` | 保留，未重複安裝 |
| `scikit-learn` | `sklearn` | 已安裝 | `1.7.2` | 保留，未重複安裝 |
| `imbalanced-learn` | `imblearn` | 已安裝 | `0.14.2` | 保留，未重複安裝 |
| `xgboost` | `xgboost` | **缺少** | `3.2.0` | **新安裝** |
| `lightgbm` | `lightgbm` | **缺少** | `4.7.0` | **新安裝** |
| `umap-learn` | `umap` | 已安裝 | `0.6.1` | 保留，未重複安裝 |
| `matplotlib` | `matplotlib` | 已安裝 | `3.10.9` | 保留，未重複安裝 |
| `seaborn` | `seaborn` | 已安裝 | `0.13.2` | 保留，未重複安裝 |
| `joblib` | `joblib` | 已安裝 | `1.6.0` | 保留，未重複安裝 |

> 本次執行 `python -m pip install xgboost lightgbm`，同時自動補上相依套件 `narwhals 2.30.0`；既有套件（含 `numpy`、`scipy`）皆顯示 `Requirement already satisfied`，未重複安裝或覆蓋。

## 2. 網站、API 與報告套件檢查結果

| 套件名稱 (`pip`) | 匯入名稱 | 安裝前狀態 | 版本 | 本次處理 |
| --- | --- | --- | --- | --- |
| `gradio` | `gradio` | 已安裝 | `6.34.0` | 保留，未重複安裝 |
| `fastapi` | `fastapi` | 已安裝 | `0.162.5` | 保留，未重複安裝 |
| `uvicorn` | `uvicorn` | 已安裝 | `0.54.0` | 保留，未重複安裝 |
| `pydantic` | `pydantic` | 已安裝 | `2.14.4` | 保留，未重複安裝 |
| `python-pptx` | `pptx` | 已安裝 | `1.0.2` | 保留，未重複安裝 |
| `python-docx` | `docx` | 已安裝 | `1.2.0` | 保留，未重複安裝 |
| `pillow` | `PIL` | 已安裝 | `12.3.0` | 保留，未重複安裝 |

## 3. 匯入驗證結果

以上 18 個必要套件均已透過 Python 實際 `import` 驗證成功，可正常執行後續異常偵測建模、降維視覺化、Gradio/FastAPI 服務與 PPT/Word 報告產生。

> **附註**：專案根目錄既有的 `installed_packages.txt` 僅記錄 `pip 22.2.1` 與 `setuptools 63.2.0`（舊環境快照），本次未覆寫該檔，完整現況以本報告為準。

# 信用卡異常偵測模型實驗摘要報告

- **資料集**：[creditcard.csv](../creditcard.csv)（共 `284,807` 筆，30 個數值特徵 `Time`、`V1`–`V28`、`Amount`，無缺失值；重複列 `1,081` 筆保留以對齊公開基準）
- **類別分布**：正常交易 `Class=0` 共 `284,315` 筆；盜刷交易 `Class=1` 共 `492` 筆（佔比 **`0.1727%`**，高度不平衡）
- **資料切分（避免資料洩漏）**：分層切分 `80% / 20%`（`random_state=42`）
  - 訓練集：`227,845` 筆（正常 `227,451`、盜刷 `394`）
  - 測試集：`56,962` 筆（正常 `56,864`、盜刷 `98`）
  - `StandardScaler`、`SMOTE`、`ADASYN`、`PCA`、`UMAP` 皆**僅於訓練集擬合（fit）**，測試集保持真實不平衡分布。
- **執行腳本**：[run_experiments.py](../run_experiments.py)（總執行時間：`1,404.65s`，約 23 分 25 秒）
- **最佳模型檔案**：`results/best_model.joblib`、`results/scaler.joblib`、[best_model_info.json](best_model_info.json)

---

## 1. 抽樣與效能控制說明

由於訓練集達 22.8 萬筆（1:1 過採樣後約 45.5 萬筆），針對運算較耗時的演算法與降維方法採用**保留全部盜刷樣本、僅對正常樣本隨機抽樣**之策略：

| 階段 / 方法 | 訓練集抽樣筆數 | 測試集筆數 | 備註 |
| --- | --- | --- | --- |
| 一般 8 種分類模型 | 全量 `227,845`（過採樣後約 `454,902`–`454,908`） | 全量 `56,962` | LR、DT、NB、MLP、RF、AdaBoost、XGBoost、LightGBM |
| KNN | `20,000` 正常＋`394` 盜刷 ＝ `20,394`（過採樣後約 `40,000`） | 全量 `56,962` | 避免距離搜尋過慢 |
| SVM (RBF) | `10,000` 正常＋`394` 盜刷 ＝ `10,394`（過採樣後約 `20,000`） | 全量 `56,962` | 避免 $O(n^2 \sim n^3)$ 核訓練耗時過久 |
| PCA (10D) | 全量 `227,845` | 全量 `56,962` | 線性、支援 `.transform()`，無洩漏 |
| UMAP (10D) | `20,000` 正常＋`394` 盜刷 ＝ `20,394` | 全量 `56,962` | 支援 `.transform()`，嚴格僅在訓練集 fit |
| t-SNE (2D)* | `10,000` 正常＋`394` 盜刷 ＝ `10,394` | `5,000` 正常＋`98` 盜刷 ＝ `5,098` | `sklearn` 版無 `.transform()`，採聯合轉導式嵌入，**僅供離線比較** |
| 2D 降維視覺化 | `6,000` 正常＋`394` 盜刷 ＝ `6,394` | — | 用於繪製 [dr_2d_visualization.png](dr_2d_visualization.png) |

> **權重設定原則**：搭配 `Original` 原始不平衡資料時，支援權重調整之模型（LR、DT、SVM、RF、XGBoost、LightGBM）啟用 `class_weight='balanced'` / `scale_pos_weight`；搭配 `SMOTE` 或 `ADASYN` 後則關閉權重加權，避免重複懲罰多數類。

---

## 2. 第一階段：30 組基本與重採樣模型比較

完整數據見 [baseline_30_results.csv](baseline_30_results.csv)。依不平衡異常偵測核心指標 **PR-AUC (`average_precision_score`)** 排序，前 10 名如下：

| 排名 | 演算法 | 資料策略 | 訓練筆數 | PR-AUC | F1 | Recall | Precision | ROC-AUC | TP | FP | FN | 訓練時間(s) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **MLP** | Original | 227,845 | **0.8713** | **0.8497** | 0.8367 | 0.8632 | 0.9799 | 82 | 13 | 16 | 11.52 |
| 2 | **XGBoost** | Original | 227,845 | **0.8647** | 0.7190 | **0.8878** | 0.6042 | 0.9791 | 87 | 57 | 11 | 1.21 |
| 3 | **Random Forest** | SMOTE | 454,902 | **0.8544** | 0.7523 | 0.8367 | 0.6833 | 0.9731 | 82 | 38 | 16 | 70.42 |
| 4 | Random Forest | Original | 227,845 | 0.8484 | 0.8287 | 0.7653 | **0.9036** | 0.9550 | 75 | 8 | 23 | 54.75 |
| 5 | LightGBM | Original | 227,845 | 0.8471 | 0.8182 | 0.8265 | 0.8100 | 0.9467 | 81 | 19 | 17 | **0.79** |
| 6 | MLP | ADASYN | 454,908 | 0.8437 | 0.7545 | 0.8469 | 0.6803 | 0.9649 | 83 | 39 | 15 | 30.97 |
| 7 | LightGBM | SMOTE | 454,902 | 0.8347 | 0.6237 | 0.8878 | 0.4807 | 0.9706 | 87 | 94 | 11 | 1.29 |
| 8 | XGBoost | SMOTE | 454,902 | 0.8345 | 0.3926 | 0.8673 | 0.2537 | **0.9805** | 85 | 250 | 13 | 2.19 |
| 9 | MLP | SMOTE | 454,902 | 0.8231 | 0.7633 | 0.8061 | 0.7248 | 0.9576 | 79 | 30 | 19 | 31.43 |
| 10 | Random Forest | ADASYN | 454,908 | 0.8199 | 0.5765 | 0.8265 | 0.4426 | 0.9818 | 81 | 102 | 17 | 36.71 |

### 第一階段關鍵觀察
1. **最佳單一模型**：**MLP（Original）** 取得最高 **PR-AUC = `0.8713`**、最高 **F1 = `0.8497`**，在 98 筆盜刷中成功抓出 82 筆、僅誤報 13 筆。
2. **速度與效能最佳平衡**：**LightGBM（Original）** 僅耗時 **0.79s**（PR-AUC `0.8471`、F1 `0.8182`）；**XGBoost（Original）** 僅耗時 **1.21s**（PR-AUC `0.8647`、Recall `0.8878`）。
3. **SMOTE / ADASYN 的影響**：在高度不平衡資料上，1:1 過採樣通常能拉高 **Recall**（如 `AdaBoost + ADASYN` 召回率達 `0.9286`），但往往引入過多邊界合成樣本，導致 **Precision 與 F1 大幅下滑**（偽陽性暴增）。其中 **Random Forest + SMOTE** 的 PR-AUC（`0.8544`）略高於原始版（`0.8484`），是少數受惠的組合。
4. **SMOTE 優於 ADASYN**：幾乎所有演算法在 ADASYN 上都產生較多誤報，顯示信用卡盜刷邊界存在雜訊，自適應強化邊界反而容易過度生成雜訊點。
5. **弱勢模型**：Gaussian Naive Bayes（PR-AUC `0.08`–`0.09`）受獨立性與高斯分布假設限制，不適合直接作為異常偵測主力。

![30 組模型效能比較](comparison_30_models.png)
![30 組模型多指標熱力圖](comparison_30_pr_auc_heatmap.png)
![前 5 名模型 ROC 與 PR 曲線](roc_pr_curves_top5.png)

---

## 3. 第二階段：前 3 名演算法搭配降維方法比較

挑選第一階段各演算法最佳表現之前 3 名（**MLP (Original)**、**XGBoost (Original)**、**Random Forest (SMOTE)**），分別搭配無降維、**PCA (10D)**、**t-SNE (2D)\*** 與 **UMAP (10D)**。完整數據見 [dr_comparison_results.csv](dr_comparison_results.csv)。

| 模型（資料策略） | 降維方法 | 維度 | 測試筆數 | 可推論新樣本 | PR-AUC | F1 | Recall | Precision | ROC-AUC | 降維耗時(s) |
| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP (Original) | **None (Full)** | 30 | 56,962 | 是 | **0.8713** | **0.8497** | **0.8367** | 0.8632 | **0.9799** | 0.00 |
| MLP (Original) | PCA (10D) | 10 | 56,962 | 是 | 0.7982 | 0.7598 | 0.6939 | 0.8395 | 0.9666 | 0.02 |
| MLP (Original) | t-SNE (2D)* | 2 | 5,098 | 否 | 0.7840 | 0.8492 | 0.7755 | **0.9383** | 0.9332 | 68.20 |
| MLP (Original) | UMAP (10D) | 10 | 56,962 | 是 | 0.4977 | 0.7086 | 0.6327 | 0.8052 | 0.8564 | 142.61 |
| XGBoost (Original) | **None (Full)** | 30 | 56,962 | 是 | **0.8647** | **0.7190** | **0.8878** | **0.6042** | **0.9791** | 0.00 |
| XGBoost (Original) | PCA (10D) | 10 | 56,962 | 是 | 0.7431 | 0.4121 | 0.8367 | 0.2733 | 0.9717 | 0.02 |
| XGBoost (Original) | t-SNE (2D)* | 2 | 5,098 | 否 | 0.8460 | 0.4703 | 0.8878 | 0.3199 | 0.9534 | 68.20 |
| XGBoost (Original) | UMAP (10D) | 10 | 56,962 | 是 | 0.6360 | 0.1903 | 0.7245 | 0.1096 | 0.9119 | 142.61 |
| Random Forest (SMOTE) | **None (Full)** | 30 | 56,962 | 是 | **0.8544** | **0.7523** | 0.8367 | **0.6833** | **0.9731** | 0.00 |
| Random Forest (SMOTE) | PCA (10D) | 10 | 56,962 | 是 | 0.7341 | 0.6281 | 0.7755 | 0.5278 | 0.9695 | 0.02 |
| Random Forest (SMOTE) | t-SNE (2D)* | 2 | 5,098 | 否 | 0.8554 | 0.6007 | **0.8980** | 0.4513 | 0.9601 | 68.20 |
| Random Forest (SMOTE) | UMAP (10D) | 10 | 56,962 | 是 | 0.5723 | 0.2104 | 0.7245 | 0.1231 | 0.8851 | 142.61 |

> **\*t-SNE 重要研究限制註記**：
> 1. `sklearn.manifold.TSNE` 不支援 `.transform()`，實驗採抽樣訓練＋測試集聯合嵌入（轉導式），**無法直接用於線上 API 預測未見過的新交易**。
> 2. 由於 `t-SNE` 測試集僅抽取 `5,000` 筆正常樣本並保留全部 `98` 筆盜刷（盜刷比 `1.92%`，高於全量測試集的 `0.172%`），其 **PR-AUC 與 Precision 會受到測試集正類比例上升的結構性拉高影響**，不可與全量 `56,962` 筆結果直接等權比較。

### 第二階段關鍵觀察
1. **原始 30 維特徵明顯優於降維後特徵**：本資料集的 `V1`–`V28` 原本即為銀行端經 PCA 轉換後的主成分，彼此已近乎正交；再額外執行 `PCA (10D)` 僅保留 **`39.11%`** 的變異量，直接導致三個模型的 PR-AUC 下降約 `0.07`–`0.12`。
2. **UMAP (10D) 效果不理想且耗時**：在無監督流形壓縮下（加上僅用 20,394 筆抽樣訓練），少數盜刷類的細節訊號被稀釋，三個模型的 PR-AUC 降至 `0.50`–`0.64`，且降維耗時達 `142.6s`。
3. **2D 視覺化價值**：從 [dr_2d_visualization.png](dr_2d_visualization.png) 可見，**t-SNE 2D** 與 **UMAP 2D** 仍能非常清楚地將大多數盜刷交易群聚分離，非常適合作為專案報告與探索分析的視覺化工具，而非線上預測特徵管線。

![進階模型降維比較](comparison_dr_models.png)
![訓練集降維 2D 視覺化比較](dr_2d_visualization.png)

---

## 4. 最終結論與部署建議

- **推薦部署模型**：**MLP（Original，原始 30 維特徵＋`StandardScaler`）**
  - 全量測試集（56,962 筆）達 **PR-AUC `0.8713`**、**F1 `0.8497`**、**ROC-AUC `0.9799`**、**Recall `0.8367`**、**Precision `0.8632`**
  - 推論僅需 `0.058s`（平均每筆交易約 `1 µs`），已儲存為 `results/best_model.joblib` 與 `results/scaler.joblib`，可直接銜接後續 **Gradio 網站**與 **FastAPI 服務**。
- **備選高召回 / 極速模型**：若業務端偏好「寧可多攔截也不漏抓」或重視可解釋性，可搭配 **XGBoost（Original）**（Recall `0.8878`、PR-AUC `0.8647`、訓練僅 `1.21s`）並透過調整機率門檻（Threshold Tuning）最佳化誤報率。

## 5. 產出檔案清單

- [baseline_30_results.csv](baseline_30_results.csv) — 30 組模型完整評估指標
- [dr_comparison_results.csv](dr_comparison_results.csv) — 降維前後比較完整數據
- [best_model_info.json](best_model_info.json) — 最佳模型與實驗參數中繼資料
- [comparison_30_models.png](comparison_30_models.png) — 30 組模型 PR-AUC 與 F1 長條比較圖
- [comparison_30_pr_auc_heatmap.png](comparison_30_pr_auc_heatmap.png) — 30 組模型 4 指標熱力圖
- [roc_pr_curves_top5.png](roc_pr_curves_top5.png) — 前 5 名模型 ROC / PR 曲線
- [comparison_dr_models.png](comparison_dr_models.png) — 降維前後效能比較圖
- [dr_2d_visualization.png](dr_2d_visualization.png) — PCA / t-SNE / UMAP 2D 視覺化散佈圖
- `best_model.joblib` / `scaler.joblib` — 已訓練之最佳模型與標準化物件

# 信用卡異常偵測 — 演算法與前處理方法索引

本目錄收錄本專案使用的 **10 種基本分類演算法**（含 4 種 Ensemble Learning）、**2 種不平衡重採樣方法**，以及 **3 種降維方法**，皆以精簡說明搭配對應 [creditcard.csv](../creditcard.csv) 的 Python 範例程式碼撰寫。

## 1. 十種基本分類演算法

| 編號 | 演算法 | 類型 | 檔案 | 需標準化 |
| --- | --- | --- | --- | --- |
| 01 | Logistic Regression | 線性模型 | [01_logistic_regression.md](01_logistic_regression.md) | 是 |
| 02 | Decision Tree | 樹模型 | [02_decision_tree.md](02_decision_tree.md) | 否 |
| 03 | K-Nearest Neighbors (KNN) | 距離模型 | [03_knn.md](03_knn.md) | 是 |
| 04 | Gaussian Naive Bayes | 機率模型 | [04_naive_bayes.md](04_naive_bayes.md) | 建議 |
| 05 | Support Vector Machine (SVM) | 核函數模型 | [05_svm.md](05_svm.md) | 是 |
| 06 | Multi-Layer Perceptron (MLP) | 神經網路 | [06_mlp.md](06_mlp.md) | 是 |
| 07 | Random Forest | Ensemble (Bagging) | [07_random_forest.md](07_random_forest.md) | 否 |
| 08 | AdaBoost | Ensemble (Boosting) | [08_adaboost.md](08_adaboost.md) | 否 |
| 09 | XGBoost | Ensemble (Gradient Boosting) | [09_xgboost.md](09_xgboost.md) | 否 |
| 10 | LightGBM | Ensemble (Histogram Boosting) | [10_lightgbm.md](10_lightgbm.md) | 否 |

## 2. 兩種不平衡重採樣方法（與上列組合共 30 組模型實驗）

| 編號 | 方法 | 說明 | 檔案 |
| --- | --- | --- | --- |
| 11 | SMOTE | 針對少數類近鄰線性插值合成樣本 | [11_smote.md](11_smote.md) |
| 12 | ADASYN | 依據局部難度自適應加權合成邊界樣本 | [12_adasyn.md](12_adasyn.md) |

> **實驗組合**：原始資料（10）＋ SMOTE（10）＋ ADASYN（10）＝ **30 組分類模型**。

## 3. 三種降維方法（搭配前階段較佳模型測試）

| 編號 | 方法 | 線性/非線性 | 支援 `.transform()` | 檔案 |
| --- | --- | --- | --- | --- |
| 13 | PCA | 線性 | 是 | [13_pca.md](13_pca.md) |
| 14 | t-SNE | 非線性 | 否（`sklearn` 版僅適合視覺化） | [14_tsne.md](14_tsne.md) |
| 15 | UMAP | 非線性 | 是 | [15_umap.md](15_umap.md) |

## 共通實驗原則

1. **避免資料洩漏**：一律先做 `train_test_split(..., stratify=y)`，再於訓練集內執行 `StandardScaler`、`SMOTE`/`ADASYN` 與 `PCA`/`UMAP`。
2. **評估指標**：信用卡盜刷高度不平衡，應優先比較 **PR-AUC (`average_precision_score`)**、**Recall**、**Precision** 與 **F1-score**，輔以 **ROC-AUC**，而非單看 Accuracy。

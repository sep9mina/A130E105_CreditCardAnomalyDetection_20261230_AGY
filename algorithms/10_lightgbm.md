# 10. LightGBM（輕量梯度提升機）

- **類別**：Ensemble Learning（Histogram-based Gradient Boosting）
- **定位**：訓練極快、適合大規模交易資料的高效能梯度提升模型

## 核心原理

LightGBM 以**直方圖演算法（Histogram-based）**離散化連續特徵，並採用 **Leaf-wise（最佳葉節點優先）**生長策略，搭配 GOSS 與 EFB 等最佳化技巧，在維持高精度下大幅降低訓練時間與記憶體消耗。

## 優缺點與異常偵測適用性

- **優點**：在數十萬筆資料上訓練速度遠快於傳統 Boosting、記憶體用量低、PR-AUC 表現優異。
- **缺點**：Leaf-wise 生長策略在樣本很少時較易過擬合，需搭配 `num_leaves` 與 `min_child_samples` 控制。
- **注意事項**：與 XGBoost 相同，使用原始不平衡資料時可設 `class_weight='balanced'`；若已先做 SMOTE/ADASYN，建議設回 `None`。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `n_estimators` | 樹的數量 | `300` |
| `learning_rate` | 學習率 | `0.05` |
| `num_leaves` | 每棵樹最大葉節點數（控制複雜度） | `31` |
| `class_weight` | 類別權重 | `'balanced'` 或 `None` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score
from lightgbm import LGBMClassifier

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 訓練模型
clf = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)
clf.fit(X_train, y_train)

# 4. 評估
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC : {average_precision_score(y_test, y_prob):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`, `lightgbm`

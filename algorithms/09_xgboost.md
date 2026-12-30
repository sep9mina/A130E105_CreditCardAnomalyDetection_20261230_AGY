# 09. XGBoost（極端梯度提升樹）

- **類別**：Ensemble Learning（Gradient Boosting 集成學習）
- **定位**：表格資料與信用卡盜刷偵測中最具代表性的高效能主力模型

## 核心原理

XGBoost 透過加法模型序列式新增決策樹，每一棵新樹負責擬合損失函數的一階梯度與二階海森（Hessian）近似殘差，並內建 L1/L2 葉節點正則化與直方圖切分（`tree_method='hist'`），兼顧速度與泛化能力。

## 優缺點與異常偵測適用性

- **優點**：PR-AUC 與 F1 表現頂尖、無需特徵縮放、支援平行化與 `scale_pos_weight` 處理極端不平衡。
- **缺點**：超參數較多，若深度過大或學習率過高容易過擬合。
- **注意事項**：對少數類權重可由 `neg_count / pos_count` 開始設定；若已搭配 SMOTE/ADASYN，則應將 `scale_pos_weight` 維持在 `1`。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `n_estimators` | 樹的數量 | `300` |
| `max_depth` | 單棵樹最大深度 | `4` ~ `6` |
| `learning_rate` | 學習率（步長） | `0.05` ~ `0.1` |
| `scale_pos_weight` | 正負樣本權重比（負樣本數 / 正樣本數） | `neg / pos` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score
from xgboost import XGBClassifier

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 計算正負樣本比並訓練
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
clf = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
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

`pandas`, `scikit-learn`, `xgboost`

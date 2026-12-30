# 08. AdaBoost（自適應提升法）

- **類別**：Ensemble Learning（Boosting 集成學習）
- **定位**：透過逐步提高錯誤樣本權重強化難例辨識

## 核心原理

AdaBoost 序列式訓練多個弱分類器（預設為深度 1 的決策樹樁 Decision Stump），每一輪都會**提高前一輪分錯樣本的權重**，最終依據各弱分類器的表現給予加權投票。

## 優缺點與異常偵測適用性

- **優點**：能持續聚焦於難以區分的邊界交易、降低偏差（Bias）、實作簡單且無需特徵縮放。
- **缺點**：對標籤雜訊與極端離群值非常敏感，容易過度放大雜訊樣本權重而導致過擬合。
- **注意事項**：搭配適中 `learning_rate` 與 `n_estimators`，或將基學習器調整為 `max_depth=1~2` 控制模型複雜度。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `estimator` | 弱分類器（預設為 `DecisionTreeClassifier(max_depth=1)`） | 深度 `1`~`2` 決策樹 |
| `n_estimators` | 提升輪數 | `100` |
| `learning_rate` | 每輪弱分類器的權重縮放係數 | `0.5` ~ `1.0` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 訓練模型
base_tree = DecisionTreeClassifier(max_depth=1, random_state=42)
clf = AdaBoostClassifier(
    estimator=base_tree,
    n_estimators=100,
    learning_rate=0.5,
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

`pandas`, `scikit-learn`

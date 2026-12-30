# 02. Decision Tree（決策樹）

- **類別**：基本分類演算法（樹模型 / Tree-Based Model）
- **定位**：直覺可視化的非線性基準分類器

## 核心原理

決策樹以遞迴方式挑選最能降低節點不純度（如 Gini Impurity 或 Entropy）的特徵與切分門檻，將資料空間劃分為互斥的矩形區域，葉節點即為分類結果或機率估計。

## 優缺點與異常偵測適用性

- **優點**：無需特徵縮放、能自動捕捉非線性關係與特徵交互、規則易於解釋。
- **缺點**：單一棵樹極易過擬合（高變異），對資料微小變動敏感，泛化能力弱於集成樹模型。
- **注意事項**：務必限制 `max_depth` 或 `min_samples_leaf`，避免過度記憶少數盜刷樣本。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `criterion` | 切分準則（`gini` / `entropy`） | `'gini'` |
| `max_depth` | 樹的最大深度，防止過擬合 | `6` ~ `12` |
| `min_samples_leaf` | 葉節點最少樣本數 | `5` ~ `20` |
| `class_weight` | 類別權重 | `'balanced'` 或 `None` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 訓練模型（樹模型不需特徵縮放）
clf = DecisionTreeClassifier(
    criterion="gini",
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced",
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

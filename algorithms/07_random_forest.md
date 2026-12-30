# 07. Random Forest（隨機森林）

- **類別**：Ensemble Learning（Bagging 集成學習）
- **定位**：表格型信用卡異常偵測的強健主力模型之一

## 核心原理

透過 **Bootstrap 抽樣**與每次分裂時**隨機選取特徵子集**，平行訓練多棵決策樹，最後以多數決或平均機率作為預測結果，顯著降低單一決策樹的變異數與過擬合風險。

## 優缺點與異常偵測適用性

- **優點**：準確率與 PR-AUC 穩定優異、無需特徵縮放、抗雜訊強、可輸出特徵重要性（Feature Importance）。
- **缺點**：模型體積較大、推論速度慢於單一樹與線性模型；極度不平衡時少數類機率可能偏保守。
- **注意事項**：可設定 `class_weight='balanced_subsample'` 針對每棵樹的抽樣結果動態調整權重，並用 `n_jobs=-1` 加速。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `n_estimators` | 樹的數量 | `200` |
| `max_depth` | 單棵樹最大深度 | `None` 或 `12`~`20` |
| `min_samples_leaf` | 葉節點最少樣本數 | `2` |
| `class_weight` | 類別權重 | `'balanced_subsample'` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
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
clf = RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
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

`pandas`, `scikit-learn`

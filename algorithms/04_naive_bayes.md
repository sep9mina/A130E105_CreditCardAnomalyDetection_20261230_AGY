# 04. Gaussian Naive Bayes（高斯單純貝氏分類器）

- **類別**：基本分類演算法（機率生成模型 / Probabilistic）
- **定位**：極速訓練的機率基準模型

## 核心原理

基於貝氏定理並假設各特徵在給定類別下**條件獨立**，且連續特徵服從高斯分布（Gaussian Distribution）：

$$P(y \mid x) \propto P(y) \prod_{i=1}^{d} P(x_i \mid y)$$

藉由估計各類別的均值與變異數計算後驗機率並進行分類。

## 優缺點與異常偵測適用性

- **優點**：訓練與預測速度極快、記憶體消耗低、對高維特徵與小樣本友善。
- **缺點**：特徵獨立性假設與高斯分布假設在真實資料中常不成立，導致偽陽性（False Positive）偏高、精確率（Precision）下降。
- **注意事項**：對極端異常值敏感；適合用作快速對照組或與 PCA 降維後（正交特徵）搭配測試。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `var_smoothing` | 加在各特徵變異數上的平滑係數，提升數值穩定度 | `1e-9` |
| `priors` | 類別先驗機率（預設從訓練資料估計） | `None` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 建立管線並訓練
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", GaussianNB(var_smoothing=1e-9)),
])
model.fit(X_train, y_train)

# 4. 評估
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC : {average_precision_score(y_test, y_prob):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`

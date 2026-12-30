# 01. Logistic Regression（羅吉斯迴歸）

- **類別**：基本分類演算法（線性模型 / Linear Model）
- **定位**：信用卡異常偵測的快速基準模型（Baseline）

## 核心原理

羅吉斯迴歸透過線性組合特徵 $z = w^\top x + b$，再經由 **Sigmoid** 函數將輸出壓縮至 $(0, 1)$ 作為異常機率：

$$P(y=1 \mid x) = \frac{1}{1 + e^{-(w^\top x + b)}}$$

訓練時最小化帶有正則化項的二元交叉熵（Log-Loss），可用 `class_weight='balanced'` 提升對少數類（盜刷）的敏感度。

## 優缺點與異常偵測適用性

- **優點**：訓練與推論極快、模型可解釋性高、機率輸出校準良好。
- **缺點**：僅能學習線性決策邊界，難以捕捉複雜的非線性交互特徵。
- **注意事項**：對特徵尺度敏感，必須先做 `StandardScaler` 標準化（尤其是 `Time` 與 `Amount`）。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `C` | 正則化強度倒數（越小正則化越強） | `1.0` |
| `penalty` | 正則化類型（`l2` / `l1`） | `'l2'` |
| `class_weight` | 類別權重調整，應對高度不平衡資料 | `'balanced'` 或 `None` |
| `max_iter` | 最大迭代次數 | `1000` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分（避免資料洩漏）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 建立管線並訓練
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)),
])
model.fit(X_train, y_train)

# 4. 評估（不平衡資料優先看 PR-AUC 與 Recall/F1）
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC : {average_precision_score(y_test, y_prob):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`

# 06. Multi-Layer Perceptron（MLP，多層感知機）

- **類別**：基本分類演算法（神經網路 / Neural Network）
- **定位**：具備自動非線性特徵組合能力的前饋神經網路

## 核心原理

MLP 由輸入層、一個或多個隱藏層與輸出層組成，每層進行線性變換後套用非線性激勵函數（如 `ReLU`），並以反向傳播（Backpropagation）與最佳化器（如 `Adam`）最小化交叉熵損失。

## 優缺點與異常偵測適用性

- **優點**：能學習高度複雜的非線性表徵，搭配 `early_stopping` 與 L2 正則化可穩定收斂。
- **缺點**：可解釋性較低、超參數較多，且對特徵尺度與類別不平衡高度敏感。
- **注意事項**：務必進行 `StandardScaler`；建議搭配 SMOTE/ADASYN 重採樣或調整分類門檻，提升盜刷 Recall 與 PR-AUC。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `hidden_layer_sizes` | 隱藏層神經元配置 | `(64, 32)` |
| `activation` | 激勵函數 | `'relu'` |
| `alpha` | L2 正則化係數 | `1e-4` |
| `early_stopping` | 驗證集不再改善時提早停止 | `True` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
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
    ("clf", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=1e-4,
        batch_size=256,
        max_iter=50,
        early_stopping=True,
        random_state=42,
    )),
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

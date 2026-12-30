# 11. SMOTE（合成少數類過採樣技術）

- **類別**：重採樣方法（Oversampling / Data Balancing）
- **定位**：透過線性插值合成少數類（盜刷）樣本，改善類別極端不平衡

## 核心原理

針對每個少數類樣本 $x_i$，找出其在少數類中的 $k$ 個最近鄰居，隨機選出鄰居 $x_{zi}$，並在兩點連線區間內線性插值產生新樣本：

$$x_{\text{new}} = x_i + \lambda \cdot (x_{zi} - x_i), \quad \lambda \in [0, 1]$$

相較單純複製（Random Oversampling），能擴大少數類決策區域並減緩過擬合。

## 優缺點與異常偵測適用性

- **優點**：實作簡單、通用性高，常能顯著提升弱分類器對盜刷樣本的召回率（Recall）。
- **缺點**：未考量多數類樣本分布，若少數類鄰居靠近或落入正常交易區域，可能合成雜訊點，降低精確率（Precision）。
- **注意事項（關鍵）**：**務必只在訓練集上套用 SMOTE**，測試集必須維持真實不平衡分布；切勿在 `train_test_split` 之前做 SMOTE，否則會造成嚴重資料洩漏（Data Leakage）。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `sampling_strategy` | 合成後少數類 / 多數類比例（`1.0` 為等量） | `'auto'` 或 `0.5` |
| `k_neighbors` | 插值時參考的少數類近鄰數 | `5` |
| `random_state` | 隨機種子（確保結果可重現） | `42` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, average_precision_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# 1. 讀取資料並先切分（嚴禁切分前重採樣）
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. 使用 imblearn Pipeline，確保 SMOTE 僅在 fit(X_train) 時執行
pipe = ImbPipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(sampling_strategy="auto", k_neighbors=5, random_state=42)),
    ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)),
])
pipe.fit(X_train, y_train)

# 3. 評估（X_test 未經 SMOTE）
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print(f"PR-AUC: {average_precision_score(y_test, y_prob):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`, `imbalanced-learn`

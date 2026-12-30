# 13. PCA（主成分分析）

- **類別**：降維方法（線性無監督降維 / Linear Dimensionality Reduction）
- **定位**：快速壓縮特徵維度、消除共線性，並可直接對新資料執行 `.transform()`

## 核心原理

PCA 透過正交線性變換，尋找資料變異數最大的正交方向（主成分），保留前 $k$ 個累積解釋變異比例足夠高的主成分（如 `0.95`），在最小重建誤差下將資料投影至低維空間。

## 優缺點與異常偵測適用性

- **優點**：計算速度極快、確定性結果、支援 `.transform()` 套用到測試集與線上推論 API、無資料洩漏風險。
- **缺點**：僅能捕捉線性關係；「變異數最大」的方向不一定是「最能區分盜刷與正常交易」的方向。
- **注意事項**：必須先做 `StandardScaler`；且由於本資料集 `V1`–`V28` 原本即經過 PCA 處理，額外再降維通常著重於加速與比較，需留意是否損失少數類關鍵訊號。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `n_components` | 目標維度（整數）或保留變異比例（如 `0.95`） | `0.95` 或 `10` |
| `random_state` | SVD 求解隨機種子 | `42` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

# 1. 讀取資料並分層切分
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. 建立管線（Scaler 與 PCA 僅 fit 訓練集）
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, random_state=42)),
    ("clf", XGBClassifier(n_estimators=200, eval_metric="aucpr", random_state=42)),
])
pipe.fit(X_train, y_train)

# 3. 查看保留維度與評估
pca_step = pipe.named_steps["pca"]
print(f"保留主成分數: {pca_step.n_components_}")
print(f"累積解釋變異: {pca_step.explained_variance_ratio_.sum():.4f}")

y_prob = pipe.predict_proba(X_test)[:, 1]
print(f"PR-AUC: {average_precision_score(y_test, y_prob):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`, `xgboost`（搭配模型時使用）

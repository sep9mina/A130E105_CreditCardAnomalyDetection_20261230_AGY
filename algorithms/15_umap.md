# 15. UMAP（均勻流形逼近與投影）

- **類別**：降維方法（非線性流形降維 / Non-linear Manifold Learning）
- **定位**：兼顧局部與全域結構、速度遠快於 t-SNE，且支援 `.transform()` 的非線性降維工具

## 核心原理

UMAP 基於黎曼幾何與代數拓撲理論，假設資料均勻分布於低維流形上：先在高維空間建構加權模糊拓撲圖（Fuzzy Simplicial Set），再於低維空間尋找結構最相近的圖嵌入（最小化交叉熵損失）。

## 優缺點與異常偵測適用性

- **優點**：速度比 t-SNE 快得多、同時保留較佳的局部與全域結構、**支援 `.transform()` 轉換新測試樣本**，適合納入分類管線與視覺化。
- **缺點**：結果對 `n_neighbors`、`min_dist` 與隨機種子敏感，若要用於線上推論需保存 `umap` 轉換器物件且耗時高於 PCA。
- **注意事項**：必須先做 `StandardScaler`；嚴格只在訓練集上 `fit_transform`，再對測試集 `transform`，避免資料洩漏。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `n_components` | 目標維度（視覺化用 `2`，建模可試 `5`~`15`） | `10` |
| `n_neighbors` | 控制局部與全域結構平衡（越小越局部） | `15` |
| `min_dist` | 低維空間中點的最小距離（越小越緊密） | `0.1` |
| `random_state` | 隨機種子（設定後可重現，會轉為單執行緒） | `42` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
import umap

# 1. 讀取資料並分層切分
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. 建立管線（UMAP 僅在訓練集 fit，並可對 X_test 執行 transform）
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("umap", umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.1, random_state=42)),
    ("clf", XGBClassifier(n_estimators=200, eval_metric="aucpr", random_state=42)),
])
pipe.fit(X_train, y_train)

# 3. 評估
y_prob = pipe.predict_proba(X_test)[:, 1]
print(f"PR-AUC: {average_precision_score(y_test, y_prob):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`, `umap-learn`, `xgboost`（搭配模型時使用）

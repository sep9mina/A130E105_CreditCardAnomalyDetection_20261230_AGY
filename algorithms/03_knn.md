# 03. K-Nearest Neighbors（KNN，K 近鄰演算法）

- **類別**：基本分類演算法（實例基礎 / Distance-Based）
- **定位**：利用局部相似性偵測離群或聚集的異常交易

## 核心原理

KNN 屬於惰性學習（Lazy Learning）：預測一筆新交易時，計算它與所有訓練樣本的距離（預設歐氏距離），選出最近的 $k$ 個鄰居，以多數決或距離加權投票決定類別。

## 優缺點與異常偵測適用性

- **優點**：概念簡單、無需假設資料分布、可自然形成複雜的非線性決策邊界。
- **缺點**：在信用卡資料集（約 28 萬筆）上推論耗時且記憶體需求高；對高維度（維度災難）與雜訊特徵敏感。
- **注意事項**：必須進行 `StandardScaler`；建議搭配 PCA/UMAP 降維或設定 `n_jobs=-1` 加速。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `n_neighbors` | 鄰居數量 $k$（越小越敏感、越大越平滑） | `5` |
| `weights` | 投票權重（`uniform` / `distance`） | `'distance'` |
| `metric` | 距離度量方式（如歐氏 / 曼哈頓） | `'minkowski'` (`p=2`) |
| `n_jobs` | 平行計算執行緒數 | `-1` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 建立管線並訓練（距離模型必須標準化）
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)),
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

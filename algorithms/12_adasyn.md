# 12. ADASYN（自適應合成採樣法）

- **類別**：重採樣方法（Adaptive Oversampling）
- **定位**：聚焦在「較難分類的邊界少數類樣本」進行加權合成

## 核心原理

ADASYN 是 SMOTE 的延伸改進版。對每個少數類樣本 $x_i$，先計算其 $k$ 個近鄰中**屬於多數類（正常交易）的比例** $r_i$：

$$r_i = \frac{\Delta_i}{k}$$

比例 $r_i$ 越高代表該樣本越靠近決策邊界、越難被辨識，因此 ADASYN 會**自適應地為其產生更多合成樣本**，迫使分類器把注意力集中在邊界區域。

## 優缺點與異常偵測適用性

- **優點**：能針對困難邊界樣本補強學習訊號，對改善某些分類器的邊界判斷效果佳。
- **缺點**：若某個盜刷樣本其實是異常雜訊（周圍幾乎全是正常交易），ADASYN 會反而生成大量位於正常區域內的合成雜訊，導致偽陽性上升。
- **注意事項**：與 SMOTE 一樣，**必須在 `train_test_split` 之後僅對訓練集執行**，且建議先做 `StandardScaler` 再計算距離。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `sampling_strategy` | 合成後少數類 / 多數類比例 | `'auto'` 或 `0.5` |
| `n_neighbors` | 計算局部困難度的近鄰數 | `5` |
| `random_state` | 隨機種子 | `42` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, average_precision_score
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline

# 1. 讀取資料並先切分（嚴禁切分前重採樣）
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. 使用 imblearn Pipeline，確保 ADASYN 僅在訓練集執行
pipe = ImbPipeline([
    ("scaler", StandardScaler()),
    ("adasyn", ADASYN(sampling_strategy="auto", n_neighbors=5, random_state=42)),
    ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)),
])
pipe.fit(X_train, y_train)

# 3. 評估（X_test 保持真實不平衡分布）
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print(f"PR-AUC: {average_precision_score(y_test, y_prob):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`, `imbalanced-learn`

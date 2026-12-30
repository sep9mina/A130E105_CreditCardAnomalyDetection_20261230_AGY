# 05. Support Vector Machine（SVM，支援向量機）

- **類別**：基本分類演算法（核函數模型 / Kernel Method）
- **定位**：在高維特徵空間尋找最大邊界（Maximum Margin）的分類器

## 核心原理

SVM 尋找能最大化兩類樣本之間「間隔（Margin）」的超平面；搭配 **RBF（徑向基函數）核技巧**，可將非線性可分的交易特徵映射至高維空間進行切割，僅依賴少數關鍵的「支援向量」決定邊界。

## 優缺點與異常偵測適用性

- **優點**：在高維空間表現穩健、抗過擬合能力佳，能透過核函數處理複雜非線性邊界。
- **缺點**：核 SVM 訓練時間複雜度接近 $O(n^2 \sim n^3)$，在 28 萬筆資料上非常耗時，開啟 `probability=True` 會更慢。
- **注意事項**：必須進行 `StandardScaler`；若資料量大，實務上常搭配抽樣、PCA 降維，或改用 `LinearSVC` 進行快速比較。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `C` | 錯誤懲罰係數（越大邊界越硬） | `1.0` |
| `kernel` | 核函數（`'rbf'` / `'linear'`） | `'rbf'` |
| `gamma` | RBF 核影響範圍 | `'scale'` |
| `class_weight` | 類別權重 | `'balanced'` 或 `None` |

## Python 範例程式碼

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

# 1. 讀取資料
df = pd.read_csv("creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. 分層切分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 建立管線並訓練（注意：28 萬筆全量 RBF-SVC 耗時較久，可先用 decision_function）
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=42)),
])
model.fit(X_train, y_train)

# 4. 評估（使用 decision_function 避免 probability=True 的額外交叉驗證開銷）
y_pred = model.predict(X_test)
y_score = model.decision_function(X_test)
print(classification_report(y_test, y_pred, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_score):.4f}")
print(f"PR-AUC : {average_precision_score(y_test, y_score):.4f}")
```

## 所需套件

`pandas`, `scikit-learn`

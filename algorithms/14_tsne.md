# 14. t-SNE（t-分布隨機鄰域嵌入）

- **類別**：降維方法（非線性流形降維 / Non-linear Manifold Learning）
- **定位**：高維資料的 2D/3D 視覺化探索與局部聚類結構觀察

## 核心原理

t-SNE 將高維空間中的歐氏距離轉換為高斯機率分布（表示兩點互為鄰居的機率），在低維空間則採用重尾的 **Student-t 分布**，並透過最小化兩分布間的 KL 散度（KL Divergence），有效保留**局部鄰近結構**並減緩擁擠問題。

## 優缺點與異常偵測適用性

- **優點**：在 2D/3D 視覺化中能非常清晰地呈現局部群聚與異常點分離情形。
- **缺點**：
  - `sklearn.manifold.TSNE` **不支援 `.transform()`**，無法直接將未見過的測試集或線上新交易投影至既有低維空間。
  - 計算成本極高（全量 28 萬筆非常慢），通常需抽樣執行。
  - 全域距離與群聚大小不具嚴格量化意義。
- **注意事項**：實務上主要用於**訓練資料視覺化分析**；若要用於監督式分類流程，應改用 PCA / UMAP，或使用支援 out-of-sample 投影的套件（如 `openTSNE`）。

## 重要超參數

| 參數 | 說明 | 建議起點 |
| --- | --- | --- |
| `n_components` | 目標維度（通常為 `2` 或 `3`） | `2` |
| `perplexity` | 有效鄰居數量，控制局部與全域權衡 | `30`（建議 `5`~`50`） |
| `learning_rate` | 梯度下降學習率 | `'auto'` |
| `max_iter` | 迭代次數 | `1000` |

## Python 範例程式碼

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# 1. 讀取資料並分層抽樣（t-SNE 計算耗時，實務常抽樣做探索分析）
df = pd.read_csv("creditcard.csv")
fraud = df[df["Class"] == 1]
normal = df[df["Class"] == 0].sample(n=5000, random_state=42)
sub_df = pd.concat([normal, fraud], ignore_index=True)

X = StandardScaler().fit_transform(sub_df.drop(columns=["Class"]))
y = sub_df["Class"].values

# 2. 執行 t-SNE（注意：sklearn TSNE 無 .transform()，僅適合視覺化/離線分析）
tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", max_iter=1000, random_state=42)
X_2d = tsne.fit_transform(X)

# 3. 繪製視覺化散佈圖
plt.figure(figsize=(8, 6))
plt.scatter(X_2d[y == 0, 0], X_2d[y == 0, 1], s=5, alpha=0.4, label="Normal (0)")
plt.scatter(X_2d[y == 1, 0], X_2d[y == 1, 1], s=12, alpha=0.8, c="red", label="Fraud (1)")
plt.legend()
plt.title("t-SNE Visualization (Subsampled Credit Card Transactions)")
plt.tight_layout()
plt.savefig("tsne_creditcard.png", dpi=150)
```

## 所需套件

`pandas`, `scikit-learn`, `matplotlib`

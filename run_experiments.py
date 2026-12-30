"""Credit Card Fraud Anomaly Detection Experiments.

Stage 1: 10 classification algorithms x 3 data strategies (Original, SMOTE, ADASYN) = 30 models.
Stage 2: Top 3 distinct algorithms (by PR-AUC) paired with PCA, t-SNE, and UMAP.

Strict anti-leakage protocol:
- 80/20 stratified train/test split is performed first.
- StandardScaler, SMOTE, ADASYN, PCA, and UMAP are fitted ONLY on training data.
- For computationally heavy steps (KNN, SVM, t-SNE, UMAP), stratified/normal-subsampled
  training sets keeping ALL fraud cases are used and explicitly recorded.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from imblearn.over_sampling import ADASYN, SMOTE
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "creditcard.csv"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Sampling settings (keep ALL fraud samples in train; only subsample normal samples)
SUBSAMPLE_CONFIG = {
    "KNN": 20_000,   # normal samples kept for KNN training
    "SVM": 10_000,   # normal samples kept for RBF-SVM training
}
UMAP_TRAIN_NORMAL = 20_000
TSNE_TRAIN_NORMAL = 10_000
TSNE_TEST_NORMAL = 5_000
VIZ_NORMAL = 6_000


def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def get_score(model, X_eval: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_eval)[:, 1]
    return model.decision_function(X_eval)


def evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_score)),
        "PR_AUC": float(average_precision_score(y_true, y_score)),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def subsample_keep_all_fraud(
    X: np.ndarray, y: np.ndarray, n_normal: int, random_state: int = RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    if len(idx_neg) > n_normal:
        idx_neg_sub = rng.choice(idx_neg, size=n_normal, replace=False)
    else:
        idx_neg_sub = idx_neg
    idx = np.concatenate([idx_neg_sub, idx_pos])
    rng.shuffle(idx)
    return X[idx], y[idx]


def apply_sampler(X: np.ndarray, y: np.ndarray, sampler_name: str) -> tuple[np.ndarray, np.ndarray]:
    if sampler_name == "Original":
        return X, y
    if sampler_name == "SMOTE":
        return SMOTE(sampling_strategy="auto", k_neighbors=5, random_state=RANDOM_STATE).fit_resample(X, y)
    if sampler_name == "ADASYN":
        return ADASYN(sampling_strategy="auto", n_neighbors=5, random_state=RANDOM_STATE).fit_resample(X, y)
    raise ValueError(f"Unknown sampler: {sampler_name}")


def build_model(algo_name: str, sampler_name: str, y_train_for_weight: np.ndarray):
    use_balance = sampler_name == "Original"
    pos = max(int((y_train_for_weight == 1).sum()), 1)
    neg = int((y_train_for_weight == 0).sum())
    spw = neg / pos if use_balance else 1.0
    cw = "balanced" if use_balance else None

    if algo_name == "Logistic Regression":
        return LogisticRegression(C=1.0, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE)
    if algo_name == "Decision Tree":
        return DecisionTreeClassifier(
            criterion="gini", max_depth=8, min_samples_leaf=5, class_weight=cw, random_state=RANDOM_STATE
        )
    if algo_name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    if algo_name == "Gaussian Naive Bayes":
        return GaussianNB(var_smoothing=1e-9)
    if algo_name == "SVM":
        return SVC(C=1.0, kernel="rbf", gamma="scale", class_weight=cw, random_state=RANDOM_STATE)
    if algo_name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-4,
            batch_size=256,
            max_iter=30,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )
    if algo_name == "Random Forest":
        rf_cw = "balanced_subsample" if use_balance else None
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=2,
            class_weight=rf_cw,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if algo_name == "AdaBoost":
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
            n_estimators=100,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        )
    if algo_name == "XGBoost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if algo_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight=cw,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    raise ValueError(f"Unknown algorithm: {algo_name}")


ALGORITHMS = [
    "Logistic Regression",
    "Decision Tree",
    "KNN",
    "Gaussian Naive Bayes",
    "SVM",
    "MLP",
    "Random Forest",
    "AdaBoost",
    "XGBoost",
    "LightGBM",
]
SAMPLERS = ["Original", "SMOTE", "ADASYN"]


def plot_baseline_30(df_res: pd.DataFrame) -> None:
    # 1) Grouped horizontal bar chart for PR-AUC & F1
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    order = (
        df_res.groupby("Algorithm")["PR_AUC"].max().sort_values(ascending=True).index.tolist()
    )
    palette = {"Original": "#2E86AB", "SMOTE": "#F6AE2D", "ADASYN": "#E94F37"}

    for ax, metric, title in [
        (axes[0], "PR_AUC", "PR-AUC (Average Precision)"),
        (axes[1], "F1", "F1-Score (Fraud Class)"),
    ]:
        sns.barplot(
            data=df_res,
            y="Algorithm",
            x=metric,
            hue="Sampler",
            order=order,
            palette=palette,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlim(0, 1.0)
        ax.set_xlabel(metric, fontsize=11)
        ax.set_ylabel("" if metric == "F1" else "Algorithm", fontsize=11)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend_.remove()
    axes[1].legend_.remove()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99), fontsize=11)
    fig.suptitle("30 組模型效能比較（10 演算法 × 原始 / SMOTE / ADASYN）", fontsize=15, fontweight="bold", y=1.04)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(RESULTS_DIR / "comparison_30_models.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) Heatmap for PR-AUC, F1, Recall, Precision
    metrics = ["PR_AUC", "F1", "Recall", "Precision"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    algo_order_desc = order[::-1]
    for ax, metric in zip(axes.ravel(), metrics):
        piv = df_res.pivot(index="Algorithm", columns="Sampler", values=metric)
        piv = piv.reindex(index=algo_order_desc, columns=SAMPLERS)
        sns.heatmap(
            piv, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0, vmax=1,
            linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax
        )
        ax.set_title(f"{metric} 熱力圖", fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("30 組模型多指標熱力圖", fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(RESULTS_DIR / "comparison_30_pr_auc_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_top5(top5_curves: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for label, y_true, y_score in top5_curves:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_val = roc_auc_score(y_true, y_score)
        axes[0].plot(fpr, tpr, lw=2, label=f"{label} (AUC={roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_true, y_score)
        pr_val = average_precision_score(y_true, y_score)
        axes[1].plot(rec, prec, lw=2, label=f"{label} (AP={pr_val:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title("前 5 名模型 ROC 曲線", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("前 5 名模型 Precision-Recall 曲線", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5, loc="lower left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_pr_curves_top5.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dr_comparison(df_dr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    dr_order = ["None (Full)", "PCA (10D)", "t-SNE (2D)*", "UMAP (10D)"]
    palette = {"None (Full)": "#1D3557", "PCA (10D)": "#457B9D", "t-SNE (2D)*": "#E76F51", "UMAP (10D)": "#2A9D8F"}

    for ax, metric, title in [
        (axes[0], "PR_AUC", "PR-AUC 比較"),
        (axes[1], "F1", "F1-Score 比較"),
        (axes[2], "Recall", "Recall 比較"),
    ]:
        sns.barplot(
            data=df_dr,
            x="ModelLabel",
            y=metric,
            hue="DR_Method",
            hue_order=dr_order,
            palette=palette,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2, rotation=90)

    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        ax.legend_.remove()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.99), fontsize=11)
    fig.suptitle("進階模型：前 3 名最佳演算法搭配降維方法比較\n（*t-SNE 無 .transform()，以抽樣聯合嵌入評估）",
                 fontsize=14, fontweight="bold", y=1.06)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(RESULTS_DIR / "comparison_dr_models.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dr_2d_visualization(X_train_scaled: np.ndarray, y_train: np.ndarray) -> None:
    X_viz, y_viz = subsample_keep_all_fraud(X_train_scaled, y_train, VIZ_NORMAL, random_state=RANDOM_STATE)
    print(f"[Viz] 2D projection on {len(X_viz)} train samples (normal={(y_viz==0).sum()}, fraud={(y_viz==1).sum()})...")

    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_viz)
    tsne_2d = TSNE(
        n_components=2, perplexity=30, init="pca", learning_rate="auto", max_iter=1000, random_state=RANDOM_STATE
    ).fit_transform(X_viz)
    umap_2d = umap.UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1, random_state=RANDOM_STATE
    ).fit_transform(X_viz)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, emb, title in [
        (axes[0], pca_2d, "PCA 2D"),
        (axes[1], tsne_2d, "t-SNE 2D"),
        (axes[2], umap_2d, "UMAP 2D"),
    ]:
        ax.scatter(emb[y_viz == 0, 0], emb[y_viz == 0, 1], s=6, alpha=0.35, c="#3A86FF", label="Normal (0)")
        ax.scatter(emb[y_viz == 1, 0], emb[y_viz == 1, 1], s=14, alpha=0.85, c="#FF006E", label="Fraud (1)")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.2)

    fig.suptitle(f"訓練集降維 2D 視覺化比較（Normal={VIZ_NORMAL:,} + Fraud={(y_viz==1).sum()}）",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(RESULTS_DIR / "dr_2d_visualization.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    configure_chinese_font()

    print("=== 1. Loading & Splitting creditcard.csv ===")
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].values.astype(np.float32)
    y = df["Class"].values.astype(np.int32)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Total: {len(df):,} | Train: {len(X_train_raw):,} (fraud={y_train.sum()}) | Test: {len(X_test_raw):,} (fraud={y_test.sum()})")

    # Fit scaler strictly on training set
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Precompute full resampled datasets once
    print("\n=== 2. Preparing Full Resampled Training Sets (SMOTE / ADASYN) ===")
    full_datasets = {"Original": (X_train_scaled, y_train)}
    for s in ["SMOTE", "ADASYN"]:
        t0 = time.perf_counter()
        X_res, y_res = apply_sampler(X_train_scaled, y_train, s)
        full_datasets[s] = (X_res, y_res)
        print(f"  Full {s}: shape={X_res.shape}, pos={y_res.sum():,}, neg={(y_res==0).sum():,} ({time.perf_counter()-t0:.2f}s)")

    # Precompute subsampled resampled datasets for KNN and SVM
    sub_datasets: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for algo_sub, n_norm in SUBSAMPLE_CONFIG.items():
        X_sub, y_sub = subsample_keep_all_fraud(X_train_scaled, y_train, n_norm, random_state=RANDOM_STATE)
        sub_datasets[algo_sub] = {"Original": (X_sub, y_sub)}
        for s in ["SMOTE", "ADASYN"]:
            t0 = time.perf_counter()
            X_res, y_res = apply_sampler(X_sub, y_sub, s)
            sub_datasets[algo_sub][s] = (X_res, y_res)
            print(f"  Sub[{algo_sub}] {s}: base={len(X_sub):,} -> resampled={len(X_res):,} ({time.perf_counter()-t0:.2f}s)")

    # Stage 1: 30 models
    print("\n=== 3. Running Stage 1: 30 Models (10 Algorithms x 3 Samplers) ===")
    rows = []
    cached_scores: dict[tuple[str, str], np.ndarray] = {}
    best_model_obj = None
    best_model_key = None
    best_pr_auc = -1.0

    for algo in ALGORITHMS:
        is_sub = algo in SUBSAMPLE_CONFIG
        base_n = SUBSAMPLE_CONFIG[algo] + int(y_train.sum()) if is_sub else len(X_train_scaled)
        source_dict = sub_datasets[algo] if is_sub else full_datasets

        for sampler in SAMPLERS:
            X_tr, y_tr = source_dict[sampler]
            clf = build_model(algo, sampler, y_tr)

            t0 = time.perf_counter()
            clf.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = clf.predict(X_test_scaled)
            y_score = get_score(clf, X_test_scaled)
            pred_time = time.perf_counter() - t1

            metrics = evaluate_binary(y_test, y_pred, y_score)
            row = {
                "Algorithm": algo,
                "Sampler": sampler,
                "Train_Base_Rows": int(base_n),
                "Train_Used_Rows": int(len(X_tr)),
                "Subsampled": bool(is_sub),
                "Test_Rows": int(len(X_test_scaled)),
                **metrics,
                "Fit_Time_s": round(fit_time, 3),
                "Pred_Time_s": round(pred_time, 3),
            }
            rows.append(row)
            cached_scores[(algo, sampler)] = y_score

            print(
                f"  [{algo:21s} | {sampler:8s}] PR-AUC={metrics['PR_AUC']:.4f} "
                f"F1={metrics['F1']:.4f} Rec={metrics['Recall']:.4f} Prec={metrics['Precision']:.4f} "
                f"ROC={metrics['ROC_AUC']:.4f} | fit={fit_time:.2f}s pred={pred_time:.2f}s"
            )

            if metrics["PR_AUC"] > best_pr_auc:
                best_pr_auc = metrics["PR_AUC"]
                best_model_obj = clf
                best_model_key = (algo, sampler)

    df_30 = pd.DataFrame(rows).sort_values(by=["PR_AUC", "F1"], ascending=False).reset_index(drop=True)
    df_30.to_csv(RESULTS_DIR / "baseline_30_results.csv", index=False, encoding="utf-8-sig")

    # Save best Stage 1 model and scaler
    joblib.dump(scaler, RESULTS_DIR / "scaler.joblib")
    joblib.dump(best_model_obj, RESULTS_DIR / "best_model.joblib")

    # Top 5 curves
    top5_curves = []
    for _, r in df_30.head(5).iterrows():
        key = (r["Algorithm"], r["Sampler"])
        top5_curves.append((f"{r['Algorithm']} ({r['Sampler']})", y_test, cached_scores[key]))

    plot_baseline_30(df_30)
    plot_roc_pr_top5(top5_curves)

    # Select top 3 DISTINCT algorithms (each with its best sampler by PR-AUC)
    top3_df = df_30.drop_duplicates(subset=["Algorithm"], keep="first").head(3).reset_index(drop=True)
    print("\n=== 4. Top 3 Distinct Algorithms Selected for Dimensionality Reduction ===")
    print(top3_df[["Algorithm", "Sampler", "PR_AUC", "F1", "Recall", "Precision", "ROC_AUC"]].to_string(index=False))

    # Stage 2: Dimensionality Reduction (PCA, t-SNE, UMAP)
    print("\n=== 5. Preparing Dimensionality Reduction Embeddings ===")
    # PCA (inductive, fit strictly on full train set)
    t0 = time.perf_counter()
    pca = PCA(n_components=10, random_state=RANDOM_STATE)
    X_tr_pca_full = pca.fit_transform(X_train_scaled)
    X_te_pca = pca.transform(X_test_scaled)
    pca_var = float(pca.explained_variance_ratio_.sum())
    pca_fit_time = time.perf_counter() - t0
    print(f"  PCA(10D): fit+transform full train/test in {pca_fit_time:.2f}s | explained variance={pca_var:.4f}")

    # UMAP (inductive, fit on subsampled train keeping all fraud, transform full test)
    t0 = time.perf_counter()
    X_umap_base, y_umap_base = subsample_keep_all_fraud(
        X_train_scaled, y_train, UMAP_TRAIN_NORMAL, random_state=RANDOM_STATE
    )
    reducer_umap = umap.UMAP(
        n_components=10, n_neighbors=15, min_dist=0.1, random_state=RANDOM_STATE
    )
    X_tr_umap = reducer_umap.fit_transform(X_umap_base)
    X_te_umap = reducer_umap.transform(X_test_scaled)
    umap_fit_time = time.perf_counter() - t0
    print(f"  UMAP(10D): fit on {len(X_umap_base):,} train & transform {len(X_test_scaled):,} test in {umap_fit_time:.2f}s")

    # t-SNE (transductive only: sklearn TSNE has no .transform())
    t0 = time.perf_counter()
    X_tsne_tr_base, y_tsne_tr_base = subsample_keep_all_fraud(
        X_train_scaled, y_train, TSNE_TRAIN_NORMAL, random_state=RANDOM_STATE
    )
    X_tsne_te_base, y_tsne_te_base = subsample_keep_all_fraud(
        X_test_scaled, y_test, TSNE_TEST_NORMAL, random_state=RANDOM_STATE + 1
    )
    X_tsne_joint = np.vstack([X_tsne_tr_base, X_tsne_te_base])
    tsne = TSNE(
        n_components=2, perplexity=30, init="pca", learning_rate="auto", max_iter=1000, random_state=RANDOM_STATE
    )
    X_tsne_emb = tsne.fit_transform(X_tsne_joint)
    n_tr_tsne = len(X_tsne_tr_base)
    X_tr_tsne = X_tsne_emb[:n_tr_tsne]
    X_te_tsne = X_tsne_emb[n_tr_tsne:]
    tsne_fit_time = time.perf_counter() - t0
    print(f"  t-SNE(2D)*: joint transductive embed on {len(X_tsne_joint):,} rows (tr={n_tr_tsne:,}, te={len(X_tsne_te_base):,}) in {tsne_fit_time:.2f}s")

    # Prepare resampled versions inside DR space (strictly on train embeddings)
    pca_sets = {"Original": (X_tr_pca_full, y_train)}
    umap_sets = {"Original": (X_tr_umap, y_umap_base)}
    tsne_sets = {"Original": (X_tr_tsne, y_tsne_tr_base)}
    needed_samplers = set(top3_df["Sampler"].tolist())
    for s in needed_samplers:
        if s != "Original":
            pca_sets[s] = apply_sampler(X_tr_pca_full, y_train, s)
            umap_sets[s] = apply_sampler(X_tr_umap, y_umap_base, s)
            tsne_sets[s] = apply_sampler(X_tr_tsne, y_tsne_tr_base, s)

    print("\n=== 6. Running Stage 2: Top 3 Models x (None, PCA, t-SNE, UMAP) ===")
    dr_rows = []
    for _, r in top3_df.iterrows():
        algo = r["Algorithm"]
        sampler = r["Sampler"]
        model_label = f"{algo}\n({sampler})"

        # Record None (Full) directly from Stage 1
        dr_rows.append({
            "Algorithm": algo,
            "Sampler": sampler,
            "ModelLabel": model_label,
            "DR_Method": "None (Full)",
            "Dims": X_train_scaled.shape[1],
            "Train_Base_Rows": int(r["Train_Base_Rows"]),
            "Train_Used_Rows": int(r["Train_Used_Rows"]),
            "Test_Rows": int(r["Test_Rows"]),
            "Inductive": True,
            "Accuracy": float(r["Accuracy"]),
            "Precision": float(r["Precision"]),
            "Recall": float(r["Recall"]),
            "F1": float(r["F1"]),
            "ROC_AUC": float(r["ROC_AUC"]),
            "PR_AUC": float(r["PR_AUC"]),
            "TP": int(r["TP"]),
            "FP": int(r["FP"]),
            "FN": int(r["FN"]),
            "TN": int(r["TN"]),
            "DR_Time_s": 0.0,
            "Fit_Time_s": float(r["Fit_Time_s"]),
            "Pred_Time_s": float(r["Pred_Time_s"]),
        })

        configs = [
            ("PCA (10D)", 10, pca_sets[sampler], X_te_pca, y_test, len(X_train_scaled), True, pca_fit_time),
            ("t-SNE (2D)*", 2, tsne_sets[sampler], X_te_tsne, y_tsne_te_base, len(X_tsne_tr_base), False, tsne_fit_time),
            ("UMAP (10D)", 10, umap_sets[sampler], X_te_umap, y_test, len(X_umap_base), True, umap_fit_time),
        ]
        for dr_name, dims, (X_tr_d, y_tr_d), X_te_d, y_te_d, base_rows, inductive, dr_time in configs:
            clf = build_model(algo, sampler, y_tr_d)
            t0 = time.perf_counter()
            clf.fit(X_tr_d, y_tr_d)
            fit_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            y_pred = clf.predict(X_te_d)
            y_score = get_score(clf, X_te_d)
            pred_t = time.perf_counter() - t1
            metrics = evaluate_binary(y_te_d, y_pred, y_score)

            dr_rows.append({
                "Algorithm": algo,
                "Sampler": sampler,
                "ModelLabel": model_label,
                "DR_Method": dr_name,
                "Dims": dims,
                "Train_Base_Rows": int(base_rows),
                "Train_Used_Rows": int(len(X_tr_d)),
                "Test_Rows": int(len(X_te_d)),
                "Inductive": bool(inductive),
                **metrics,
                "DR_Time_s": round(dr_time, 3),
                "Fit_Time_s": round(fit_t, 3),
                "Pred_Time_s": round(pred_t, 3),
            })
            print(
                f"  [{algo:14s} ({sampler:8s}) | {dr_name:11s}] PR-AUC={metrics['PR_AUC']:.4f} "
                f"F1={metrics['F1']:.4f} Rec={metrics['Recall']:.4f} Prec={metrics['Precision']:.4f} "
                f"ROC={metrics['ROC_AUC']:.4f} | fit={fit_t:.2f}s"
            )

    df_dr = pd.DataFrame(dr_rows)
    df_dr.to_csv(RESULTS_DIR / "dr_comparison_results.csv", index=False, encoding="utf-8-sig")

    plot_dr_comparison(df_dr)
    plot_dr_2d_visualization(X_train_scaled, y_train)

    best_meta = {
        "best_stage1_algorithm": best_model_key[0],
        "best_stage1_sampler": best_model_key[1],
        "best_stage1_pr_auc": round(float(best_pr_auc), 6),
        "best_stage1_row": df_30.iloc[0].to_dict(),
        "pca_10d_explained_variance": round(pca_var, 6),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train_raw)),
        "train_fraud": int(y_train.sum()),
        "test_rows": int(len(X_test_raw)),
        "test_fraud": int(y_test.sum()),
        "subsample_config": {
            "KNN_train_normal": SUBSAMPLE_CONFIG["KNN"],
            "SVM_train_normal": SUBSAMPLE_CONFIG["SVM"],
            "UMAP_train_normal": UMAP_TRAIN_NORMAL,
            "TSNE_train_normal": TSNE_TRAIN_NORMAL,
            "TSNE_test_normal": TSNE_TEST_NORMAL,
            "VIZ_train_normal": VIZ_NORMAL,
        },
        "feature_cols": feature_cols,
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
    }
    (RESULTS_DIR / "best_model_info.json").write_text(
        json.dumps(best_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n=== ALL DONE in {time.perf_counter() - t_all:.1f}s ===")
    print(f"Best Stage 1 model: {best_model_key[0]} ({best_model_key[1]}) | PR-AUC={best_pr_auc:.4f}")
    print(f"Outputs saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

"""信用卡異常偵測 Gradio 網站介面.

啟動方式：
    python app_gradio.py
預設網址：http://127.0.0.1:7860
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

MODEL_INFO_PATH = RESULTS_DIR / "best_model_info.json"
BASELINE_CSV = RESULTS_DIR / "baseline_30_results.csv"
DR_CSV = RESULTS_DIR / "dr_comparison_results.csv"
REPORT_MD = RESULTS_DIR / "experiment_summary.md"
SAMPLES_JSON = RESULTS_DIR / "sample_transactions.json"
SCALER_PATH = RESULTS_DIR / "scaler.joblib"
MODEL_PATH = RESULTS_DIR / "best_model.joblib"

# 載入實驗數據與最佳模型
model_info: dict = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
FEATURE_COLS: list[str] = model_info["feature_cols"]
scaler = joblib.load(SCALER_PATH)
model = joblib.load(MODEL_PATH)

baseline_df = pd.read_csv(BASELINE_CSV)
dr_df = pd.read_csv(DR_CSV)
dr_df["ModelLabel"] = dr_df["ModelLabel"].astype(str).str.replace("\n", " ", regex=False)

samples_data: dict = json.loads(SAMPLES_JSON.read_text(encoding="utf-8")) if SAMPLES_JSON.exists() else {}

BASELINE_DISPLAY_COLS = [
    "Algorithm", "Sampler", "Train_Used_Rows", "Test_Rows",
    "PR_AUC", "F1", "Recall", "Precision", "ROC_AUC",
    "TP", "FP", "FN", "Fit_Time_s", "Pred_Time_s",
]
DR_DISPLAY_COLS = [
    "Algorithm", "Sampler", "DR_Method", "Dims",
    "Train_Used_Rows", "Test_Rows", "Inductive",
    "PR_AUC", "F1", "Recall", "Precision", "ROC_AUC",
    "DR_Time_s", "Fit_Time_s",
]

# 整理顯示用摘要報告（移除 Markdown 圖片嵌入避免路徑解析失敗，圖表集中於「視覺化圖表」分頁）
raw_report = REPORT_MD.read_text(encoding="utf-8")
report_clean = re.sub(r"!\[[^\]]*\]\([^)]+\)\s*", "", raw_report)


def format_baseline(sampler: str) -> pd.DataFrame:
    df = baseline_df[BASELINE_DISPLAY_COLS].copy()
    if sampler != "全部":
        df = df[df["Sampler"] == sampler]
    for col in ["PR_AUC", "F1", "Recall", "Precision", "ROC_AUC"]:
        df[col] = df[col].round(4)
    return df.reset_index(drop=True)


def format_dr() -> pd.DataFrame:
    df = dr_df[DR_DISPLAY_COLS].copy()
    for col in ["PR_AUC", "F1", "Recall", "Precision", "ROC_AUC"]:
        df[col] = df[col].round(4)
    return df.reset_index(drop=True)


def load_sample(kind: str) -> list[float]:
    key = "normal_sample" if kind == "normal" else "fraud_sample"
    feats = samples_data.get(key, {}).get("features", {})
    return [float(feats.get(col, 0.0)) for col in FEATURE_COLS]


def predict_transaction(threshold: float, *feature_values: float):
    values = np.array([[float(v if v is not None else 0.0) for v in feature_values]], dtype=np.float32)
    X_scaled = scaler.transform(values)
    fraud_prob = float(model.predict_proba(X_scaled)[0, 1])
    normal_prob = 1.0 - fraud_prob
    is_fraud = fraud_prob >= float(threshold)

    if fraud_prob >= 0.8:
        risk = "高風險"
    elif fraud_prob >= 0.4:
        risk = "中風險"
    else:
        risk = "低風險"

    verdict = "⚠️ 偵測為盜刷交易（Class = 1）" if is_fraud else "✅ 判定為正常交易（Class = 0）"
    detail = (
        f"### {verdict}\n"
        f"- **使用模型**：`{model_info['best_stage1_algorithm']} ({model_info['best_stage1_sampler']})`\n"
        f"- **盜刷機率**：**`{fraud_prob * 100:.2f}%`**（門檻：`{threshold:.2f}`）\n"
        f"- **風險等級**：**{risk}**"
    )
    prob_dict = {"正常交易 (0)": normal_prob, "盜刷交易 (1)": fraud_prob}
    return detail, prob_dict


best_row = model_info["best_stage1_row"]
HEADER_MD = f"""
# 信用卡異常偵測系統

使用 `creditcard.csv`（284,807 筆交易、盜刷率 0.1727%）完成 **30 組分類與重採樣模型實驗** 與 **PCA / t-SNE / UMAP 降維比較**。

| 最佳模型 | PR-AUC | F1-Score | ROC-AUC | Recall | Precision | 推論時間 (56,962 筆) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **{model_info['best_stage1_algorithm']} ({model_info['best_stage1_sampler']})** | **{best_row['PR_AUC']:.4f}** | **{best_row['F1']:.4f}** | **{best_row['ROC_AUC']:.4f}** | **{best_row['Recall']:.4f}** | **{best_row['Precision']:.4f}** | **{best_row['Pred_Time_s']:.3f}s** |
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="信用卡異常偵測系統") as demo:
        gr.Markdown(HEADER_MD)

        with gr.Tabs():
            with gr.Tab("專案總覽與報告"):
                gr.Markdown(report_clean)

            with gr.Tab("30 組模型比較"):
                sampler_filter = gr.Dropdown(
                    choices=["全部", "Original", "SMOTE", "ADASYN"],
                    value="全部",
                    label="篩選資料策略（Sampler）",
                )
                baseline_table = gr.Dataframe(
                    value=format_baseline("全部"),
                    interactive=False,
                    wrap=True,
                )
                sampler_filter.change(
                    fn=format_baseline,
                    inputs=sampler_filter,
                    outputs=baseline_table,
                )

            with gr.Tab("降維前後比較"):
                gr.Markdown(
                    "挑選第一階段各演算法表現最佳的前 3 名（**MLP Original**、**XGBoost Original**、**Random Forest SMOTE**），"
                    "比較原始 30 維與 **PCA (10D)**、**t-SNE (2D)\\***、**UMAP (10D)**。\n\n"
                    "> \\* `sklearn` 版 `t-SNE` 不支援 `.transform()`，採抽樣聯合嵌入，僅供離線比較。"
                )
                gr.Dataframe(
                    value=format_dr(),
                    interactive=False,
                    wrap=True,
                )

            with gr.Tab("視覺化圖表"):
                with gr.Row():
                    gr.Image(
                        value=str(RESULTS_DIR / "comparison_30_models.png"),
                        label="30 組模型效能比較（PR-AUC / F1）",
                    )
                    gr.Image(
                        value=str(RESULTS_DIR / "comparison_30_pr_auc_heatmap.png"),
                        label="30 組模型多指標熱力圖",
                    )
                with gr.Row():
                    gr.Image(
                        value=str(RESULTS_DIR / "roc_pr_curves_top5.png"),
                        label="前 5 名模型 ROC / PR 曲線",
                    )
                    gr.Image(
                        value=str(RESULTS_DIR / "comparison_dr_models.png"),
                        label="降維前後效能比較",
                    )
                gr.Image(
                    value=str(RESULTS_DIR / "dr_2d_visualization.png"),
                    label="訓練集降維 2D 視覺化比較（PCA / t-SNE / UMAP）",
                )

            with gr.Tab("單筆交易偵測測試"):
                gr.Markdown(
                    "使用已訓練儲存的最佳模型 **`MLP (Original)`** 與 **`StandardScaler`** 進行即時單筆盜刷風險預測。"
                    "可先點擊下方按鈕載入測試集真實交易範例。"
                )
                with gr.Row():
                    btn_load_normal = gr.Button("載入正常交易範例 (Class=0)")
                    btn_load_fraud = gr.Button("載入盜刷交易範例 (Class=1)", variant="secondary")
                    threshold_slider = gr.Slider(
                        minimum=0.05,
                        maximum=0.95,
                        value=0.50,
                        step=0.01,
                        label="判定門檻（Threshold）",
                    )

                feature_inputs: list[gr.Number] = []
                with gr.Accordion("交易特徵輸入（共 30 維：Time, V1–V28, Amount）", open=True):
                    for row_start in range(0, len(FEATURE_COLS), 6):
                        with gr.Row():
                            for col_name in FEATURE_COLS[row_start : row_start + 6]:
                                num = gr.Number(value=0.0, label=col_name, precision=6)
                                feature_inputs.append(num)

                btn_predict = gr.Button("開始預測", variant="primary")
                with gr.Row():
                    result_md = gr.Markdown("請載入範例或輸入特徵後點擊「開始預測」。")
                    result_label = gr.Label(num_top_classes=2, label="類別機率")

                btn_load_normal.click(fn=lambda: load_sample("normal"), outputs=feature_inputs)
                btn_load_fraud.click(fn=lambda: load_sample("fraud"), outputs=feature_inputs)
                btn_predict.click(
                    fn=predict_transaction,
                    inputs=[threshold_slider, *feature_inputs],
                    outputs=[result_md, result_label],
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(),
        allowed_paths=[str(RESULTS_DIR)],
    )

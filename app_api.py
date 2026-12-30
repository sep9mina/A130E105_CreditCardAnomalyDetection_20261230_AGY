"""信用卡異常偵測 FastAPI 服務.

啟動方式：
    python -m uvicorn app_api:app --host 127.0.0.1 --port 8000
或：
    python app_api.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# 載入實驗結果與最佳模型
MODEL_INFO_PATH = RESULTS_DIR / "best_model_info.json"
BASELINE_CSV = RESULTS_DIR / "baseline_30_results.csv"
DR_CSV = RESULTS_DIR / "dr_comparison_results.csv"
REPORT_MD = RESULTS_DIR / "experiment_summary.md"
SAMPLES_JSON = RESULTS_DIR / "sample_transactions.json"
SCALER_PATH = RESULTS_DIR / "scaler.joblib"
MODEL_PATH = RESULTS_DIR / "best_model.joblib"

CHART_FILES = {
    "comparison_30_models.png",
    "comparison_30_pr_auc_heatmap.png",
    "roc_pr_curves_top5.png",
    "comparison_dr_models.png",
    "dr_2d_visualization.png",
}

model_info: dict = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
FEATURE_COLS: list[str] = model_info["feature_cols"]

scaler = joblib.load(SCALER_PATH)
model = joblib.load(MODEL_PATH)
baseline_df = pd.read_csv(BASELINE_CSV)
dr_df = pd.read_csv(DR_CSV)
samples_data: dict = json.loads(SAMPLES_JSON.read_text(encoding="utf-8")) if SAMPLES_JSON.exists() else {}

app = FastAPI(
    title="信用卡異常偵測 API",
    description="提供 30 組模型結果、降維比較、圖表報告查詢，以及最佳模型（MLP Original）單筆交易盜刷預測服務。",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TransactionRequest(BaseModel):
    Time: float = Field(0.0, description="距離第一筆交易經過的秒數")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    Amount: float = Field(0.0, description="交易金額")
    threshold: float = Field(0.5, ge=0.01, le=0.99, description="判定為盜刷之機率門檻")


class PredictionResponse(BaseModel):
    model_name: str
    prediction: int
    label: str
    fraud_probability: float
    normal_probability: float
    threshold: float
    risk_level: str


def classify_risk(prob: float) -> str:
    if prob >= 0.8:
        return "高風險"
    if prob >= 0.4:
        return "中風險"
    return "低風險"


@app.get("/")
def root() -> dict:
    return {
        "service": "信用卡異常偵測 FastAPI 服務",
        "docs": "/docs",
        "best_model": f"{model_info['best_stage1_algorithm']} ({model_info['best_stage1_sampler']})",
        "endpoints": [
            "/health",
            "/api/model-info",
            "/api/results/baseline",
            "/api/results/dr",
            "/api/report",
            "/api/charts",
            "/api/charts/{filename}",
            "/api/samples",
            "/api/predict",
        ],
    }


@app.get("/health")
def health() -> dict:
    row = model_info["best_stage1_row"]
    return {
        "status": "ok",
        "model": f"{model_info['best_stage1_algorithm']} ({model_info['best_stage1_sampler']})",
        "pr_auc": round(float(row["PR_AUC"]), 4),
        "f1": round(float(row["F1"]), 4),
        "roc_auc": round(float(row["ROC_AUC"]), 4),
    }


@app.get("/api/model-info")
def get_model_info() -> dict:
    return model_info


@app.get("/api/results/baseline")
def get_baseline_results(
    sampler: Optional[str] = Query(None, description="篩選資料策略：Original / SMOTE / ADASYN"),
    top_n: Optional[int] = Query(None, ge=1, le=30, description="僅回傳前 N 名"),
) -> dict:
    df = baseline_df.copy()
    if sampler:
        df = df[df["Sampler"].str.lower() == sampler.lower()]
    if top_n:
        df = df.head(top_n)
    return {"count": int(len(df)), "results": df.to_dict(orient="records")}


@app.get("/api/results/dr")
def get_dr_results() -> dict:
    df = dr_df.copy()
    df["ModelLabel"] = df["ModelLabel"].astype(str).str.replace("\n", " ", regex=False)
    return {"count": int(len(df)), "results": df.to_dict(orient="records")}


@app.get("/api/report", response_class=PlainTextResponse)
def get_report() -> str:
    if not REPORT_MD.exists():
        raise HTTPException(status_code=404, detail="找不到摘要報告檔案")
    return REPORT_MD.read_text(encoding="utf-8")


@app.get("/api/charts")
def list_charts() -> dict:
    available = [name for name in sorted(CHART_FILES) if (RESULTS_DIR / name).exists()]
    return {"charts": [{"filename": name, "url": f"/api/charts/{name}"} for name in available]}


@app.get("/api/charts/{filename}")
def get_chart(filename: str) -> FileResponse:
    if filename not in CHART_FILES:
        raise HTTPException(status_code=404, detail="找不到指定的圖表檔案")
    path = RESULTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="圖表檔案不存在")
    return FileResponse(path, media_type="image/png")


@app.get("/api/samples")
def get_samples() -> dict:
    return samples_data


@app.post("/api/predict", response_model=PredictionResponse)
def predict(tx: TransactionRequest) -> PredictionResponse:
    payload = tx.model_dump()
    threshold = float(payload.pop("threshold"))
    values = np.array([[float(payload[col]) for col in FEATURE_COLS]], dtype=np.float32)
    X_scaled = scaler.transform(values)

    fraud_prob = float(model.predict_proba(X_scaled)[0, 1])
    pred = 1 if fraud_prob >= threshold else 0

    return PredictionResponse(
        model_name=f"{model_info['best_stage1_algorithm']} ({model_info['best_stage1_sampler']})",
        prediction=pred,
        label="盜刷交易（異常）" if pred == 1 else "正常交易",
        fraud_probability=round(fraud_prob, 6),
        normal_probability=round(1.0 - fraud_prob, 6),
        threshold=threshold,
        risk_level=classify_risk(fraud_prob),
    )


if __name__ == "__main__":
    uvicorn.run("app_api:app", host="127.0.0.1", port=8000, reload=False)

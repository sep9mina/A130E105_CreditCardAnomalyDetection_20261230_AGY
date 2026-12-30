"""Generate Project Presentation (40-slide 4:3 High-Tech PPTX) and Full Word Report (DOCX).

Outputs:
- A130E105_CreditCardAnomalyDetection_20261230_AGY.pptx
- A130E105_CreditCardAnomalyDetection_20261230_AGY.docx
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches as DocInches
from docx.shared import Pt as DocPt
from docx.shared import RGBColor as DocRGB
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
ALGO_DIR = BASE_DIR / "algorithms"

PPTX_PATH = BASE_DIR / "A130E105_CreditCardAnomalyDetection_20261230_AGY.pptx"
DOCX_PATH = BASE_DIR / "A130E105_CreditCardAnomalyDetection_20261230_AGY.docx"

FONT_NAME = "Microsoft JhengHei"

# High-tech Dark Palette for PPTX
BG_DARK = RGBColor(0x0B, 0x12, 0x20)
BG_DEEP = RGBColor(0x07, 0x0D, 0x19)
CARD_BG = RGBColor(0x13, 0x1E, 0x33)
CARD_BORDER = RGBColor(0x1E, 0x3A, 0x5F)
CYAN = RGBColor(0x00, 0xD4, 0xFF)
MINT = RGBColor(0x2C, 0xEA, 0xA3)
AMBER = RGBColor(0xFB, 0xBF, 0x24)
CORAL = RGBColor(0xFF, 0x5C, 0x77)
TEXT_LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
TEXT_MUTED = RGBColor(0x94, 0xA3, 0xB8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NAVY_DOC = DocRGB(0x0F, 0x2A, 0x4A)
TEAL_DOC = DocRGB(0x02, 0x84, 0xC7)
TEXT_DOC = DocRGB(0x1E, 0x29, 0x3B)
MUTED_DOC = DocRGB(0x64, 0x74, 0x8B)

TOTAL_SLIDES = 40

# Load real project data
df_30 = pd.read_csv(RESULTS_DIR / "baseline_30_results.csv")
df_dr = pd.read_csv(RESULTS_DIR / "dr_comparison_results.csv")
df_dr["ModelLabel"] = df_dr["ModelLabel"].astype(str).str.replace("\n", " ", regex=False)
model_info = json.loads((RESULTS_DIR / "best_model_info.json").read_text(encoding="utf-8"))
samples = json.loads((RESULTS_DIR / "sample_transactions.json").read_text(encoding="utf-8"))
best_row = model_info["best_stage1_row"]


def get_algo_rows(algo: str) -> dict[str, dict]:
    sub = df_30[df_30["Algorithm"] == algo]
    return {r["Sampler"]: r.to_dict() for _, r in sub.iterrows()}


# ---------------------------------------------------------------------------
# PPTX Helper Functions
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_run_font(run, size_pt: float, color: RGBColor = TEXT_LIGHT, bold: bool = False) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        rPr.append(ea)
    ea.set("typeface", FONT_NAME)


def add_rect(slide, x, y, w, h, fill_color: RGBColor, border_color: RGBColor | None = None,
             border_pt: float = 1.0, rounded: bool = False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(slide, x, y, w, h, text: str, size_pt: float = 18, color: RGBColor = TEXT_LIGHT,
                bold: bool = False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    set_run_font(r, size_pt, color, bold)
    return tb


def add_bullets(slide, x, y, w, h, items: list[str], size_pt: float = 18,
                color: RGBColor = TEXT_LIGHT, space_after: float = 8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.22
        r_dot = p.add_run()
        r_dot.text = "▸ "
        set_run_font(r_dot, size_pt, CYAN, bold=True)
        r = p.add_run()
        r.text = item
        set_run_font(r, size_pt, color, bold=False)
    return tb


def add_header_footer(slide, title: str, slide_num: int, section: str = "") -> None:
    set_slide_bg(slide, BG_DARK)
    # Top accent bar
    add_rect(slide, 0, 0, 10.0, 0.08, CYAN)
    # Subtle side corner tech strip
    add_rect(slide, 0, 0.08, 0.10, 0.92, RGBColor(0x02, 0x84, 0xC7))
    # Title (28 pt per Task.md)
    add_textbox(slide, 0.35, 0.22, 8.8, 0.62, title, size_pt=28, color=WHITE, bold=True)
    if section:
        add_textbox(slide, 0.35, 0.80, 7.5, 0.32, section, size_pt=13, color=CYAN, bold=False)
    # Divider line
    add_rect(slide, 0.35, 1.13, 9.3, 0.025, CARD_BORDER)
    # Footer
    add_rect(slide, 0.35, 7.05, 9.3, 0.015, CARD_BORDER)
    add_textbox(slide, 0.35, 7.09, 7.5, 0.3,
                "A130E105 ｜ 信用卡異常偵測專案成果報告 ｜ 2026-12-30",
                size_pt=11, color=TEXT_MUTED)
    add_textbox(slide, 8.3, 7.09, 1.35, 0.3,
                f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
                size_pt=11, color=CYAN, bold=True, align=PP_ALIGN.RIGHT)


def add_kpi_card(slide, x, y, w, h, label: str, value: str, accent: RGBColor = CYAN, sub: str = "") -> None:
    add_rect(slide, x, y, w, h, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_rect(slide, x + 0.02, y, w - 0.04, 0.06, accent)
    add_textbox(slide, x + 0.12, y + 0.14, w - 0.24, 0.34, label, size_pt=14, color=TEXT_MUTED, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(slide, x + 0.08, y + 0.45, w - 0.16, 0.56, value, size_pt=24, color=accent, bold=True, align=PP_ALIGN.CENTER)
    if sub:
        add_textbox(slide, x + 0.08, y + 0.98, w - 0.16, 0.3, sub, size_pt=11, color=TEXT_LIGHT, align=PP_ALIGN.CENTER)


def add_ppt_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]],
                  col_widths: list[float] | None = None, font_size: float = 12.5,
                  highlight_row: int | None = None) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)

    # Header row
    for c, h_text in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x0E, 0x3A, 0x5C)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        set_run_font(r, font_size, WHITE, bold=True)

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        is_hl = highlight_row is not None and r_idx == highlight_row
        bg_c = RGBColor(0x16, 0x34, 0x4A) if is_hl else (CARD_BG if r_idx % 2 == 0 else RGBColor(0x0F, 0x18, 0x29))
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            txt_c = MINT if (is_hl and c_idx in (0, 1)) else TEXT_LIGHT
            set_run_font(r, font_size, txt_c, bold=is_hl)


def add_chart_framed(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> None:
    """Place PNG centered within bounding box on a crisp white rounded panel."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    pw, ph = iw * ratio, ih * ratio
    px = x + (max_w - pw) / 2
    py = y + (max_h - ph) / 2
    add_rect(slide, px - 0.10, py - 0.08, pw + 0.20, ph + 0.16, WHITE, CYAN, 1.2, rounded=True)
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))


def make_section_slide(prs: Presentation, slide_num: int, tag: str, title: str, subtitle: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_DEEP)
    add_rect(slide, 0, 0, 0.28, 7.5, CYAN)
    add_rect(slide, 0.28, 0, 0.08, 7.5, RGBColor(0x02, 0x84, 0xC7))
    add_rect(slide, 1.0, 2.35, 2.2, 0.06, MINT)
    add_textbox(slide, 1.0, 1.85, 7.5, 0.45, tag, size_pt=18, color=CYAN, bold=True)
    add_textbox(slide, 1.0, 2.6, 8.2, 1.35, title, size_pt=32, color=WHITE, bold=True)
    add_textbox(slide, 1.0, 4.05, 8.0, 0.9, subtitle, size_pt=20, color=TEXT_MUTED)
    add_textbox(slide, 8.3, 6.95, 1.35, 0.35, f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
                size_pt=12, color=CYAN, bold=True, align=PP_ALIGN.RIGHT)


def make_algo_slide(prs: Presentation, slide_num: int, idx_label: str, algo_key: str,
                    display_name: str, category: str, principles: list[str],
                    pros_cons: list[str], note: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, f"{idx_label} {display_name}", slide_num, f"基本分類演算法 ｜ {category}")

    # Top-left: Core Principle card
    add_rect(slide, 0.35, 1.35, 4.55, 2.55, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(slide, 0.55, 1.48, 4.1, 0.42, "核心原理", size_pt=22, color=CYAN, bold=True)
    add_bullets(slide, 0.50, 1.98, 4.25, 1.82, principles, size_pt=18, space_after=6)

    # Top-right: Pros/Cons card
    add_rect(slide, 5.10, 1.35, 4.55, 2.55, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(slide, 5.30, 1.48, 4.1, 0.42, "優缺點與實務要點", size_pt=22, color=MINT, bold=True)
    add_bullets(slide, 5.25, 1.98, 4.25, 1.82, pros_cons, size_pt=18, space_after=6)

    # Bottom: Actual 3-sampler result table
    add_textbox(slide, 0.35, 4.08, 9.0, 0.42, "本專案實測績效（測試集 56,962 筆）", size_pt=22, color=AMBER, bold=True)
    rmap = get_algo_rows(algo_key)
    rows = []
    best_s = max(["Original", "SMOTE", "ADASYN"], key=lambda s: rmap[s]["PR_AUC"])
    best_idx = 0
    for i, s in enumerate(["Original", "SMOTE", "ADASYN"]):
        r = rmap[s]
        if s == best_s:
            best_idx = i
        rows.append([
            s,
            f"{int(r['Train_Used_Rows']):,}",
            f"{r['PR_AUC']:.4f}",
            f"{r['F1']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['Precision']:.4f}",
            f"{r['ROC_AUC']:.4f}",
            f"{r['Fit_Time_s']:.2f}s",
        ])
    add_ppt_table(
        slide, 0.35, 4.56, 9.3, 1.72,
        ["資料策略", "訓練筆數", "PR-AUC", "F1", "Recall", "Precision", "ROC-AUC", "訓練時間"],
        rows,
        col_widths=[1.35, 1.25, 1.15, 1.05, 1.05, 1.15, 1.15, 1.15],
        font_size=13.5,
        highlight_row=best_idx,
    )
    add_rect(slide, 0.35, 6.40, 9.3, 0.52, RGBColor(0x10, 0x26, 0x3D), CYAN, 0.8, rounded=True)
    add_textbox(slide, 0.50, 6.48, 9.0, 0.38, f"觀察：{note}", size_pt=15.5, color=TEXT_LIGHT)


# ---------------------------------------------------------------------------
# Build 40-Slide PPTX
# ---------------------------------------------------------------------------
def build_pptx() -> int:
    prs = Presentation()
    prs.slide_width = Inches(10.0)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, BG_DEEP)
    add_rect(s, 0, 0, 10.0, 0.14, CYAN)
    add_rect(s, 0, 0.14, 0.22, 7.36, RGBColor(0x02, 0x84, 0xC7))
    add_rect(s, 0.85, 1.45, 2.6, 0.06, MINT)
    add_textbox(s, 0.85, 1.00, 8.2, 0.42, "CREDIT CARD ANOMALY DETECTION ｜ ML PROJECT", size_pt=15, color=CYAN, bold=True)
    add_textbox(s, 0.85, 1.75, 8.5, 1.65, "信用卡交易異常偵測\n機器學習專案成果報告", size_pt=36, color=WHITE, bold=True)
    add_textbox(s, 0.85, 3.65, 8.3, 0.8,
                "30 組分類與重採樣模型評比 × 三種降維方法比較 × 互動系統實作",
                size_pt=20, color=TEXT_MUTED)
    add_kpi_card(s, 0.85, 4.75, 2.65, 1.32, "最佳模型 PR-AUC", f"{best_row['PR_AUC']:.4f}", CYAN, "MLP (Original)")
    add_kpi_card(s, 3.72, 4.75, 2.65, 1.32, "最佳模型 F1-Score", f"{best_row['F1']:.4f}", MINT, "Recall 0.8367 / Prec 0.8632")
    add_kpi_card(s, 6.59, 4.75, 2.65, 1.32, "完成比較模型", "30 + 9 組", AMBER, "10 演算法 × 3 採樣 × 3 降維")
    add_textbox(s, 0.85, 6.55, 8.4, 0.45, "學號：A130E105　｜　日期：2026-12-30　｜　版本：AGY",
                size_pt=16, color=TEXT_LIGHT, bold=True)

    # Slide 2: Agenda
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "簡報大綱", 2, "Project Overview & Roadmap")
    agenda_items = [
        ("01", "專題背景與問題定義", "Slides 03–05：盜刷偵測痛點、專案目標與目錄結構"),
        ("02", "資料探索與實驗設計", "Slides 06–10：資料集統計、防洩漏流程、抽樣與套件環境"),
        ("03", "10 種分類與 2 種重採樣", "Slides 11–28：原理、30 組實驗數據、比較圖與熱力圖"),
        ("04", "PCA / t-SNE / UMAP 降維", "Slides 29–35：三種降維原理、量化對比與 2D 視覺化"),
        ("05", "最佳模型與系統部署", "Slides 36–39：MLP 分析、Gradio 網站與 FastAPI 服務"),
        ("06", "結論與未來展望", "Slide 40：核心發現、研究限制與改進方向"),
    ]
    for i, (num, head, desc) in enumerate(agenda_items):
        col = i % 2
        row = i // 2
        cx = 0.38 + col * 4.72
        cy = 1.48 + row * 1.72
        add_rect(s, cx, cy, 4.48, 1.45, CARD_BG, CARD_BORDER, 1.0, rounded=True)
        add_rect(s, cx, cy, 0.12, 1.45, CYAN if col == 0 else MINT)
        add_textbox(s, cx + 0.25, cy + 0.14, 0.9, 0.55, num, size_pt=26, color=CYAN if col == 0 else MINT, bold=True)
        add_textbox(s, cx + 0.98, cy + 0.18, 3.35, 0.45, head, size_pt=22, color=WHITE, bold=True)
        add_textbox(s, cx + 0.25, cy + 0.72, 4.08, 0.62, desc, size_pt=16, color=TEXT_MUTED)

    # Slide 3: Background
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "專題背景與問題定義", 3, "01 ｜ 專題背景")
    add_rect(s, 0.35, 1.45, 4.5, 4.95, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 1.68, 4.0, 0.48, "實務痛點", size_pt=22, color=CORAL, bold=True)
    add_bullets(s, 0.52, 2.28, 4.15, 3.9, [
        "盜刷交易僅佔整體極少數（0.1727%），屬於典型極度不平衡二元分類問題。",
        "漏抓盜刷（FN）會造成直接金流損失與客訴。",
        "過度誤報（FP）會頻繁阻擋正常消費，嚴重影響持卡人體驗。",
        "線上交易系統需兼顧偵測準確度與毫秒級推論延遲。",
    ], size_pt=18, space_after=14)
    add_rect(s, 5.15, 1.45, 4.5, 4.95, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 5.38, 1.68, 4.0, 0.48, "本專案核心解法", size_pt=22, color=MINT, bold=True)
    add_bullets(s, 5.32, 2.28, 4.15, 3.9, [
        "全面評比 10 種涵蓋線性、距離、核、神經網路與集成學習之分類器。",
        "系統性檢驗 SMOTE 與 ADASYN 兩大過採樣技術對不平衡問題之影響。",
        "挑選 Top 3 最佳演算法，實測 PCA、t-SNE、UMAP 三種降維方法。",
        "封裝最佳模型為 Gradio 網站與 FastAPI 服務，完成端到端展示。",
    ], size_pt=18, space_after=14)

    # Slide 4: Objectives & Roadmap
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "專案目標與執行路線圖", 4, "01 ｜ 專題背景")
    steps = [
        ("階段 1", "演算法整理", "撰寫 15 份\nalgorithms/*.md"),
        ("階段 2", "環境檢查", "盤點 18 套件\n補裝 XGB / LGBM"),
        ("階段 3", "30 組建模", "10 演算法 ×\n原始/SMOTE/ADASYN"),
        ("階段 4", "降維比較", "Top 3 模型 ×\nPCA/t-SNE/UMAP"),
        ("階段 5", "系統與報告", "Gradio / FastAPI\nPPTX 與 DOCX"),
    ]
    for i, (st, h, d) in enumerate(steps):
        sx = 0.35 + i * 1.90
        add_rect(s, sx, 1.95, 1.70, 2.50, CARD_BG, CYAN if i % 2 == 0 else MINT, 1.2, rounded=True)
        add_textbox(s, sx + 0.08, 2.15, 1.54, 0.4, st, size_pt=16, color=AMBER, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s, sx + 0.08, 2.65, 1.54, 0.5, h, size_pt=20, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s, sx + 0.08, 3.25, 1.54, 0.95, d, size_pt=15, color=TEXT_MUTED, align=PP_ALIGN.CENTER)
        if i < 4:
            add_textbox(s, sx + 1.66, 2.95, 0.28, 0.5, "▶", size_pt=16, color=CYAN, bold=True, align=PP_ALIGN.CENTER)
    add_rect(s, 0.35, 4.90, 9.30, 1.75, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 5.05, 8.8, 0.45, "專案核心堅持原則", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 0.55, 5.55, 8.9, 1.0, [
        "嚴格防範資料洩漏：所有縮放、過採樣與降維皆在 80/20 分層切分後，僅於訓練集 fit。",
        "全程以 PR-AUC 為核心指標，輔以 F1、Recall、Precision 與 ROC-AUC 客觀評比。",
    ], size_pt=18, space_after=8)

    # Slide 5: Project Structure
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "專案架構與檔案目錄總覽", 5, "01 ｜ 專案背景")
    rows = [
        ["algorithms/", "15 份演算法說明＋README 索引＋required_packages.md"],
        ["run_experiments.py", "Stage 1（30 組）與 Stage 2（降維比較）完整實驗腳本"],
        ["results/*.csv / .json", "baseline_30_results、dr_comparison_results、best_model_info"],
        ["results/*.png", "5 張高解析評估與降維視覺化圖表（150 DPI）"],
        ["results/*.joblib", "已訓練最佳模型（MLP Original）與 StandardScaler 物件"],
        ["app_gradio.py", "5 分頁互動展示與單筆即時預測網站（Port 7860）"],
        ["app_api.py", "RESTful 預測與數據查詢 FastAPI 服務（Port 8000）"],
        ["generate_reports.py", "自動讀取實測結果產出 PPTX 簡報與 DOCX 完整報告"],
    ]
    add_ppt_table(s, 0.35, 1.55, 9.3, 4.95, ["路徑 / 檔案", "用途與內容說明"], rows,
                  col_widths=[3.05, 6.25], font_size=15.5)

    # Slide 6: Dataset Overview
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "資料集探索：creditcard.csv 基本統計", 6, "02 ｜ 資料探索與實驗設計")
    add_kpi_card(s, 0.35, 1.48, 2.20, 1.40, "總交易筆數", "284,807", CYAN, "80/20 切分")
    add_kpi_card(s, 2.72, 1.48, 2.20, 1.40, "正常交易 (0)", "284,315", MINT, "99.8273%")
    add_kpi_card(s, 5.09, 1.48, 2.20, 1.40, "盜刷交易 (1)", "492", CORAL, "0.1727%")
    add_kpi_card(s, 7.46, 1.48, 2.20, 1.40, "輸入特徵數", "30 維", AMBER, "無缺失值")

    add_rect(s, 0.35, 3.15, 9.3, 3.45, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 3.35, 8.8, 0.45, "特徵結構與資料品質說明", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 0.55, 3.90, 8.85, 2.55, [
        "Time：距離第一筆交易經過的秒數（尺度較大，需標準化）。",
        "V1–V28：銀行端為保護隱私已先經 PCA 轉換的主成分特徵。",
        "Amount：交易金額（中位數 22.00、平均 88.35、最大值 25,691.16），右偏且尺度差異大。",
        "缺失值為 0；存在 1,081 筆重複列，保留全量 284,807 筆以對齊公開基準實驗。",
    ], size_pt=18, space_after=10)

    # Slide 7: Imbalance & Metrics
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "極端不平衡挑戰與評估指標選擇", 7, "02 ｜ 資料探索與實驗設計")
    add_rect(s, 0.35, 1.50, 4.45, 4.85, CARD_BG, CORAL, 1.2, rounded=True)
    add_textbox(s, 0.58, 1.72, 4.0, 0.45, "為何不可只看 Accuracy？", size_pt=22, color=CORAL, bold=True)
    add_bullets(s, 0.52, 2.32, 4.10, 3.7, [
        "若模型把所有交易都猜成「正常」，Accuracy 仍高達 99.83%！",
        "但對盜刷的偵測率（Recall）為 0%，完全失去風控價值。",
        "ROC-AUC 在大量負樣本（56,864 筆）下容易顯得過於樂觀。",
    ], size_pt=18, space_after=14)
    add_rect(s, 5.15, 1.50, 4.50, 4.85, CARD_BG, MINT, 1.2, rounded=True)
    add_textbox(s, 5.38, 1.72, 4.0, 0.45, "本專案核心評估指標", size_pt=22, color=MINT, bold=True)
    add_bullets(s, 5.32, 2.32, 4.15, 3.7, [
        "PR-AUC（首選）：聚焦少數盜刷類在各門檻下的精確率與召回率。",
        "Recall（召回率）：98 筆盜刷中成功攔截的比例，降低漏抓損失。",
        "Precision（精確率）：警示交易中確為盜刷的比例，減少誤擾客戶。",
        "F1-Score：Recall 與 Precision 之調和平均，衡量綜合平衡。",
    ], size_pt=18, space_after=12)

    # Slide 8: Anti-Leakage Pipeline
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "嚴格防資料洩漏實驗流程", 8, "02 ｜ 資料探索與實驗設計")
    boxes = [
        ("原始資料\n284,807 筆", "正常 284,315\n盜刷 492", CYAN),
        ("80/20 分層切分\nstratify=y", "訓練 227,845 (394)\n測試 56,962 (98)", MINT),
        ("僅訓練集 Fit\n縮放＋過採樣/降維", "StandardScaler\nSMOTE / ADASYN\nPCA / UMAP", AMBER),
        ("真實測試集評估\n56,962 筆", "絕不重採樣測試集\n確保指標真實可信", CORAL),
    ]
    for i, (t, sub, acc) in enumerate(boxes):
        bx = 0.35 + i * 2.38
        add_rect(s, bx, 1.80, 2.15, 2.55, CARD_BG, acc, 1.3, rounded=True)
        add_textbox(s, bx + 0.08, 2.02, 1.99, 0.90, t, size_pt=19, color=acc, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s, bx + 0.08, 3.02, 1.99, 1.15, sub, size_pt=15.5, color=TEXT_LIGHT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if i < 3:
            add_textbox(s, bx + 2.14, 2.85, 0.25, 0.45, "→", size_pt=20, color=WHITE, bold=True, align=PP_ALIGN.CENTER)

    add_rect(s, 0.35, 4.78, 9.3, 1.88, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 4.95, 8.8, 0.42, "類別權重搭配原則", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 0.55, 5.45, 8.8, 1.1, [
        "Original 原始資料：支援權重調整之模型啟用 class_weight='balanced' / scale_pos_weight。",
        "SMOTE / ADASYN：訓練集已達 1:1 平衡，故關閉權重加權，避免重複懲罰多數類。",
    ], size_pt=18, space_after=8)

    # Slide 9: Sampling & Runtime Control
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "運算效能控制與抽樣策略", 9, "02 ｜ 資料探索與實驗設計")
    add_textbox(s, 0.35, 1.36, 9.3, 0.45,
                "原則：保留訓練集全部 394 筆盜刷樣本，僅對耗時演算法之正常樣本隨機抽樣。",
                size_pt=18, color=AMBER, bold=True)
    rows = [
        ["8 種主力分類模型", "227,845（過採樣約 454,902）", "56,962", "全量訓練與評估"],
        ["KNN", "20,000 正常＋394 盜刷", "56,962", "加速高維距離搜尋"],
        ["SVM (RBF)", "10,000 正常＋394 盜刷", "56,962", "避免 O(n²~n³) 核計算爆炸"],
        ["PCA (10D)", "227,845 全量", "56,962", "僅 0.02s，支援 .transform()"],
        ["UMAP (10D)", "20,000 正常＋394 盜刷", "56,962", "支援 .transform()，耗時 142.6s"],
        ["t-SNE (2D)*", "10,000 正常＋394 盜刷", "5,000+98*", "無 .transform()，聯合嵌入比較"],
    ]
    add_ppt_table(s, 0.35, 1.98, 9.3, 3.85, ["方法 / 模型", "訓練基準筆數", "測試筆數", "策略說明"], rows,
                  col_widths=[2.35, 2.75, 1.35, 2.85], font_size=14)
    add_rect(s, 0.35, 6.00, 9.3, 0.72, RGBColor(0x2B, 0x1B, 0x24), CORAL, 1.0, rounded=True)
    add_textbox(s, 0.52, 6.10, 8.95, 0.52,
                "*t-SNE 測試集盜刷比例為 98/5,098 = 1.92%（高於全量 0.172%），報告已明確註記其結構性限制。",
                size_pt=15.5, color=TEXT_LIGHT)

    # Slide 10: Environment & Packages
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "軟體環境與套件盤點", 10, "02 ｜ 資料探索與實驗設計")
    add_kpi_card(s, 0.35, 1.48, 2.95, 1.25, "Python 環境", "3.10.6", CYAN, "20 核心 CPU")
    add_kpi_card(s, 3.52, 1.48, 2.95, 1.25, "原有已安裝套件", "16 項", MINT, "保留未重複安裝")
    add_kpi_card(s, 6.69, 1.48, 2.95, 1.25, "本次補裝缺少套件", "2 項", AMBER, "xgboost / lightgbm")
    env_rows = [
        ["資料與數值", "numpy 2.2.6、pandas 2.3.3、scipy 1.15.3"],
        ["機器學習與降維", "scikit-learn 1.7.2、imbalanced-learn 0.14.2、umap-learn 0.6.1"],
        ["梯度提升樹（新裝）", "xgboost 3.2.0、lightgbm 4.7.0（含相依 narwhals 2.30.0）"],
        ["視覺化與儲存", "matplotlib 3.10.9、seaborn 0.13.2、joblib 1.6.0"],
        ["網站與 API", "gradio 6.34.0、fastapi 0.162.5、uvicorn 0.54.0、pydantic 2.14.4"],
        ["自動報告產生", "python-pptx 1.0.2、python-docx 1.2.0、pillow 12.3.0"],
    ]
    add_ppt_table(s, 0.35, 2.98, 9.3, 3.65, ["類別", "實際驗證匯入成功之套件與版本"], env_rows,
                  col_widths=[2.6, 6.7], font_size=14.5)

    # Slide 11: Section Divider - Stage 1
    make_section_slide(
        prs, 11, "STAGE 1 ｜ BASELINE & RESAMPLING",
        "10 種基本分類演算法\n× SMOTE / ADASYN（30 組實驗）",
        "涵蓋線性、樹、距離、機率、核函數、神經網路與 4 種 Ensemble Learning"
    )

    # Slides 12-21: 10 Algorithms
    algo_specs = [
        (12, "01", "Logistic Regression", "Logistic Regression", "線性模型",
         ["以線性組合經 Sigmoid 函數輸出異常機率。", "最小化正則化交叉熵（Log-Loss）。"],
         ["優點：訓練極快（<1s）、可解釋性高。", "缺點：僅能切分線性邊界，難捉複雜交互。"],
         "三種策略 Recall 皆達 0.9184，但 Precision 偏低（0.02~0.06），適合作為快速基準。"),
        (13, "02", "Decision Tree", "Decision Tree", "單一樹模型",
         ["依 Gini 不純度遞迴切分特徵空間。", "以 max_depth=8 限制樹深防止過擬合。"],
         ["優點：不需縮放、規則直覺可視化。", "缺點：單樹變異大，對邊界雜訊敏感。"],
         "ADASYN 過度生成邊界雜訊導致 PR-AUC 驟降至 0.1065；需依賴集成樹改善。"),
        (14, "03", "KNN", "K-Nearest Neighbors (KNN)", "距離基礎模型",
         ["計算新交易與訓練樣本之歐氏距離。", "依 k=5 距離加權投票決定類別。"],
         ["優點：無分布假設、可學非線性局部區域。", "缺點：28 萬筆推論慢，受高維雜訊影響。"],
         "Original 達 PR-AUC 0.7655 / F1 0.7414；SMOTE 與 ADASYN 反而嚴重拉低精確率。"),
        (15, "04", "Gaussian Naive Bayes", "Gaussian Naive Bayes", "機率生成模型",
         ["假設特徵條件獨立且服從高斯分布。", "依貝氏定理估計後驗異常機率。"],
         ["優點：速度極快（0.07s）、低記憶體。", "缺點：獨立與高斯假設在盜刷資料失真。"],
         "PR-AUC 僅 0.08~0.09，誤報高達 1,330~2,380 筆，不適合作為異常偵測主力。"),
        (16, "05", "SVM", "Support Vector Machine (SVM)", "核函數模型",
         ["以 RBF 核映射至高維尋找最大間隔超平面。", "僅依少數支援向量決定決策邊界。"],
         ["優點：高維穩健、ROC-AUC 達 0.9831。", "缺點：核計算耗時，預測 5.7 萬筆需 16~47s。"],
         "SMOTE 提升 PR-AUC 至 0.5789，但整體 F1 偏低（0.06~0.23），推論成本過高。"),
        (17, "06", "MLP", "Multi-Layer Perceptron (MLP)", "前饋神經網路",
         ["雙隱藏層 (64, 32) ＋ ReLU 非線性轉換。", "採用 Adam 與 early_stopping 防止過擬合。"],
         ["優點：自動學習複雜非線性特徵交互。", "缺點：需標準化，超參數較多、解釋性較低。"],
         "全場總冠軍！Original 取得 PR-AUC 0.8713、F1 0.8497，僅誤報 13 筆。"),
        (18, "07", "Random Forest", "Random Forest", "Ensemble ｜ Bagging",
         ["Bootstrap 抽樣＋隨機特徵子集建置 150 棵樹。", "平行訓練後平均預測機率降低變異。"],
         ["優點：抗雜訊穩健，Original 精確率達 0.9036。", "缺點：模型較大、訓練耗時約 37~70s。"],
         "少數受惠於 SMOTE 的模型（PR-AUC 由 0.8484 升至 0.8544），高居全場第 3 名。"),
        (19, "08", "AdaBoost", "AdaBoost", "Ensemble ｜ Boosting",
         ["序列式訓練 100 個深度 1 之決策樹樁。", "每輪提高前輪分錯樣本權重強化難例。"],
         ["優點：能大幅拉高召回率（ADASYN 0.9286）。", "缺點：單執行緒耗時長（4.5 分），怕雜訊。"],
         "SMOTE 可拉升 PR-AUC 至 0.7796，但過採樣下誤報暴增至 1,499~4,906 筆。"),
        (20, "09", "XGBoost", "XGBoost", "Ensemble ｜ Gradient Boosting",
         ["利用一階梯度與二階 Hessian 序列擬合殘差。", "內建 L1/L2 正則化與 hist 直方圖加速。"],
         ["優點：訓練僅 1.2s，Original PR-AUC 達 0.8647。", "缺點：預設門檻 0.5 下誤報較 MLP 多（57 筆）。"],
         "高召回首選（Recall 0.8878），與 MLP 同為實務最強主力候選模型。"),
        (21, "10", "LightGBM", "LightGBM", "Ensemble ｜ Histogram GBDT",
         ["直方圖離散化連續特徵大幅降低記憶體。", "採用 Leaf-wise 生長策略加速收斂。"],
         ["優點：全場最強速度效能比，訓練僅 0.79s！", "缺點：小樣本或過採樣下較易過擬合。"],
         "Original 達 PR-AUC 0.8471、F1 0.8182，極適合頻繁重訓練之線上系統。"),
    ]
    for spec in algo_specs:
        make_algo_slide(prs, *spec)

    # Slide 22: SMOTE
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "11 SMOTE：合成少數類過採樣技術", 22, "不平衡資料重採樣方法")
    add_rect(s, 0.35, 1.48, 4.55, 4.95, CARD_BG, CYAN, 1.1, rounded=True)
    add_textbox(s, 0.58, 1.70, 4.1, 0.45, "演算法核心機制", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 0.52, 2.28, 4.2, 3.85, [
        "針對每個少數類樣本，找出 k=5 個同類最近鄰居。",
        "隨機挑選鄰居並於兩點連線區間內線性插值產生新樣本。",
        "公式：x_new = x_i + λ · (x_zi − x_i)，λ ∈ [0, 1]。",
        "優於單純複製，可平滑擴張少數類決策區域。",
    ], size_pt=18, space_after=12)
    add_rect(s, 5.10, 1.48, 4.55, 4.95, CARD_BG, AMBER, 1.1, rounded=True)
    add_textbox(s, 5.33, 1.70, 4.1, 0.45, "本實驗實務觀察", size_pt=22, color=AMBER, bold=True)
    add_bullets(s, 5.27, 2.28, 4.2, 3.85, [
        "訓練集由 227,845 筆擴增至 454,902 筆（耗時僅 0.13s）。",
        "務必於 train_test_split 之後僅在訓練集執行。",
        "對 Random Forest（+0.006）、AdaBoost（+0.028）、SVM（+0.082）提升 PR-AUC。",
        "但普遍增加偽陽性，使 F1-Score 低於原始加權模型。",
    ], size_pt=18, space_after=12)

    # Slide 23: ADASYN
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "12 ADASYN：自適應合成採樣法", 23, "不平衡資料重採樣方法")
    add_rect(s, 0.35, 1.48, 4.55, 4.95, CARD_BG, CORAL, 1.1, rounded=True)
    add_textbox(s, 0.58, 1.70, 4.1, 0.45, "演算法核心機制", size_pt=22, color=CORAL, bold=True)
    add_bullets(s, 0.52, 2.28, 4.2, 3.85, [
        "SMOTE 延伸版，先計算每個盜刷點周圍多數類比例 r_i。",
        "r_i 越高表示越靠近決策邊界、越難被辨識。",
        "自適應為困難邊界樣本生成較多合成資料。",
        "意圖強化模型對混淆邊界之判別能力。",
    ], size_pt=18, space_after=12)
    add_rect(s, 5.10, 1.48, 4.55, 4.95, CARD_BG, MINT, 1.1, rounded=True)
    add_textbox(s, 5.33, 1.70, 4.1, 0.45, "本實驗實務觀察", size_pt=22, color=MINT, bold=True)
    add_bullets(s, 5.27, 2.28, 4.2, 3.85, [
        "訓練集擴增至 454,908 筆（耗時僅 0.16s）。",
        "將 Recall 推至極高（AdaBoost 0.9286、LR 0.9184）。",
        "但信用卡盜刷存在雜訊點，反而大量合成「正常區內假盜刷」。",
        "造成 10 種演算法中多數 Precision 與 F1 明顯低於 SMOTE。",
    ], size_pt=18, space_after=12)

    # Slide 24: Top 10 Baseline Table
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "30 組模型實驗結果總覽（前 10 名）", 24, "Stage 1 ｜ 量化排行榜（依 PR-AUC 排序）")
    top10_rows = []
    for rank, (_, r) in enumerate(df_30.head(10).iterrows(), start=1):
        top10_rows.append([
            str(rank),
            r["Algorithm"],
            r["Sampler"],
            f"{r['PR_AUC']:.4f}",
            f"{r['F1']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['Precision']:.4f}",
            f"{int(r['TP'])}/{int(r['FP'])}",
            f"{r['Fit_Time_s']:.2f}s",
        ])
    add_ppt_table(
        s, 0.35, 1.42, 9.3, 5.20,
        ["#", "演算法", "策略", "PR-AUC", "F1", "Recall", "Precision", "TP/FP", "訓練時間"],
        top10_rows,
        col_widths=[0.48, 1.85, 1.05, 1.00, 0.92, 0.95, 1.05, 0.95, 1.05],
        font_size=12.5,
        highlight_row=0,
    )

    # Slide 25: Chart comparison_30_models.png
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "30 組模型效能比較圖", 25, "Stage 1 ｜ PR-AUC 與 F1-Score 長條對比")
    add_chart_framed(s, RESULTS_DIR / "comparison_30_models.png", 0.35, 1.32, 9.3, 5.45)

    # Slide 26: Chart heatmap
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "30 組模型多指標熱力圖", 26, "Stage 1 ｜ PR-AUC / F1 / Recall / Precision")
    add_chart_framed(s, RESULTS_DIR / "comparison_30_pr_auc_heatmap.png", 0.35, 1.30, 9.3, 5.55)

    # Slide 27: ROC & PR Top 5
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "前 5 名模型 ROC 與 PR 曲線分析", 27, "Stage 1 ｜ 門檻無關之排序能力評估")
    add_chart_framed(s, RESULTS_DIR / "roc_pr_curves_top5.png", 0.35, 1.35, 9.3, 4.35)
    add_rect(s, 0.35, 5.86, 9.3, 0.98, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.52, 6.00, 8.95, 0.72,
                "重點解讀：ROC 曲線下 5 名差距微小（0.947–0.980），但在 Precision-Recall 曲線中，"
                "MLP (Original) 在高召回區間（Recall 0.80–0.86）仍維持最高精確率，驗證 PR-AUC 之鑑別優勢。",
                size_pt=16.5, color=TEXT_LIGHT)

    # Slide 28: Resampling Deep Dive
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "重採樣成效深入剖析：Original vs SMOTE vs ADASYN", 28, "Stage 1 ｜ 跨模型統計比較")
    comp_rows = []
    for sampler in ["Original", "SMOTE", "ADASYN"]:
        sub = df_30[df_30["Sampler"] == sampler]
        comp_rows.append([
            sampler,
            f"{sub['PR_AUC'].mean():.4f}",
            f"{sub['PR_AUC'].max():.4f}",
            f"{sub['F1'].mean():.4f}",
            f"{sub['Recall'].mean():.4f}",
            f"{sub['Precision'].mean():.4f}",
        ])
    add_ppt_table(s, 0.35, 1.50, 9.3, 1.95,
                  ["資料策略", "平均 PR-AUC", "最高 PR-AUC", "平均 F1", "平均 Recall", "平均 Precision"],
                  comp_rows, col_widths=[1.7, 1.52, 1.52, 1.52, 1.52, 1.52], font_size=14.5, highlight_row=0)
    add_rect(s, 0.35, 3.80, 9.3, 2.85, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 3.98, 8.8, 0.45, "三大實驗結論", size_pt=22, color=CYAN, bold=True)
    orig_s = df_30[df_30["Sampler"] == "Original"]
    smote_s = df_30[df_30["Sampler"] == "SMOTE"]
    adasyn_s = df_30[df_30["Sampler"] == "ADASYN"]
    add_bullets(s, 0.55, 4.52, 8.85, 2.0, [
        f"Original 原始加權組平均 PR-AUC（{orig_s['PR_AUC'].mean():.4f}）與 F1（{orig_s['F1'].mean():.4f}）皆全面領先過採樣組。",
        f"1:1 過採樣穩定拉高平均 Recall（Original {orig_s['Recall'].mean():.4f} → SMOTE {smote_s['Recall'].mean():.4f} → ADASYN {adasyn_s['Recall'].mean():.4f}）。",
        "實務啟示：強模型（MLP、XGBoost、LightGBM）搭配成本敏感權重或門檻調校往往優於直接 1:1 過採樣。",
    ], size_pt=18, space_after=10)

    # Slide 29: Section Divider - Stage 2
    make_section_slide(
        prs, 29, "STAGE 2 ｜ DIMENSIONALITY REDUCTION",
        "進階降維方法測試與比較\nPCA × t-SNE × UMAP",
        "挑選第一階段各演算法表現最佳 Top 3：MLP (Original)、XGBoost (Original)、Random Forest (SMOTE)"
    )

    # Slide 30: PCA
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "PCA 主成分分析", 30, "Stage 2 ｜ 線性無監督降維")
    add_kpi_card(s, 0.35, 1.48, 2.95, 1.32, "目標維度", "10D", CYAN, "原始 30D → 10D")
    add_kpi_card(s, 3.52, 1.48, 2.95, 1.32, "保留變異比例", f"{model_info['pca_10d_explained_variance']*100:.2f}%", AMBER, "損失逾 60% 變異")
    add_kpi_card(s, 6.69, 1.48, 2.95, 1.32, "擬合＋轉換耗時", "0.02s", MINT, "支援 .transform()")
    add_rect(s, 0.35, 3.12, 9.3, 3.50, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 3.35, 8.8, 0.45, "原理與本專案表現分析", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 0.55, 3.92, 8.85, 2.5, [
        "透過正交線性轉換保留變異數最大的前 k 個主成分方向，計算極快且確定性高。",
        "支援對未見過的測試集與線上 API 執行 .transform()，無資料洩漏風險。",
        "關鍵限制：V1–V28 原本即已做過 PCA，再次線性壓縮至 10D 僅保留 39.11% 變異量。",
        "導致三款模型 PR-AUC 全面下降約 0.07–0.12（例：MLP 由 0.8713 降至 0.7982）。",
    ], size_pt=18, space_after=10)

    # Slide 31: t-SNE
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "t-SNE 隨機鄰域嵌入", 31, "Stage 2 ｜ 非線性流形降維（視覺化主力）")
    add_rect(s, 0.35, 1.48, 4.55, 4.95, CARD_BG, CYAN, 1.1, rounded=True)
    add_textbox(s, 0.58, 1.70, 4.1, 0.45, "核心原理", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 0.52, 2.28, 4.2, 3.85, [
        "將高維距離轉為高斯鄰域機率分布。",
        "低維空間採用重尾 Student-t 分布，減緩點群擁擠問題。",
        "最小化 KL 散度，高度保留局部鄰近群聚結構。",
        "在 2D 視覺化中能清晰分離多數盜刷交易群集。",
    ], size_pt=18, space_after=12)
    add_rect(s, 5.10, 1.48, 4.55, 4.95, CARD_BG, CORAL, 1.1, rounded=True)
    add_textbox(s, 5.33, 1.70, 4.1, 0.45, "兩大關鍵研究限制", size_pt=22, color=CORAL, bold=True)
    add_bullets(s, 5.27, 2.28, 4.2, 3.85, [
        "sklearn TSNE 無 .transform()，無法直接投影線上新交易。",
        "採抽樣聯合嵌入（訓練 10,394＋測試 5,098），僅供離線比較。",
        "測試集正類比例為 1.92%（遠高於全量 0.172%），PR-AUC 會被結構性拉高。",
        "耗時 68.2s，適合報告視覺化而非正式 API 管線。",
    ], size_pt=18, space_after=12)

    # Slide 32: UMAP
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "UMAP 均勻流形逼近與投影", 32, "Stage 2 ｜ 非線性流形降維（支援推論）")
    add_kpi_card(s, 0.35, 1.48, 2.95, 1.32, "目標維度", "10D", CYAN, "n_neighbors=15")
    add_kpi_card(s, 3.52, 1.48, 2.95, 1.32, "降維耗時", "142.6s", CORAL, "fit 20k + transform 57k")
    add_kpi_card(s, 6.69, 1.48, 2.95, 1.32, "可推論新樣本", "是", MINT, "支援 .transform()")
    add_rect(s, 0.35, 3.12, 9.3, 3.50, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 3.35, 8.8, 0.45, "原理與本專案表現分析", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 0.55, 3.92, 8.85, 2.5, [
        "基於黎曼幾何與拓撲模糊圖，同時兼顧局部鄰域與全域結構。",
        "相較 t-SNE 最大優勢為支援 .transform()，可嚴格僅在訓練集 fit。",
        "但無監督壓縮搭配抽樣（20,394 筆）稀釋了盜刷關鍵邊界訊號。",
        "三個模型 PR-AUC 降至 0.4977–0.6360，實務上更推薦用於 2D 探索視覺化。",
    ], size_pt=18, space_after=10)

    # Slide 33: DR Comparison Table
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "降維前後量化效能比較表", 33, "Stage 2 ｜ Top 3 模型 × 4 種維度配置")
    dr_rows = []
    for _, r in df_dr.iterrows():
        dr_rows.append([
            f"{r['Algorithm']} ({r['Sampler']})",
            r["DR_Method"],
            str(int(r["Dims"])),
            "是" if r["Inductive"] else "否",
            f"{r['PR_AUC']:.4f}",
            f"{r['F1']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['Precision']:.4f}",
            f"{r['DR_Time_s']:.1f}s",
        ])
    add_ppt_table(
        s, 0.35, 1.38, 9.3, 5.15,
        ["模型", "降維", "維度", "可推論", "PR-AUC", "F1", "Recall", "Precision", "降維時間"],
        dr_rows,
        col_widths=[2.25, 1.25, 0.65, 0.72, 0.92, 0.85, 0.85, 0.92, 0.89],
        font_size=11.5,
        highlight_row=0,
    )
    add_textbox(s, 0.35, 6.60, 9.3, 0.34,
                "註：*t-SNE 測試集為 5,098 筆（正類 1.92%），其餘皆為全量 56,962 筆（正類 0.172%）。",
                size_pt=12.5, color=TEXT_MUTED)

    # Slide 34: DR Comparison Chart
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "降維前後效能比較圖", 34, "Stage 2 ｜ PR-AUC / F1-Score / Recall 視覺對比")
    add_chart_framed(s, RESULTS_DIR / "comparison_dr_models.png", 0.35, 1.38, 9.3, 4.95)

    # Slide 35: 2D Visualization
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "訓練集降維 2D 視覺化比較", 35, "Stage 2 ｜ Normal=6,000 + Fraud=394")
    add_chart_framed(s, RESULTS_DIR / "dr_2d_visualization.png", 0.35, 1.36, 9.3, 4.30)
    add_rect(s, 0.35, 5.82, 9.3, 1.0, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.52, 5.98, 8.95, 0.68,
                "觀察：PCA 2D 中盜刷點沿單軸線性拉開；t-SNE 2D 與 UMAP 2D 皆成功把大多數盜刷交易"
                "聚集為獨立紅群（Cluster），具極佳之資料探索與風控簡報可視化價值。",
                size_pt=16.5, color=TEXT_LIGHT)

    # Slide 36: Best Model Analysis (MLP)
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "最佳模型深入分析：MLP (Original)", 36, "Stage 3 ｜ 混淆矩陣與風控效益")
    add_kpi_card(s, 0.35, 1.45, 2.20, 1.35, "PR-AUC", f"{best_row['PR_AUC']:.4f}", CYAN, "全場第 1 名")
    add_kpi_card(s, 2.72, 1.45, 2.20, 1.35, "F1-Score", f"{best_row['F1']:.4f}", MINT, "全場第 1 名")
    add_kpi_card(s, 5.09, 1.45, 2.20, 1.35, "ROC-AUC", f"{best_row['ROC_AUC']:.4f}", AMBER, "排序能力優異")
    add_kpi_card(s, 7.46, 1.45, 2.20, 1.35, "總推論耗時", f"{best_row['Pred_Time_s']:.3f}s", MINT, "56,962 筆交易")

    cm_rows = [
        ["實際正常 (0)", f"TN = {int(best_row['TN']):,}（正確放行）", f"FP = {int(best_row['FP'])}（誤報）"],
        ["實際盜刷 (1)", f"FN = {int(best_row['FN'])}（漏抓）", f"TP = {int(best_row['TP'])}（成功攔截）"],
    ]
    add_textbox(s, 0.35, 3.05, 5.2, 0.42, "全量測試集混淆矩陣", size_pt=22, color=CYAN, bold=True)
    add_ppt_table(s, 0.35, 3.55, 5.65, 1.85, ["實際 \\ 預測", "預測正常 (0)", "預測盜刷 (1)"], cm_rows,
                  col_widths=[1.65, 2.0, 2.0], font_size=13.5)
    add_rect(s, 6.22, 3.05, 3.43, 3.45, CARD_BG, MINT, 1.1, rounded=True)
    add_textbox(s, 6.42, 3.22, 3.0, 0.45, "商業價值亮點", size_pt=20, color=MINT, bold=True)
    add_bullets(s, 6.38, 3.74, 3.12, 2.6, [
        "56,864 筆正常交易僅誤報 13 筆（誤報率 0.023%）。",
        "98 筆盜刷成功攔截 82 筆（召回率 83.67%）。",
        "平均單筆預測約 1 微秒（µs），滿足即時風控要求。",
    ], size_pt=16.5, space_after=10)
    add_textbox(s, 0.35, 5.62, 5.65, 0.9,
                "模型檔案已序列化保存：\nresults/best_model.joblib ＋ results/scaler.joblib",
                size_pt=15.5, color=TEXT_MUTED)

    # Slide 37: Alternative Models
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "部署備選：速度與高召回權衡", 37, "Stage 3 ｜ 實務情境選型指南")
    xgb_r = get_algo_rows("XGBoost")["Original"]
    lgb_r = get_algo_rows("LightGBM")["Original"]
    rf_r = get_algo_rows("Random Forest")["Original"]
    opt_rows = [
        ["MLP (Original)", f"{best_row['PR_AUC']:.4f}", f"{best_row['F1']:.4f}", f"{best_row['Recall']:.4f}", f"{best_row['Precision']:.4f}", f"{best_row['Fit_Time_s']:.2f}s", "綜合最佳主力"],
        ["XGBoost (Original)", f"{xgb_r['PR_AUC']:.4f}", f"{xgb_r['F1']:.4f}", f"{xgb_r['Recall']:.4f}", f"{xgb_r['Precision']:.4f}", f"{xgb_r['Fit_Time_s']:.2f}s", "高召回＋極速"],
        ["LightGBM (Original)", f"{lgb_r['PR_AUC']:.4f}", f"{lgb_r['F1']:.4f}", f"{lgb_r['Recall']:.4f}", f"{lgb_r['Precision']:.4f}", f"{lgb_r['Fit_Time_s']:.2f}s", "最快重訓首選"],
        ["Random Forest (Orig.)", f"{rf_r['PR_AUC']:.4f}", f"{rf_r['F1']:.4f}", f"{rf_r['Recall']:.4f}", f"{rf_r['Precision']:.4f}", f"{rf_r['Fit_Time_s']:.2f}s", "最低誤報(8筆)"],
    ]
    add_ppt_table(s, 0.35, 1.55, 9.3, 3.0,
                  ["模型", "PR-AUC", "F1", "Recall", "Precision", "訓練時間", "適用情境"],
                  opt_rows, col_widths=[2.1, 0.95, 0.85, 0.9, 1.0, 1.05, 2.45], font_size=13, highlight_row=0)
    add_rect(s, 0.35, 4.88, 9.3, 1.75, CARD_BG, CARD_BORDER, 1.0, rounded=True)
    add_textbox(s, 0.58, 5.05, 8.8, 0.42, "多模型組合建議", size_pt=22, color=AMBER, bold=True)
    add_bullets(s, 0.55, 5.55, 8.85, 1.0, [
        "若銀行重視「極低客戶干擾」：首選 MLP 或 Random Forest（誤報僅 8–13 筆）。",
        "若大促期間重視「寧可多攔截不漏抓」：切換 XGBoost 或調降判定門檻 Threshold。",
    ], size_pt=18, space_after=8)

    # Slide 38: Gradio Architecture
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "Gradio 互動網站架構（app_gradio.py）", 38, "系統實作 ｜ Port 7860")
    tabs = [
        ("分頁 1", "專案總覽與報告", "KPI 卡片＋自動載入\nexperiment_summary.md"),
        ("分頁 2", "30 組模型比較", "依 Original/SMOTE/ADASYN\n即時篩選互動表格"),
        ("分頁 3", "降維前後比較", "12 組量化指標表＋\nt-SNE 限制註記"),
        ("分頁 4", "視覺化圖表", "直接展示 results/\n全部 5 張 PNG 圖表"),
        ("分頁 5", "單筆交易偵測", "一鍵載入真實範例\n門檻滑桿＋即時機率"),
    ]
    for i, (tag, t, desc) in enumerate(tabs):
        col = i if i < 3 else i - 3
        row = 0 if i < 3 else 1
        tw = 2.95 if row == 0 else 4.52
        tx = 0.35 + col * (tw + 0.22)
        ty = 1.50 + row * 2.08
        add_rect(s, tx, ty, tw, 1.80, CARD_BG, CYAN if row == 0 else MINT, 1.1, rounded=True)
        add_textbox(s, tx + 0.18, ty + 0.15, tw - 0.36, 0.35, tag, size_pt=14, color=AMBER, bold=True)
        add_textbox(s, tx + 0.18, ty + 0.50, tw - 0.36, 0.45, t, size_pt=20, color=WHITE, bold=True)
        add_textbox(s, tx + 0.18, ty + 1.00, tw - 0.36, 0.65, desc, size_pt=15.5, color=TEXT_MUTED)
    add_rect(s, 0.35, 5.75, 9.3, 0.90, RGBColor(0x10, 0x26, 0x3D), CYAN, 0.9, rounded=True)
    add_textbox(s, 0.55, 5.95, 8.9, 0.5,
                "啟動指令：python app_gradio.py　｜　相容 Gradio 6.34.0，使用 sample_transactions.json 快取範例。",
                size_pt=16, color=TEXT_LIGHT)

    # Slide 39: FastAPI Architecture
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "FastAPI 服務架構與實測驗證（app_api.py）", 39, "系統實作 ｜ Port 8000")
    api_rows = [
        ["GET", "/health", "健康檢查與最佳模型摘要（PR-AUC / F1 / ROC-AUC）"],
        ["GET", "/api/results/baseline", "30 組結果查詢（支援 sampler / top_n 篩選）"],
        ["GET", "/api/results/dr", "降維前後 12 組比較結果查詢"],
        ["GET", "/api/report", "回傳 experiment_summary.md 報告全文"],
        ["GET", "/api/charts/{filename}", "提供 5 張圖表 PNG（白名單防路徑穿越）"],
        ["POST", "/api/predict", "30 維特徵＋threshold 即時盜刷風險預測"],
    ]
    add_ppt_table(s, 0.35, 1.42, 9.3, 3.25, ["方法", "端點路徑", "功能說明"], api_rows,
                  col_widths=[1.05, 2.75, 5.50], font_size=13.5)
    add_rect(s, 0.35, 4.92, 9.3, 1.78, CARD_BG, MINT, 1.2, rounded=True)
    add_textbox(s, 0.58, 5.08, 8.8, 0.42, "TestClient 自動化實測驗證（全數通過）", size_pt=20, color=MINT, bold=True)
    add_bullets(s, 0.55, 5.56, 8.85, 1.05, [
        "測試集正常交易（Class=0）：預測機率 0.0003% → 正常交易（低風險）。",
        "測試集盜刷交易（Class=1）：預測機率 95.74% → 盜刷交易（高風險）。",
    ], size_pt=17.5, space_after=8)

    # Slide 40: Conclusion
    s = prs.slides.add_slide(blank)
    add_header_footer(s, "結論、研究限制與未來展望", 40, "06 ｜ 總結")
    add_rect(s, 0.35, 1.48, 4.55, 4.45, CARD_BG, MINT, 1.1, rounded=True)
    add_textbox(s, 0.58, 1.70, 4.1, 0.45, "專案核心結論", size_pt=22, color=MINT, bold=True)
    add_bullets(s, 0.52, 2.28, 4.2, 3.4, [
        "MLP (Original) 勇奪最高 PR-AUC (0.8713) 與 F1 (0.8497)。",
        "原始 30 維特徵表現優於額外 PCA/UMAP 降維壓縮。",
        "SMOTE 較 ADASYN 穩定，但 1:1 過採樣容易增加誤報。",
        "已完成 Gradio 網站與 FastAPI 服務，具備展示與推論能力。",
    ], size_pt=18, space_after=10)
    add_rect(s, 5.10, 1.48, 4.55, 4.45, CARD_BG, CYAN, 1.1, rounded=True)
    add_textbox(s, 5.33, 1.70, 4.1, 0.45, "未來改進方向", size_pt=22, color=CYAN, bold=True)
    add_bullets(s, 5.27, 2.28, 4.2, 3.4, [
        "導入 Threshold Tuning 與 K-Fold 交叉驗證微調超參數。",
        "測試部分過採樣（如 0.1~0.3）或結合 Tomek Links 清洗邊界。",
        "整合 SHAP 可解釋性分析，提供風控人員警示原因。",
        "後續部署 Gradio/FastAPI 至雲端並完成版本備份。",
    ], size_pt=18, space_after=10)
    add_rect(s, 0.35, 6.12, 9.3, 0.65, RGBColor(0x0E, 0x3A, 0x5C), CYAN, 1.0, rounded=True)
    add_textbox(s, 0.50, 6.22, 9.0, 0.45, "感謝聆聽！ Q & A　｜　A130E105 信用卡異常偵測專案",
                size_pt=20, color=WHITE, bold=True, align=PP_ALIGN.CENTER)

    prs.save(str(PPTX_PATH))
    return len(prs.slides)


# ---------------------------------------------------------------------------
# DOCX Helper Functions
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_doc_run_font(run, size_pt: float = 10.5, bold: bool = False, color: DocRGB = TEXT_DOC) -> None:
    run.font.name = FONT_NAME
    run.font.size = DocPt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), FONT_NAME)


def add_doc_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = DocPt(14 if level == 1 else 10)
    p.paragraph_format.space_after = DocPt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    if level == 1:
        set_doc_run_font(r, 16, True, NAVY_DOC)
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="3" w:color="0284C7"/></w:pBdr>')
        pPr.append(pBdr)
    elif level == 2:
        set_doc_run_font(r, 13, True, TEAL_DOC)
    else:
        set_doc_run_font(r, 11.5, True, NAVY_DOC)


def add_doc_para(doc: Document, text: str, size_pt: float = 10.5, bold: bool = False,
                 color: DocRGB = TEXT_DOC, space_after: float = 5, align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = DocPt(space_after)
    p.paragraph_format.line_spacing = 1.25
    r = p.add_run(text)
    set_doc_run_font(r, size_pt, bold, color)


def add_doc_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = DocPt(3)
    p.paragraph_format.line_spacing = 1.2
    if lead:
        r1 = p.add_run(lead)
        set_doc_run_font(r1, 10.5, True, NAVY_DOC)
    r2 = p.add_run(body)
    set_doc_run_font(r2, 10.5, False, TEXT_DOC)


def add_doc_table(doc: Document, headers: list[str], rows: list[list[str]],
                  font_size: float = 8.5, highlight_row: int | None = None) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    for c, h_text in enumerate(headers):
        cell = tbl.cell(0, c)
        set_cell_shading(cell, "0F2A4A")
        cell.vertical_anchor = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = DocPt(2)
        p.paragraph_format.space_before = DocPt(2)
        r = p.add_run(h_text)
        set_doc_run_font(r, font_size, True, DocRGB(0xFF, 0xFF, 0xFF))
    for r_i, row_vals in enumerate(rows):
        fill = "DCFCE7" if (highlight_row is not None and r_i == highlight_row) else ("F1F5F9" if r_i % 2 == 1 else "FFFFFF")
        for c_i, val in enumerate(row_vals):
            cell = tbl.cell(r_i + 1, c_i)
            set_cell_shading(cell, fill)
            cell.vertical_anchor = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = DocPt(1.5)
            p.paragraph_format.space_before = DocPt(1.5)
            r = p.add_run(str(val))
            set_doc_run_font(r, font_size, r_i == highlight_row, TEXT_DOC)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = DocPt(4)


def add_doc_image(doc: Document, path: Path, caption: str, width_in: float = 6.3) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = DocPt(6)
    p_img.paragraph_format.space_after = DocPt(2)
    run = p_img.add_run()
    run.add_picture(str(path), width=DocInches(width_in))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = DocPt(8)
    rc = p_cap.add_run(caption)
    set_doc_run_font(rc, 9.5, False, MUTED_DOC)


# ---------------------------------------------------------------------------
# Build DOCX Report
# ---------------------------------------------------------------------------
def build_docx() -> dict[str, int]:
    doc = Document()
    # Configure margins
    for sec in doc.sections:
        sec.top_margin = DocInches(0.75)
        sec.bottom_margin = DocInches(0.75)
        sec.left_margin = DocInches(0.75)
        sec.right_margin = DocInches(0.75)
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("A130E105 ｜ 信用卡交易異常偵測專案完整報告")
        set_doc_run_font(rh, 8.5, False, MUTED_DOC)
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rf = ftr.add_run("Credit Card Anomaly Detection Report — 2026-12-30 (AGY)")
        set_doc_run_font(rf, 8.5, False, MUTED_DOC)

    # Cover page
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = DocPt(90)
    add_doc_para(doc, "CREDIT CARD ANOMALY DETECTION PROJECT REPORT", 11, True, TEAL_DOC, 8, WD_ALIGN_PARAGRAPH.CENTER)
    add_doc_para(doc, "信用卡交易異常偵測\n機器學習專案完整說明報告", 26, True, NAVY_DOC, 14, WD_ALIGN_PARAGRAPH.CENTER)
    add_doc_para(doc, "10 種基本分類演算法 × SMOTE / ADASYN × PCA / t-SNE / UMAP × Gradio / FastAPI",
                 12, False, MUTED_DOC, 28, WD_ALIGN_PARAGRAPH.CENTER)

    kpi_tbl = doc.add_table(rows=2, cols=4)
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    kpi_headers = ["最佳模型", "最高 PR-AUC", "最高 F1-Score", "資料規模"]
    kpi_vals = [
        f"{model_info['best_stage1_algorithm']} ({model_info['best_stage1_sampler']})",
        f"{best_row['PR_AUC']:.4f}",
        f"{best_row['F1']:.4f}",
        f"{model_info['dataset_rows']:,} 筆",
    ]
    for c in range(4):
        ch = kpi_tbl.cell(0, c)
        set_cell_shading(ch, "0F2A4A")
        p = ch.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_doc_run_font(p.add_run(kpi_headers[c]), 10, True, DocRGB(0xFF, 0xFF, 0xFF))
        cv = kpi_tbl.cell(1, c)
        set_cell_shading(cv, "E0F2FE")
        pv = cv.paragraphs[0]
        pv.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_doc_run_font(pv.add_run(kpi_vals[c]), 11.5, True, NAVY_DOC)

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_before = DocPt(120)
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_doc_run_font(
        p_meta.add_run("學號：A130E105\n日期：2026-12-30\n實作模型：AGY\n資料來源：creditcard.csv（284,807 筆交易）"),
        11.5, True, TEXT_DOC
    )
    doc.add_page_break()

    # Chapter 1
    add_doc_heading(doc, "第 1 章　專題背景、目標與環境建置", 1)
    add_doc_para(
        doc,
        "信用卡盜刷偵測是金融風控領域最具代表性的極端不平衡分類問題。在真實交易環境中，正常交易佔絕大多數，盜刷交易極為稀少，若模型漏抓（False Negative）將產生直接金流損失，若過度誤報（False Positive）則會中斷正常消費、損及用戶體驗。本專案旨在透過嚴謹且無資料洩漏之機器學習實驗流程，比較 10 種基本分類演算法（含 4 種集成學習方法）、2 種過採樣技術（SMOTE、ADASYN）以及 3 種降維方法（PCA、t-SNE、UMAP），最終選出最佳模型並建置 Gradio 互動網站與 FastAPI 預測服務。"
    )
    add_doc_heading(doc, "1.1 Python 環境與套件檢查結果", 2)
    add_doc_para(doc, "本機 Python 環境為 3.10.6（20 核心 CPU）。盤點專案所需 18 項套件後，既有 16 項已安裝並保留未重複安裝，僅補裝缺少之 xgboost 3.2.0 與 lightgbm 4.7.0（自動補上相依 narwhals 2.30.0），全部 18 項均通過實際 import 驗證。")
    add_doc_table(doc, ["類別", "套件與驗證版本", "狀態"], [
        ["數值與資料", "numpy 2.2.6、pandas 2.3.3、scipy 1.15.3", "原已安裝"],
        ["機器學習", "scikit-learn 1.7.2、imbalanced-learn 0.14.2、umap-learn 0.6.1", "原已安裝"],
        ["梯度提升樹", "xgboost 3.2.0、lightgbm 4.7.0（相依 narwhals 2.30.0）", "本次新裝"],
        ["視覺化與儲存", "matplotlib 3.10.9、seaborn 0.13.2、joblib 1.6.0", "原已安裝"],
        ["網站與 API", "gradio 6.34.0、fastapi 0.162.5、uvicorn 0.54.0、pydantic 2.14.4", "原已安裝"],
        ["報告自動化", "python-pptx 1.0.2、python-docx 1.2.0、pillow 12.3.0", "原已安裝"],
    ], font_size=9.0)

    # Chapter 2
    add_doc_heading(doc, "第 2 章　資料集探索與實驗設計", 1)
    add_doc_heading(doc, "2.1 資料集統計", 2)
    add_doc_bullet(doc, "總筆數與欄位：", "284,807 筆、31 欄（30 個數值特徵 Time、V1–V28、Amount 與標籤 Class）。")
    add_doc_bullet(doc, "類別分布：", "正常交易 284,315 筆（99.8273%）；盜刷交易 492 筆（0.1727%），極度不平衡。")
    add_doc_bullet(doc, "資料品質：", "無缺失值（0 筆）；重複列 1,081 筆保留以對齊公開基準。")
    add_doc_bullet(doc, "Amount 分布：", "平均 88.35、標準差 250.12、中位數 22.00、最大值 25,691.16（需標準化）。")

    add_doc_heading(doc, "2.2 防資料洩漏與抽樣策略", 2)
    add_doc_para(doc, "為確保評估指標真實反映線上推論能力，本專案先執行 80/20 分層切分（random_state=42）：訓練集 227,845 筆（正常 227,451、盜刷 394）、測試集 56,962 筆（正常 56,864、盜刷 98）。所有 StandardScaler、SMOTE、ADASYN、PCA 與 UMAP 皆僅在訓練集上 fit。針對運算耗時較長之方法採取「保留全部盜刷樣本、僅對正常樣本抽樣」策略：")
    add_doc_table(doc, ["階段 / 方法", "訓練集抽樣筆數", "測試集筆數", "備註"], [
        ["8 種主力分類模型", "227,845（過採樣約 454,902）", "56,962", "全量訓練與評估"],
        ["KNN", "20,000 正常＋394 盜刷（20,394）", "56,962", "加速距離搜尋"],
        ["SVM (RBF)", "10,000 正常＋394 盜刷（10,394）", "56,962", "避免核計算過久"],
        ["PCA (10D)", "227,845 全量", "56,962", "支援 .transform()，僅 0.02s"],
        ["UMAP (10D)", "20,000 正常＋394 盜刷（20,394）", "56,962", "支援 .transform()，142.6s"],
        ["t-SNE (2D)*", "10,000 正常＋394 盜刷（10,394）", "5,000 正常＋98 盜刷", "無 .transform()，聯合轉導式嵌入"],
    ], font_size=8.8)
    add_doc_para(doc, "註：搭配 Original 原始資料時，支援權重調整之模型啟用 class_weight='balanced' / scale_pos_weight；搭配 SMOTE / ADASYN 時關閉加權，避免重複懲罰多數類。評估指標以 PR-AUC 為核心，輔以 F1、Recall、Precision 與 ROC-AUC。", 9.5, False, MUTED_DOC)

    # Chapter 3
    add_doc_heading(doc, "第 3 章　演算法、重採樣與降維方法說明", 1)
    add_doc_para(doc, "本專案於 algorithms/ 子目錄撰寫了 15 份精簡演算法說明文件與對應範例程式碼，總表整理如下：")
    add_doc_table(doc, ["編號", "名稱", "類別", "核心特點", "對應檔案"], [
        ["01", "Logistic Regression", "線性模型", "極速、可解釋，線性基準", "01_logistic_regression.md"],
        ["02", "Decision Tree", "樹模型", "規則直覺，但單樹易過擬合", "02_decision_tree.md"],
        ["03", "KNN", "距離模型", "局部相似性投票，大資料推論慢", "03_knn.md"],
        ["04", "Gaussian NB", "機率模型", "速度最快，獨立假設較弱", "04_naive_bayes.md"],
        ["05", "SVM (RBF)", "核函數", "高維最大邊界，大資料耗時", "05_svm.md"],
        ["06", "MLP", "神經網路", "非線性表徵強，本專案冠軍", "06_mlp.md"],
        ["07", "Random Forest", "Bagging", "穩健抗雜訊，誤報極低", "07_random_forest.md"],
        ["08", "AdaBoost", "Boosting", "強化錯題權重，怕邊界雜訊", "08_adaboost.md"],
        ["09", "XGBoost", "GBDT", "二階梯度＋正則化，高召回極速", "09_xgboost.md"],
        ["10", "LightGBM", "Histogram GBDT", "Leaf-wise 極速訓練", "10_lightgbm.md"],
        ["11", "SMOTE", "過採樣", "少數類近鄰線性插值合成", "11_smote.md"],
        ["12", "ADASYN", "過採樣", "依邊界難度自適應合成", "12_adasyn.md"],
        ["13", "PCA", "線性降維", "保留最大變異，支援 .transform()", "13_pca.md"],
        ["14", "t-SNE", "流形降維", "局部群聚清晰，無 .transform()", "14_tsne.md"],
        ["15", "UMAP", "流形降維", "兼顧局部全域，支援 .transform()", "15_umap.md"],
    ], font_size=8.2)

    # Chapter 4: Full 30-row results + 3 charts
    doc.add_page_break()
    add_doc_heading(doc, "第 4 章　第一階段實驗結果：30 組模型完整比較", 1)
    add_doc_para(doc, "依 PR-AUC 由高至低排序，列出全部 30 組模型於全量測試集（56,962 筆，含 98 筆盜刷）之完整實測數據（總執行時間含第二階段共 1,404.65 秒）：")
    full_30_rows = []
    for idx, (_, r) in enumerate(df_30.iterrows(), start=1):
        full_30_rows.append([
            str(idx),
            r["Algorithm"],
            r["Sampler"],
            f"{int(r['Train_Used_Rows']):,}",
            f"{r['PR_AUC']:.4f}",
            f"{r['F1']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['Precision']:.4f}",
            f"{r['ROC_AUC']:.4f}",
            f"{int(r['TP'])}/{int(r['FP'])}",
            f"{r['Fit_Time_s']:.2f}",
        ])
    add_doc_table(
        doc,
        ["#", "演算法", "策略", "訓練筆數", "PR-AUC", "F1", "Recall", "Prec.", "ROC-AUC", "TP/FP", "訓練(s)"],
        full_30_rows,
        font_size=7.4,
        highlight_row=0,
    )
    add_doc_heading(doc, "4.1 第一階段視覺化圖表與分析", 2)
    add_doc_image(doc, RESULTS_DIR / "comparison_30_models.png", "圖 4-1：30 組模型 PR-AUC 與 F1-Score 長條比較圖", 6.5)
    add_doc_image(doc, RESULTS_DIR / "comparison_30_pr_auc_heatmap.png", "圖 4-2：30 組模型多指標熱力圖", 6.0)
    add_doc_image(doc, RESULTS_DIR / "roc_pr_curves_top5.png", "圖 4-3：前 5 名模型 ROC 與 Precision-Recall 曲線", 6.4)
    add_doc_bullet(doc, "冠軍模型：", "MLP (Original) 取得最高 PR-AUC (0.8713)、最高 F1 (0.8497)，在 98 筆盜刷中攔截 82 筆、僅誤報 13 筆。")
    add_doc_bullet(doc, "速度效能王：", "XGBoost (Original) 訓練僅 1.21s、PR-AUC 達 0.8647、Recall 0.8878；LightGBM (Original) 訓練僅 0.79s、PR-AUC 0.8471。")
    add_doc_bullet(doc, "過採樣觀察：", "SMOTE 與 ADASYN 皆顯著提高平均 Recall，但因 1:1 合成邊界點容易帶來偽陽性，整體 F1 低於 Original 成本敏感加權組；其中 Random Forest + SMOTE（PR-AUC 0.8544）是少數受惠組合。")

    # Chapter 5: DR Comparison
    doc.add_page_break()
    add_doc_heading(doc, "第 5 章　第二階段實驗結果：降維前後比較", 1)
    add_doc_para(doc, "挑選第一階段各演算法表現最佳的前 3 名（MLP Original、XGBoost Original、Random Forest SMOTE），分別搭配原始 30 維、PCA (10D)、t-SNE (2D)* 與 UMAP (10D) 進行比較。")
    dr_doc_rows = []
    for _, r in df_dr.iterrows():
        dr_doc_rows.append([
            f"{r['Algorithm']} ({r['Sampler']})",
            r["DR_Method"],
            str(int(r["Dims"])),
            "是" if r["Inductive"] else "否",
            f"{int(r['Test_Rows']):,}",
            f"{r['PR_AUC']:.4f}",
            f"{r['F1']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['Precision']:.4f}",
            f"{r['DR_Time_s']:.2f}",
        ])
    add_doc_table(
        doc,
        ["模型", "降維", "維度", "可推論", "測試筆數", "PR-AUC", "F1", "Recall", "Prec.", "降維(s)"],
        dr_doc_rows,
        font_size=7.9,
        highlight_row=0,
    )
    add_doc_para(
        doc,
        "研究限制註記（*t-SNE）：sklearn.manifold.TSNE 不支援 .transform()，本實驗採抽樣聯合嵌入（訓練 10,394＋測試 5,098），無法用於線上即時推論；且因測試集盜刷比例為 98/5,098 = 1.92%（遠高於全量 0.172%），其 PR-AUC 與 Precision 會受到結構性拉高，不可與全量結果等權比較。",
        9.0, True, DocRGB(0xB9, 0x1C, 0x1C)
    )
    add_doc_image(doc, RESULTS_DIR / "comparison_dr_models.png", "圖 5-1：前 3 名演算法搭配 PCA / t-SNE / UMAP 效能比較圖", 6.5)
    add_doc_image(doc, RESULTS_DIR / "dr_2d_visualization.png", "圖 5-2：訓練集（Normal=6,000 + Fraud=394）降維 2D 視覺化散佈圖", 6.5)
    add_doc_bullet(doc, "原始 30 維最佳：", "由於 V1–V28 原本即為 PCA 主成分，再做 PCA (10D) 僅保留 39.11% 變異量，造成效能下降 0.07–0.12。")
    add_doc_bullet(doc, "UMAP 表現：", "雖支援 .transform()，但在抽樣與無監督壓縮下 PR-AUC 降至 0.4977–0.6360 且耗時 142.6s，更適合作為視覺化工具。")

    # Chapter 6: Best Model & System Architecture
    doc.add_page_break()
    add_doc_heading(doc, "第 6 章　最佳模型分析與網站／API 系統架構", 1)
    add_doc_heading(doc, "6.1 最佳模型（MLP Original）混淆矩陣", 2)
    add_doc_table(doc, ["實際 \\ 預測", "預測正常 (0)", "預測盜刷 (1)"], [
        ["實際正常 (0)", f"TN = {int(best_row['TN']):,}（正確放行）", f"FP = {int(best_row['FP'])}（誤報率 0.023%）"],
        ["實際盜刷 (1)", f"FN = {int(best_row['FN'])}（漏抓）", f"TP = {int(best_row['TP'])}（召回率 83.67%）"],
    ], font_size=9.5)
    add_doc_para(doc, f"推論 56,962 筆測試資料僅需 {best_row['Pred_Time_s']:.3f} 秒（平均約 1 µs/筆），已序列化保存為 results/best_model.joblib 與 results/scaler.joblib。")

    add_doc_heading(doc, "6.2 Gradio 網站（app_gradio.py）與 FastAPI 服務（app_api.py）", 2)
    add_doc_para(doc, "兩項服務均採用純標準框架，直接讀取 results/ 下之 CSV、JSON、PNG、MD 與 joblib 最佳模型，並透過 results/sample_transactions.json 快取真實測試範例以避免重讀 150MB 原始檔。")
    add_doc_table(doc, ["元件", "端點 / 分頁", "功能與實測結果"], [
        ["Gradio (Port 7860)", "5 大互動分頁", "專案總覽與報告、30 組篩選表、降維比較表、5 張圖表、單筆偵測測試"],
        ["FastAPI (Port 8000)", "GET /health", "健康檢查，回傳最佳模型 PR-AUC 0.8713 / F1 0.8497"],
        ["FastAPI", "GET /api/results/baseline", "30 組模型結果（支援 sampler / top_n 篩選）"],
        ["FastAPI", "GET /api/results/dr", "12 組降維前後比較結果"],
        ["FastAPI", "GET /api/report", "回傳 experiment_summary.md 報告全文"],
        ["FastAPI", "GET /api/charts/{filename}", "回傳 PNG 圖表（含白名單防路徑穿越驗證）"],
        ["FastAPI", "POST /api/predict", "正常範例預測 0.0003%（低風險）；盜刷範例預測 95.74%（高風險）"],
    ], font_size=8.6)

    # Chapter 7: Conclusion & Appendix
    add_doc_heading(doc, "第 7 章　結論、研究限制與未來方向", 1)
    add_doc_bullet(doc, "最佳方案：", "推薦以 MLP (Original)（原始 30 維＋StandardScaler）作為線上主力部署模型；若需高召回或極速重訓，建議以 XGBoost (Original) 或 LightGBM (Original) 作為備選。")
    add_doc_bullet(doc, "研究限制：", "KNN / SVM / UMAP / t-SNE 因運算成本採用訓練集抽樣；t-SNE 無 .transform() 僅適離線分析；尚未進行系統化超參數網格搜尋與門檻最佳化。")
    add_doc_bullet(doc, "未來方向：", "後續可加入 Threshold Tuning、部分過採樣（sampling_strategy=0.1~0.3）、SHAP 可解釋性分析、交叉驗證穩定度評估，以及雲端部署與 GitHub / Google Drive 備份。")

    add_doc_heading(doc, "附錄 A　程式碼與專案產出結構", 1)
    add_doc_table(doc, ["檔案 / 目錄", "說明"], [
        ["algorithms/01_*.md ~ 15_*.md", "10 分類、2 重採樣、3 降維之原理與範例程式（共 15 份＋README＋required_packages.md）"],
        ["installed_packages_check.md", "本機 Python 3.10.6 套件檢查與補裝驗證報告"],
        ["run_experiments.py", "完整自動化訓練、評估、存檔與繪圖腳本"],
        ["results/", "CSV（30 組＋降維）、JSON、5 張 PNG、experiment_summary.md、best_model.joblib、scaler.joblib"],
        ["app_gradio.py / app_api.py", "Gradio 互動網站與 FastAPI REST API 服務"],
        ["generate_reports.py", "自動生成 PPTX 與 DOCX 專案報告之腳本"],
        [PPTX_PATH.name, "40 頁 4:3 高科技風格專案成果簡報"],
        [DOCX_PATH.name, "本份 Word 完整專案說明報告"],
    ], font_size=8.6)

    doc.save(str(DOCX_PATH))
    return {"paragraphs": len(doc.paragraphs), "tables": len(doc.tables)}


def main() -> None:
    slides = build_pptx()
    doc_stats = build_docx()
    pptx_mb = PPTX_PATH.stat().st_size / (1024 * 1024)
    docx_mb = DOCX_PATH.stat().st_size / (1024 * 1024)
    print(f"[PPTX] Saved: {PPTX_PATH.name} | slides={slides} | size={pptx_mb:.2f} MB")
    print(f"[DOCX] Saved: {DOCX_PATH.name} | paragraphs={doc_stats['paragraphs']} | tables={doc_stats['tables']} | size={docx_mb:.2f} MB")


if __name__ == "__main__":
    main()

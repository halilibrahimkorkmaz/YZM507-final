"""
AŞAMA 9 (KİLİT SONRASI RAPORLAMA TABLO VE GÖRSELLERİ) — Yönerge Sayfa 11, 12, 15, 18, 19 ve Bölüm B6 Çıktıları:
- YALNIZCA LOCK.json mevcutken çalışır (A2).
- Üretilen zorunlu görsel ve tablolar:
  1. figures/fig_dual_pipeline_flowchart.png : İki işlem hattı tek paralel akış şemasında.
  2. figures/count_per_frame.png             : TRA vs A vs B kare başına çekirdek sayıları (B6).
  3. figures/confusion_test.png              : A ve B için D06, D07, D12, D14, D15, D16 TEST karışıklık
                                               matrisleri ('Karar Yok' sütunu ile, B6) + confusion_test.csv.
  4. d15_vs_d06_d07.csv                      : D15 vs D06 ve D07 yüzde puan farkları (A/B, val/test, B6).
  5. common_frames_comparison.csv            : D12–D14 ve D16 ortak kare karşılaştırmaları (A vs B ve D12 vs D16, B6).
  6. table1_segmentation_template.csv, table2_feature_separation_48rows.csv, table3_all32_experiments.csv,
     example_frame_vote_walkthrough.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def draw_dual_pipeline_flowchart(fig_dir: Path) -> Path:
    """Word Sayfa 12 Bölüm 2 & Sayfa 15 Şekil 1: İki paralel işlem hattını tek akış şemasında çizer."""
    fig, ax = plt.subplots(figsize=(12.4, 9.2), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(cx, cy, w, h, text, bg="#F8FAFC", edge="#1E3A8A", fg="#0F172A", fs=8.8, bold=True):
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=bg, edgecolor=edge, linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(
            cx, cy, text, ha="center", va="center", fontsize=fs,
            color=fg, fontweight="bold" if bold else "normal", linespacing=1.28,
        )

    def arrow(x0, y0, x1, y1, clr="#334155"):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.4", color=clr, lw=1.5),
        )

    box(
        50, 93.5, 86, 8.2,
        "Fluo-N2DH-GOWT1 Eğitim Arşivi • Sekans 01 (Sınıf 0) & Sekans 02 (Sınıf 1) • Seed = 29035\n"
        "Ortak Zaman Blokları: Test 000–016 (34 kare) | Doğrulama 022–037 (32 kare) | Geliştirme 043–091 (98 kare) | Tampon 017–021, 038–042 Dışarıda",
        bg="#0F172A", edge="#0F172A", fg="white", fs=8.7,
    )

    arrow(50, 89.2, 26, 84.5)
    arrow(50, 89.2, 74, 84.5)

    box(26, 80.5, 42, 6.8, "YÖNTEM A — Vizedeki Klasik Yöntem (Pipeline_D)\n(Eğitim gerektirmez; sabit algoritma zinciri)", bg="#1E3A8A", edge="#1E3A8A", fg="white", fs=8.7)
    box(74, 80.5, 42, 6.8, "YÖNTEM B — Sıfırdan Eğitilen 2B U-Net\n(4 seviye: 16–32–64–128, darboğaz 256; ST/SEG hedef)", bg="#0F766E", edge="#0F766E", fg="white", fs=8.7)

    arrow(26, 76.9, 26, 72.8)
    arrow(74, 76.9, 74, 72.8)

    box(26, 68.8, 42, 7.2, "Gaussian 5×5 (σ=1.2) Ön Filtre\n+ Logaritmik Dönüşüm s = c·ln(1+r) (p99.9)", bg="#EFF6FF", edge="#1D4ED8", fs=8.3, bold=False)
    box(74, 68.8, 42, 7.2, "Yalnızca Train [lo, hi] ile [0, 1] Ölçekleme\n+ 256×256 Yama Kesimi (Adım 256, 16 yama/kare)", bg="#F0FDFA", edge="#0D9488", fs=8.3, bold=False)

    arrow(26, 65.0, 26, 61.0)
    arrow(74, 65.0, 74, 61.0)

    box(26, 57.0, 42, 7.2, "Küresel Otsu Eşikleme\n→ 1024×1024 Ham İkili Maske", bg="#EFF6FF", edge="#1D4ED8", fs=8.3, bold=False)
    box(74, 57.0, 42, 7.2, "Adam (lr=0.001, BS=8, BCE+Dice, Patience=5)\nSigmoid ≥ 0.50 → 1024×1024 Birleşmiş İkili Maske", bg="#F0FDFA", edge="#0D9488", fs=8.3, bold=False)

    arrow(26, 53.2, 26, 49.2)
    arrow(74, 53.2, 74, 49.2)

    box(26, 45.0, 42, 7.6, "Tam Kare Ortak Son İşlem & Ayrıştırma (A)\nOpen+Close+Delik Doldurma+Watershed (Val Seçimi)", bg="#DBEAFE", edge="#1E40AF", fs=8.2)
    box(74, 45.0, 42, 7.6, "Tam Kare Ortak Son İşlem & Ayrıştırma (B)\nOpen+Close+Delik Doldurma+Watershed (Val Seçimi)", bg="#CCFBF1", edge="#115E59", fs=8.2)

    arrow(26, 41.0, 26, 37.0)
    arrow(74, 41.0, 74, 37.0)

    box(26, 32.5, 42, 8.2, "A Çekirdek Tablosu (cells.csv [A])\nHam Maske-İçi 24 Öznitelik + D15 Normalize GLCM\n+ Kare Başına 24×3=72 İstatistik (frames.csv [A])", bg="#F8FAFC", edge="#1E3A8A", fs=8.0, bold=False)
    box(74, 32.5, 42, 8.2, "B Çekirdek Tablosu (cells.csv [B])\nHam Maske-İçi 24 Öznitelik + D15 Normalize GLCM\n+ Kare Başına 24×3=72 İstatistik (frames.csv [B])", bg="#F8FAFC", edge="#0F766E", fs=8.0, bold=False)

    arrow(26, 28.2, 26, 24.4)
    arrow(74, 28.2, 74, 24.4)

    box(26, 20.5, 42, 7.0, "A Train-Only İstatistik & Seçim (selection.csv)\nMedyan Doldurma • Fisher • |Spearman|<0.90 • z-Puanı", bg="#EFF6FF", edge="#1D4ED8", fs=7.9, bold=False)
    box(74, 20.5, 42, 7.0, "B Train-Only İstatistik & Seçim (selection.csv)\nMedyan Doldurma • Fisher • |Spearman|<0.90 • z-Puanı", bg="#F0FDFA", edge="#0D9488", fs=7.9, bold=False)

    arrow(26, 16.8, 15.5, 13.0)
    arrow(26, 16.8, 36.5, 13.0)
    arrow(74, 16.8, 63.5, 13.0)
    arrow(74, 16.8, 84.5, 13.0)

    box(15.5, 9.5, 20, 6.2, "A Çekirdek (12)\nD01–D11, D15", bg="#1E3A8A", edge="#1E3A8A", fg="white", fs=8.0)
    box(36.5, 9.5, 20, 6.2, "A Kare (4)\nD12–D14, D16", bg="#1E40AF", edge="#1E40AF", fg="white", fs=8.0)
    box(63.5, 9.5, 20, 6.2, "B Çekirdek (12)\nD01–D11, D15", bg="#0F766E", edge="#0F766E", fg="white", fs=8.0)
    box(84.5, 9.5, 20, 6.2, "B Kare (4)\nD12–D14, D16", bg="#115E59", edge="#115E59", fg="white", fs=8.0)

    for x_src in (15.5, 36.5, 63.5, 84.5):
        arrow(x_src, 6.2, 50, 3.8)

    box(
        50, 2.0, 88, 3.4,
        "LOCK.json Kilit Doğrulaması Sonrası Değerlendirme: GT_full / Kısmi GT Nesne / ST, TRA Sayım, 32 Deney (metrics.csv) & 3 Kontrol",
        bg="#0F172A", edge="#0F172A", fg="white", fs=8.0,
    )

    out_p = fig_dir / "fig_dual_pipeline_flowchart.png"
    fig.tight_layout()
    fig.savefig(str(out_p), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def draw_frame_counts_timeseries(root: Path, fig_dir: Path) -> Path:
    """B6 & Word Sayfa 12 Bölüm 3: figures/count_per_frame.png (TRA vs A vs B kare başına çekirdek sayıları)."""
    df_inv = pd.read_csv(root / "inventory.csv", dtype={"sequence": str})
    df_seg = pd.read_csv(root / "segmentation.csv", dtype={"sequence": str}, keep_default_na=False)
    df_seg["frame"] = pd.to_numeric(df_seg["frame"])
    df_seg["pred_count"] = pd.to_numeric(df_seg["pred_count"])

    fig, axes = plt.subplots(2, 1, figsize=(13.2, 6.8), dpi=175, sharex=True)
    for r_i, seq in enumerate(("01", "02")):
        ax = axes[r_i]
        inv_s = df_inv[df_inv["sequence"] == seq].sort_values("frame")
        seg_a = df_seg[(df_seg["sequence"] == seq) & (df_seg["method"] == "A")].sort_values("frame")
        seg_b = df_seg[(df_seg["sequence"] == seq) & (df_seg["method"] == "B")].sort_values("frame")

        ax.axvspan(-0.5, 16.5, color="#DBEAFE", alpha=0.35, label="Test (000–016)" if r_i == 0 else None)
        ax.axvspan(16.5, 21.5, color="#CBD5E1", alpha=0.55, hatch="//", label="Tampon (017–021, 038–042 • Dışarıda)" if r_i == 0 else None)
        ax.axvspan(21.5, 37.5, color="#FEF3C7", alpha=0.45, label="Doğrulama (022–037)" if r_i == 0 else None)
        ax.axvspan(37.5, 42.5, color="#CBD5E1", alpha=0.55, hatch="//")
        ax.axvspan(42.5, 91.5, color="#DCFCE7", alpha=0.32, label="Geliştirme / Train (043–091)" if r_i == 0 else None)

        ax.plot(inv_s["frame"], inv_s["tra_count"], "-", color="#0F172A", lw=2.0, label="Gerçek Çekirdek Sayısı (GT/TRA)")
        ax.plot(seg_a["frame"], seg_a["pred_count"], "o", ms=3.8, color="#1D4ED8", alpha=0.88, label="Yöntem A Tahmini (Klasik)")
        ax.plot(seg_b["frame"], seg_b["pred_count"], "s", ms=3.6, color="#DC2626", alpha=0.85, label="Yöntem B Tahmini (U-Net)")

        ax.set_title(f"Sekans {seq} (Sınıf {0 if seq == '01' else 1}) — Kare Numarasına Göre Gerçek (TRA) ve Tahminî (A, B) Çekirdek Sayıları", fontsize=9.8, fontweight="bold")
        ax.set_ylabel("Çekirdek Sayısı")
        ax.grid(True, ls="--", alpha=0.35)
        if r_i == 0:
            ax.legend(loc="upper left", ncol=4, fontsize=7.8, framealpha=0.92)

    axes[1].set_xlabel("Zaman Karesi İndeksi (t000 – t091)")
    axes[1].set_xlim(-0.5, 91.5)
    fig.tight_layout()
    out_p = fig_dir / "count_per_frame.png"
    fig.savefig(str(out_p), dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def draw_test_confusion_matrices_12(root: Path, fig_dir: Path) -> Path:
    """
    B6 & Word Sayfa 12 Bölüm 3:
    A ve B için D06, D07, D12, D14, D15 ve D16 TEST karışıklık matrisleri (12 matris; 'Karar Yok' sütunu ile)
    -> confusion_test.csv ve figures/confusion_test.png.
    """
    df_m = pd.read_csv(root / "metrics.csv", keep_default_na=False)
    focus = ["D06", "D07", "D12", "D14", "D15", "D16"]

    cm_rows = []
    fig, axes = plt.subplots(2, 6, figsize=(17.6, 5.9), dpi=175)
    for r_i, m_code in enumerate(("A", "B")):
        for c_j, exp_c in enumerate(focus):
            ax = axes[r_i, c_j]
            row = df_m[(df_m["split"] == "test") & (df_m["method"] == m_code) & (df_m["experiment"] == exp_c)].iloc[0]
            is_frame = (str(row["unit"]) == "frame")

            mat = np.array([
                [int(row["cm_r0_p0"]), int(row["cm_r0_p1"]), int(row["cm_r0_p_nodec"])],
                [int(row["cm_r1_p0"]), int(row["cm_r1_p1"]), int(row["cm_r1_p_nodec"])],
            ], dtype=int)
            x_lbls = ["Tah. 0", "Tah. 1", "Karar Yok"]

            cm_rows.append({
                "split": "test",
                "method": m_code,
                "experiment": exp_c,
                "exp_full_id": f"{m_code}-{exp_c}",
                "unit": str(row["unit"]),
                "true0_pred0": int(row["cm_r0_p0"]),
                "true0_pred1": int(row["cm_r0_p1"]),
                "true0_karar_yok": int(row["cm_r0_p_nodec"]),
                "true1_pred0": int(row["cm_r1_p0"]),
                "true1_pred1": int(row["cm_r1_p1"]),
                "true1_karar_yok": int(row["cm_r1_p_nodec"]),
                "balanced_accuracy": row["balanced_accuracy"],
                "f1_pos1": row["f1_pos1"],
            })

            ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(int(mat.max()), 1))
            for ir in range(mat.shape[0]):
                for ic in range(mat.shape[1]):
                    val_ij = mat[ir, ic]
                    txt_clr = "white" if val_ij > 0.55 * max(int(mat.max()), 1) else "#0F172A"
                    ax.text(ic, ir, str(val_ij), ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_clr)

            ax.set_xticks(range(len(x_lbls)))
            ax.set_xticklabels(x_lbls, fontsize=7.0)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Gerçek 0", "Gerçek 1"], fontsize=7.5)
            ba_txt = f"{float(row['balanced_accuracy']):.3f}" if row["balanced_accuracy"] != "NA" else "NA"
            f1_txt = f"{float(row['f1_pos1']):.3f}" if row["f1_pos1"] != "NA" else "NA"
            ax.set_title(
                f"{m_code}-{exp_c} ({'Kare' if is_frame else 'Çekirdek'})\n"
                f"Deng.Doğ={ba_txt} | F1={f1_txt}",
                fontsize=8.1, fontweight="bold",
            )

    pd.DataFrame(cm_rows).to_csv(root / "confusion_test.csv", index=False, encoding="utf-8", na_rep="NA")
    fig.suptitle("Aşama 7 — Bağımsız Test Kümesi Karışıklık Matrisleri (Satır: Gerçek Sınıf, Sütun: Tahmin 0 / Tahmin 1 / Karar Yok)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_p = fig_dir / "confusion_test.png"
    fig.savefig(str(out_p), dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def _fmt_num_or_na(v: object, digits: int = 4) -> float | str:
    if v == "NA" or v == "" or pd.isna(v):
        return "NA"
    return round(float(v), digits)


def export_formatted_report_tables(root: Path) -> dict:
    """Sayfa 11, 18, 19 ve B6 fark tablolarını üretir."""
    # 1) Tablo 1 şablonu (NA metin olarak korunur)
    df_seg_sum = pd.read_csv(root / "segmentation_summary.csv", dtype=str, keep_default_na=False)
    df_seg_sum.to_csv(root / "table1_segmentation_template.csv", index=False, encoding="utf-8")

    # 2) Tablo 2 şablonu (24 özellik x 2 yöntem = 48 satır; ort ± ss geçerli imputasyon öncesi değerlerden!)
    df_sel = pd.read_csv(root / "selection.csv", keep_default_na=False)
    nuc_sel = df_sel[df_sel["level"] == "nucleus_24"].copy()
    t2_rows = []
    for m_code in ("A", "B"):
        sub = nuc_sel[nuc_sel["method"] == m_code].copy()
        sub["fisher_rank"] = sub["fisher_rank"].astype(int)
        sub = sub.sort_values("fisher_rank")
        for _, r in sub.iterrows():
            c0_str = (
                f"{float(r['class0_mean']):.4f} ± {float(r['class0_std_ddof1']):.4f}"
                if r["class0_mean"] != "NA" and r["class0_std_ddof1"] != "NA"
                else "NA"
            )
            c1_str = (
                f"{float(r['class1_mean']):.4f} ± {float(r['class1_std_ddof1']):.4f}"
                if r["class1_mean"] != "NA" and r["class1_std_ddof1"] != "NA"
                else "NA"
            )
            t2_rows.append({
                "Yontem": m_code,
                "Oznitelik": r["feature"],
                "Seq01_ort_ss": c0_str,
                "Seq02_ort_ss": c1_str,
                "Fisher": round(float(r["fisher_score"]), 4),
                "Cohen_d": round(float(r["cohen_d"]), 4),
                "Fisher_Sira": int(r["fisher_rank"]),
                "Secildi_Top10": int(r["selected_top10"]),
                "Secim_Sirasi": r["selection_order_top10"],
                "Ertelendi_Spearman090": int(r["deferred_by_spearman_ge_090"]),
            })
    pd.DataFrame(t2_rows).to_csv(root / "table2_feature_separation_48rows.csv", index=False, encoding="utf-8")

    # 3) Tablo 3 şablonu (32 deney x val/test + %95 Wilson GA ve bağımsızlık notu)
    df_m = pd.read_csv(root / "metrics.csv", keep_default_na=False)
    t3_rows = []
    for _, r in df_m.iterrows():
        t3_rows.append({
            "Grup": r["split"],
            "Deney": r["exp_full_id"],
            "Birim": "Kare" if r["unit"] == "frame" else "Çekirdek",
            "n0_n1": f"{int(r['n_class0'])} / {int(r['n_class1'])}",
            "n_toplam": int(r["n_total"]),
            "Boyut": str(r["dimension"]),
            "Karar_Kapsami": _fmt_num_or_na(r["decision_coverage"], 4),
            "Dogruluk": _fmt_num_or_na(r["accuracy"], 4),
            "Dogruluk_Wilson95": (
                f"[{float(r['acc_wilson95_low']):.4f}, {float(r['acc_wilson95_high']):.4f}]"
                if r.get("acc_wilson95_low", "NA") != "NA"
                else "NA"
            ),
            "Dengeli_Dogruluk": _fmt_num_or_na(r["balanced_accuracy"], 4),
            "Dengeli_Wilson95": (
                f"[{float(r['bal_acc_wilson95_low']):.4f}, {float(r['bal_acc_wilson95_high']):.4f}]"
                if r.get("bal_acc_wilson95_low", "NA") != "NA"
                else "NA"
            ),
            "Kesinlik": _fmt_num_or_na(r["precision_pos1"], 4),
            "Duyarlilik": _fmt_num_or_na(r["recall_pos1"], 4),
            "F1": _fmt_num_or_na(r["f1_pos1"], 4),
            "Bagimsizlik_Notu": r.get("independence_note", ""),
        })
    pd.DataFrame(t3_rows).to_csv(root / "table3_all32_experiments.csv", index=False, encoding="utf-8")

    # 4) B6 & Sayfa 18: d15_vs_d06_d07.csv (yüzde puan farkı, A/B, val/test)
    def _pp_diff(a_val: object, b_val: object) -> float | str:
        if a_val == "NA" or b_val == "NA":
            return "NA"
        return round((float(a_val) - float(b_val)) * 100.0, 2)

    d15_rows = []
    for sp in ("val", "test"):
        for m_code in ("A", "B"):
            r06 = df_m[(df_m["split"] == sp) & (df_m["method"] == m_code) & (df_m["experiment"] == "D06")].iloc[0]
            r07 = df_m[(df_m["split"] == sp) & (df_m["method"] == m_code) & (df_m["experiment"] == "D07")].iloc[0]
            r15 = df_m[(df_m["split"] == sp) & (df_m["method"] == m_code) & (df_m["experiment"] == "D15")].iloc[0]
            d15_rows.append({
                "split": sp,
                "method": m_code,
                "n_nuclei": f"{int(r06['n_class0'])}/{int(r06['n_class1'])}",
                "D06_bal_acc": _fmt_num_or_na(r06["balanced_accuracy"], 4),
                "D07_bal_acc": _fmt_num_or_na(r07["balanced_accuracy"], 4),
                "D15_bal_acc": _fmt_num_or_na(r15["balanced_accuracy"], 4),
                "D15_minus_D06_bal_acc_pp": _pp_diff(r15["balanced_accuracy"], r06["balanced_accuracy"]),
                "D15_minus_D07_bal_acc_pp": _pp_diff(r15["balanced_accuracy"], r07["balanced_accuracy"]),
                "D07_minus_D06_bal_acc_pp": _pp_diff(r07["balanced_accuracy"], r06["balanced_accuracy"]),
                "D06_F1": _fmt_num_or_na(r06["f1_pos1"], 4),
                "D07_F1": _fmt_num_or_na(r07["f1_pos1"], 4),
                "D15_F1": _fmt_num_or_na(r15["f1_pos1"], 4),
                "D15_minus_D06_F1_pp": _pp_diff(r15["f1_pos1"], r06["f1_pos1"]),
                "D15_minus_D07_F1_pp": _pp_diff(r15["f1_pos1"], r07["f1_pos1"]),
                "D07_minus_D06_F1_pp": _pp_diff(r07["f1_pos1"], r06["f1_pos1"]),
            })
    df_d15_cmp = pd.DataFrame(d15_rows)
    df_d15_cmp.to_csv(root / "d15_vs_d06_d07.csv", index=False, encoding="utf-8", na_rep="NA")

    # 5) B6 & Sayfa 9, 19: common_frames_comparison.csv (D12–D14 ve D16 ortak karelerde A vs B ve D12 vs D16)
    df_p = pd.read_csv(root / "predictions.csv", dtype={"sequence": str}, low_memory=False)
    ab_frame_rows = []
    for sp in ("val", "test"):
        for exp_c in ("D12", "D13", "D14", "D16"):
            pa = df_p[(df_p["split"] == sp) & (df_p["method"] == "A") & (df_p["experiment"] == exp_c)].set_index(["sequence", "frame"])
            pb = df_p[(df_p["split"] == sp) & (df_p["method"] == "B") & (df_p["experiment"] == exp_c)].set_index(["sequence", "frame"])
            ma = df_m[(df_m["split"] == sp) & (df_m["method"] == "A") & (df_m["experiment"] == exp_c)].iloc[0]
            mb = df_m[(df_m["split"] == sp) & (df_m["method"] == "B") & (df_m["experiment"] == exp_c)].iloc[0]

            both_ok, only_a_ok, only_b_ok, both_wrong = 0, 0, 0, 0
            disagree_frames = []
            for idx_sf in pa.index:
                tc = int(pa.loc[idx_sf, "true_class"])
                ca = (int(pa.loc[idx_sf, "predicted_class"]) == tc)
                cb = (int(pb.loc[idx_sf, "predicted_class"]) == tc)
                if ca and cb:
                    both_ok += 1
                elif ca and not cb:
                    only_a_ok += 1
                    disagree_frames.append(f"{idx_sf[0]}/t{int(idx_sf[1]):03d}(A doğru)")
                elif cb and not ca:
                    only_b_ok += 1
                    disagree_frames.append(f"{idx_sf[0]}/t{int(idx_sf[1]):03d}(B doğru)")
                else:
                    both_wrong += 1

            ab_frame_rows.append({
                "comparison_type": "A_vs_B_same_experiment",
                "split": sp,
                "experiment": exp_c,
                "n_common_frames": int(len(pa)),
                "left_id": f"A-{exp_c}",
                "right_id": f"B-{exp_c}",
                "left_bal_acc": _fmt_num_or_na(ma["balanced_accuracy"], 4),
                "right_bal_acc": _fmt_num_or_na(mb["balanced_accuracy"], 4),
                "left_F1": _fmt_num_or_na(ma["f1_pos1"], 4),
                "right_F1": _fmt_num_or_na(mb["f1_pos1"], 4),
                "both_correct": both_ok,
                "only_left_correct": only_a_ok,
                "only_right_correct": only_b_ok,
                "both_wrong": both_wrong,
                "disagree_examples": "; ".join(disagree_frames[:5]),
            })

        # Aynı karelerde D12 vs D16 karşılaştırması (Sayfa 19 gereksinimi)
        for m_code in ("A", "B"):
            p12 = df_p[(df_p["split"] == sp) & (df_p["method"] == m_code) & (df_p["experiment"] == "D12")].set_index(["sequence", "frame"])
            p16 = df_p[(df_p["split"] == sp) & (df_p["method"] == m_code) & (df_p["experiment"] == "D16")].set_index(["sequence", "frame"])
            m12 = df_m[(df_m["split"] == sp) & (df_m["method"] == m_code) & (df_m["experiment"] == "D12")].iloc[0]
            m16 = df_m[(df_m["split"] == sp) & (df_m["method"] == m_code) & (df_m["experiment"] == "D16")].iloc[0]

            b_ok, o12, o16, b_wr = 0, 0, 0, 0
            dis_12_16 = []
            for idx_sf in p12.index:
                tc = int(p12.loc[idx_sf, "true_class"])
                c12 = (int(p12.loc[idx_sf, "predicted_class"]) == tc)
                c16 = (int(p16.loc[idx_sf, "predicted_class"]) == tc)
                if c12 and c16:
                    b_ok += 1
                elif c12 and not c16:
                    o12 += 1
                    dis_12_16.append(f"{idx_sf[0]}/t{int(idx_sf[1]):03d}(D12 doğru)")
                elif c16 and not c12:
                    o16 += 1
                    dis_12_16.append(f"{idx_sf[0]}/t{int(idx_sf[1]):03d}(D16 doğru)")
                else:
                    b_wr += 1

            ab_frame_rows.append({
                "comparison_type": "D12_vs_D16_same_method",
                "split": sp,
                "experiment": "D12_vs_D16",
                "n_common_frames": int(len(p12)),
                "left_id": f"{m_code}-D12",
                "right_id": f"{m_code}-D16",
                "left_bal_acc": _fmt_num_or_na(m12["balanced_accuracy"], 4),
                "right_bal_acc": _fmt_num_or_na(m16["balanced_accuracy"], 4),
                "left_F1": _fmt_num_or_na(m12["f1_pos1"], 4),
                "right_F1": _fmt_num_or_na(m16["f1_pos1"], 4),
                "both_correct": b_ok,
                "only_left_correct": o12,
                "only_right_correct": o16,
                "both_wrong": b_wr,
                "disagree_examples": "; ".join(dis_12_16[:5]),
            })

    pd.DataFrame(ab_frame_rows).to_csv(root / "common_frames_comparison.csv", index=False, encoding="utf-8", na_rep="NA")

    # Tartışma Sorusu 1 & Sayfa 19 için somut tek-kare oy analizi
    d16_te_a = df_p[(df_p["split"] == "test") & (df_p["method"] == "A") & (df_p["experiment"] == "D16")].set_index(["sequence", "frame"])
    d16_te_b = df_p[(df_p["split"] == "test") & (df_p["method"] == "B") & (df_p["experiment"] == "D16")].set_index(["sequence", "frame"])
    d12_te_a = df_p[(df_p["split"] == "test") & (df_p["method"] == "A") & (df_p["experiment"] == "D12")].set_index(["sequence", "frame"])
    d12_te_b = df_p[(df_p["split"] == "test") & (df_p["method"] == "B") & (df_p["experiment"] == "D12")].set_index(["sequence", "frame"])
    df_seg = pd.read_csv(root / "segmentation.csv", dtype={"sequence": str}, keep_default_na=False)
    df_seg["frame"] = pd.to_numeric(df_seg["frame"])
    df_seg = df_seg.set_index(["method", "sequence", "frame"])

    chosen_sf = None
    for sf in d16_te_a.index:
        if int(d16_te_a.loc[sf, "predicted_class"]) != int(d16_te_b.loc[sf, "predicted_class"]):
            chosen_sf = sf
            break
    if chosen_sf is None:
        chosen_sf = d16_te_a.index[0]

    walkthrough = {
        "sequence": chosen_sf[0],
        "frame": int(chosen_sf[1]),
        "true_class": int(d16_te_a.loc[chosen_sf, "true_class"]),
        "A_segmentation": {
            "dice_st": df_seg.loc[("A", chosen_sf[0], chosen_sf[1]), "dice_st"],
            "tra_ref": int(df_seg.loc[("A", chosen_sf[0], chosen_sf[1]), "tra_ref_count"]),
            "pred_count": int(df_seg.loc[("A", chosen_sf[0], chosen_sf[1]), "pred_count"]),
        },
        "B_segmentation": {
            "dice_st": df_seg.loc[("B", chosen_sf[0], chosen_sf[1]), "dice_st"],
            "tra_ref": int(df_seg.loc[("B", chosen_sf[0], chosen_sf[1]), "tra_ref_count"]),
            "pred_count": int(df_seg.loc[("B", chosen_sf[0], chosen_sf[1]), "pred_count"]),
        },
        "A_D12": d12_te_a.loc[chosen_sf, ["predicted_class", "n0_votes", "n1_votes", "mean_d0", "mean_d1", "decision_reason"]].to_dict(),
        "B_D12": d12_te_b.loc[chosen_sf, ["predicted_class", "n0_votes", "n1_votes", "mean_d0", "mean_d1", "decision_reason"]].to_dict(),
        "A_D16": d16_te_a.loc[chosen_sf, ["predicted_class", "n0_votes", "n1_votes", "mean_d0", "mean_d1", "decision_reason"]].to_dict(),
        "B_D16": d16_te_b.loc[chosen_sf, ["predicted_class", "n0_votes", "n1_votes", "mean_d0", "mean_d1", "decision_reason"]].to_dict(),
    }
    (root / "example_frame_vote_walkthrough.json").write_text(
        json.dumps(walkthrough, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return walkthrough


def run_stage9_reporting(project_root: str | Path | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    if not (root / "LOCK.json").is_file():
        raise RuntimeError(
            "A2 KİLİT HATASI: LOCK.json bulunamadı! Test karışıklık matrislerini ve fark tablolarını "
            "üreten Aşama 9 yalnızca LOCK.json oluşturulduktan sonra çalıştırılabilir."
        )

    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p_flow = draw_dual_pipeline_flowchart(fig_dir)
    p_ts = draw_frame_counts_timeseries(root, fig_dir)
    p_cm = draw_test_confusion_matrices_12(root, fig_dir)
    wt = export_formatted_report_tables(root)

    out = {
        "flowchart": p_flow.relative_to(root).as_posix(),
        "count_per_frame": p_ts.relative_to(root).as_posix(),
        "confusion_test_png": p_cm.relative_to(root).as_posix(),
        "example_walkthrough_frame": f"{wt['sequence']}/t{wt['frame']:03d}",
    }
    print("[AŞAMA 9 RAPORLAMA TABLO & GÖRSELLERİ TAMAMLANDI]", out)
    return out


if __name__ == "__main__":
    run_stage9_reporting()

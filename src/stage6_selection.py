"""
AŞAMA 6 — İstatistiksel Sınıf Analizi ve Öznitelik Seçimi (A ve B İçin Ayrı, YALNIZCA Train)
1. ±inf -> NaN; tamamen eksik veya sabit sütunları işaretle; eksikleri birleşik TRAIN medyanıyla doldur.
2. Sınıf başına geçerli n, ortalama, std (ddof=1), medyan;
   Fisher = (μ1 - μ0)^2 / (s1^2 + s0^2 + 1e-12), Cohen d = (μ1 - μ0) / s_p.
3. Fisher azalan sırada ilerle; seçilmiş herhangi bir özellikle |Spearman| >= 0.90 olanı sona ertele;
   boyut yetmezse ertelenenleri Fisher sırasıyla geri ekle ve işaretle (10 / 5 / 3 / 1 özellik).
4. z-puanı standardizasyonu: train ortalama ve popülasyon std (ddof=0).
5. Kare düzeyi 72 sütun için aynı seçimi yeniden uygula (D14 için ilk 10 özellik).
6. Zorunlu 4 analiz görseli: histogram+kutu (yoğunluk/şekil/doku ortak eksen), 2B saçılım,
   Spearman korelasyon ısı haritası ve A vs B ilk-10 Fisher sıralama karşılaştırması.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import (
    enable_prelock_test_ref_guard,
    get_test_ref_read_count,
    update_config_json,
)
from src.stage5_features import ALL_24_FEATURES, INTENSITY_COLS, SHAPE_COLS, TEXTURE_COLS

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

EPS = 1e-12
SPEARMAN_THRESH = 0.90


def fit_selection_on_train(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    class_col: str = "class_label",
    target_sizes: tuple[int, ...] = (10, 5, 3, 1),
) -> tuple[pd.DataFrame, dict]:
    """
    Yalnızca df_train üzerinde temizleme, medyan doldurma, Fisher/Cohen d hesabı,
    |Spearman| >= 0.90 erteleme ile özellik seçimi ve z-puanı parametrelerini hesaplar.
    """
    y = df_train[class_col].to_numpy(dtype=int)
    idx0 = (y == 0)
    idx1 = (y == 1)
    assert np.any(idx0) and np.any(idx1), "Train kümesinde her iki sınıf da bulunmalı!"

    raw_mat = df_train[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    raw_mat[~np.isfinite(raw_mat)] = np.nan

    stats_list = []
    imputed_cols = {}
    z_params = {}

    for j, col in enumerate(feature_cols):
        v = raw_mat[:, j]
        valid_mask = ~np.isnan(v)
        valid_n = int(np.count_nonzero(valid_mask))
        valid_n0 = int(np.count_nonzero(valid_mask & idx0))
        valid_n1 = int(np.count_nonzero(valid_mask & idx1))

        all_missing = (valid_n == 0)
        train_med = float(np.nanmedian(v)) if not all_missing else 0.0
        v_imp = np.where(valid_mask, v, train_med)
        imputed_cols[col] = v_imp

        z_mu = float(np.mean(v_imp))
        z_sd = float(np.std(v_imp, ddof=0))
        is_constant = bool(all_missing or z_sd <= 1e-15)
        z_params[col] = {"median_impute": train_med, "mean_ddof0": z_mu, "std_ddof0": z_sd, "is_constant": is_constant}

        # B9 Kuralı: Sınıf ort / ss (ddof=1) / medyan GEÇERLİ (imputasyon ÖNCESİ) değerlerden hesaplanır!
        v0_valid = v[valid_mask & idx0]
        v1_valid = v[valid_mask & idx1]
        c0_mean = round(float(np.mean(v0_valid)), 6) if v0_valid.size > 0 else "NA"
        c0_med = round(float(np.median(v0_valid)), 6) if v0_valid.size > 0 else "NA"
        c0_std = round(float(np.std(v0_valid, ddof=1)), 6) if v0_valid.size > 1 else (0.0 if v0_valid.size == 1 else "NA")

        c1_mean = round(float(np.mean(v1_valid)), 6) if v1_valid.size > 0 else "NA"
        c1_med = round(float(np.median(v1_valid)), 6) if v1_valid.size > 0 else "NA"
        c1_std = round(float(np.std(v1_valid, ddof=1)), 6) if v1_valid.size > 1 else (0.0 if v1_valid.size == 1 else "NA")

        # Fisher ve Cohen d ise birleşik train medyanıyla imputasyon SONRASI hesaplanır!
        v0_imp = v_imp[idx0]
        v1_imp = v_imp[idx1]
        n0, n1 = len(v0_imp), len(v1_imp)
        mu0_imp, mu1_imp = float(np.mean(v0_imp)), float(np.mean(v1_imp))
        s0_imp = float(np.std(v0_imp, ddof=1)) if n0 > 1 else 0.0
        s1_imp = float(np.std(v1_imp, ddof=1)) if n1 > 1 else 0.0

        if is_constant:
            fisher = 0.0
            cohen_d = 0.0
        else:
            fisher = float(((mu1_imp - mu0_imp) ** 2) / (s1_imp * s1_imp + s0_imp * s0_imp + EPS))
            denom_pool = max(n0 + n1 - 2, 1)
            sp = math.sqrt(max(((n0 - 1) * s0_imp * s0_imp + (n1 - 1) * s1_imp * s1_imp) / denom_pool, 0.0))
            cohen_d = float((mu1_imp - mu0_imp) / sp) if sp > 1e-15 else 0.0

        stats_list.append({
            "feature": col,
            "valid_n_total": valid_n,
            "valid_n_class0": valid_n0,
            "valid_n_class1": valid_n1,
            "train_impute_median": round(train_med, 6),
            "is_all_missing": int(all_missing),
            "is_constant": int(is_constant),
            "class0_mean": c0_mean,
            "class0_std_ddof1": c0_std,
            "class0_median": c0_med,
            "class1_mean": c1_mean,
            "class1_std_ddof1": c1_std,
            "class1_median": c1_med,
            "fisher_score": fisher,
            "cohen_d": cohen_d,
        })

    df_st = pd.DataFrame(stats_list)
    df_imp = pd.DataFrame(imputed_cols)

    # Fisher sıralaması (sabit/tamamen eksik olmayanlar kendi içinde, sabitler en sonda)
    df_st = df_st.sort_values(
        by=["is_constant", "fisher_score"], ascending=[True, False]
    ).reset_index(drop=True)
    df_st["fisher_rank"] = np.arange(1, len(df_st) + 1, dtype=int)

    usable_feats = df_st[df_st["is_constant"] == 0]["feature"].tolist()
    spearman_mat = df_imp[usable_feats].corr(method="spearman").to_numpy(dtype=np.float64) if usable_feats else np.zeros((0, 0))
    feat_to_idx = {f: idx for idx, f in enumerate(usable_feats)}

    accepted: list[str] = []
    deferred: list[tuple[str, str, float]] = []  # (feature, correlated_with, abs_rho)

    for f_cand in usable_feats:
        ci = feat_to_idx[f_cand]
        hit_partner = None
        hit_rho = 0.0
        for f_acc in accepted:
            ai = feat_to_idx[f_acc]
            rho = abs(float(spearman_mat[ci, ai]))
            if not math.isnan(rho) and rho >= SPEARMAN_THRESH:
                hit_partner = f_acc
                hit_rho = rho
                break
        if hit_partner is not None:
            deferred.append((f_cand, hit_partner, hit_rho))
        else:
            accepted.append(f_cand)

    max_k = max(target_sizes)
    ordered_pool = list(accepted)
    backfilled_set: set[str] = set()
    if len(ordered_pool) < max_k:
        for f_def, _, _ in deferred:
            ordered_pool.append(f_def)
            backfilled_set.add(f_def)
            if len(ordered_pool) >= max_k:
                break

    selected_sets = {f"top_{k}": ordered_pool[: min(k, len(ordered_pool))] for k in target_sizes}
    deferred_map = {f_d: (p_d, r_d) for f_d, p_d, r_d in deferred}
    top10_list = selected_sets.get("top_10", [])
    top10_set = set(top10_list)
    sel_order_map = {f_name: idx_o + 1 for idx_o, f_name in enumerate(top10_list)}

    df_st["deferred_by_spearman_ge_090"] = [int(f in deferred_map) for f in df_st["feature"]]
    df_st["blocker"] = [deferred_map[f][0] if f in deferred_map else "" for f in df_st["feature"]]
    df_st["abs_spearman_rho"] = [round(deferred_map[f][1], 4) if f in deferred_map else "" for f in df_st["feature"]]
    df_st["deferred_due_to_feature"] = df_st["blocker"]
    df_st["deferred_abs_spearman"] = df_st["abs_spearman_rho"]
    df_st["selected_top10"] = [int(f in top10_set) for f in df_st["feature"]]
    df_st["selection_order_top10"] = [sel_order_map.get(f, "") for f in df_st["feature"]]
    df_st["backfilled_into_top10"] = [int((f in top10_set) and (f in backfilled_set)) for f in df_st["feature"]]
    for k in target_sizes:
        sk = set(selected_sets[f"top_{k}"])
        df_st[f"selected_top{k}"] = [int(f in sk) for f in df_st["feature"]]

    model_artifact = {
        "selected_sets": selected_sets,
        "actual_sizes": {k_name: len(v_list) for k_name, v_list in selected_sets.items()},
        "n_usable_features": len(usable_feats),
        "n_accepted_non_redundant": len(accepted),
        "n_deferred": len(deferred),
        "z_params": z_params,
    }
    return df_st, model_artifact


def apply_imputation_and_zscore(
    df_any: pd.DataFrame,
    feature_cols: list[str],
    z_params: dict,
    standardize: bool = True,
) -> np.ndarray:
    """Train'den öğrenilmiş medyan doldurma ve (isteğe bağlı) ddof=0 z-puanı dönüşümünü uygular."""
    mat = df_any[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    mat[~np.isfinite(mat)] = np.nan
    out = np.zeros_like(mat, dtype=np.float64)
    for j, col in enumerate(feature_cols):
        zp = z_params[col]
        col_v = np.where(np.isnan(mat[:, j]), float(zp["median_impute"]), mat[:, j])
        if standardize:
            sd = float(zp["std_ddof0"])
            mu = float(zp["mean_ddof0"])
            out[:, j] = (col_v - mu) / sd if sd > 1e-15 else 0.0
        else:
            out[:, j] = col_v
    return out


def render_stage6_figures(
    root: Path,
    df_cells_train: pd.DataFrame,
    sel_a: pd.DataFrame,
    sel_b: pd.DataFrame,
) -> None:
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) Histogram + Kutu Grafiği (1 yoğunluk, 1 şekil, 1 doku özelliği — aynı eksenlerde Sınıf 0 vs Sınıf 1, A ve B)
    rep_feats = [
        ("int_mean", "Ortalama Yoğunluk (int_mean)"),
        ("shp_area", "Çekirdek Alanı px² (shp_area)"),
        ("tex_contrast", "GLCM Kontrast (tex_contrast)"),
    ]
    fig1, axes1 = plt.subplots(3, 2, figsize=(12.2, 9.6), dpi=170)
    for r_i, (f_col, f_lbl) in enumerate(rep_feats):
        all_v = pd.to_numeric(df_cells_train[f_col], errors="coerce").dropna().to_numpy()
        lo_x, hi_x = float(np.percentile(all_v, 0.5)), float(np.percentile(all_v, 99.5))
        bins = np.linspace(lo_x, max(hi_x, lo_x + 1e-3), 30)

        for c_j, m_code in enumerate(("A", "B")):
            ax = axes1[r_i, c_j]
            sub = df_cells_train[df_cells_train["method"] == m_code]
            v0 = pd.to_numeric(sub[sub["class_label"] == 0][f_col], errors="coerce").dropna().to_numpy()
            v1 = pd.to_numeric(sub[sub["class_label"] == 1][f_col], errors="coerce").dropna().to_numpy()

            ax.hist(v0, bins=bins, density=True, alpha=0.52, color="#1D4ED8", label=f"Sınıf 0 (Seq 01, n={len(v0)})")
            ax.hist(v1, bins=bins, density=True, alpha=0.52, color="#DC2626", label=f"Sınıf 1 (Seq 02, n={len(v1)})")
            ax.set_xlim(lo_x, max(hi_x, lo_x + 1e-3))
            ax.set_title(f"Yöntem {m_code} — {f_lbl}", fontsize=9, fontweight="bold")
            ax.set_ylabel("Yoğunluk")
            ax.grid(True, ls="--", alpha=0.3)
            ax.legend(fontsize=7.5, loc="upper right")

            # Üst iç kutu grafiği (inset boxplot)
            ins = ax.inset_axes([0.08, 0.72, 0.46, 0.23])
            ins.boxplot([v0, v1], vert=False, widths=0.62, showfliers=False)
            ins.set_yticks([1, 2])
            ins.set_yticklabels(["S0", "S1"], fontsize=7)
            ins.set_xlim(lo_x, max(hi_x, lo_x + 1e-3))
            ins.tick_params(axis="x", labelsize=6.5)

    fig1.suptitle("Aşama 6 — Geliştirme (Train) Kümesinde Yoğunluk, Şekil ve Doku Sınıf Dağılımları (Histogram + Kutu)", fontsize=11, fontweight="bold")
    fig1.tight_layout()
    fig1.savefig(str(fig_dir / "stage6_hist_box_distributions.png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig1)

    # 2) İki Değişkenli Saçılım Grafiği (şekil vs doku ve yoğunluk vs doku — A ve B yan yana)
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=170)
    for c_j, m_code in enumerate(("A", "B")):
        sub = df_cells_train[df_cells_train["method"] == m_code]
        for cls, clr, lbl in ((0, "#1D4ED8", "Sınıf 0 (Seq 01)"), (1, "#DC2626", "Sınıf 1 (Seq 02)")):
            sc = sub[sub["class_label"] == cls]
            x = pd.to_numeric(sc["shp_area"], errors="coerce")
            y = pd.to_numeric(sc["tex_homogeneity"], errors="coerce")
            axes2[c_j].scatter(x, y, s=11, alpha=0.45, color=clr, label=lbl, edgecolors="none")
        axes2[c_j].set_title(f"Yöntem {m_code} — Alan (shp_area) vs GLCM Homojenlik", fontsize=9.5, fontweight="bold")
        axes2[c_j].set_xlabel("Çekirdek Alanı (piksel²)")
        axes2[c_j].set_ylabel("GLCM Homojenlik")
        axes2[c_j].grid(True, ls="--", alpha=0.3)
        axes2[c_j].legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig(str(fig_dir / "stage6_bivariate_scatter.png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig2)

    # 3) 24x24 Spearman Korelasyon Isı Haritası (A ve B yan yana)
    fig3, axes3 = plt.subplots(1, 2, figsize=(14.2, 6.4), dpi=165)
    for c_j, m_code in enumerate(("A", "B")):
        sub = df_cells_train[df_cells_train["method"] == m_code][ALL_24_FEATURES].apply(pd.to_numeric, errors="coerce")
        corr = sub.corr(method="spearman").fillna(0.0).to_numpy()
        im_h = axes3[c_j].imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        axes3[c_j].set_xticks(range(len(ALL_24_FEATURES)))
        axes3[c_j].set_xticklabels(ALL_24_FEATURES, rotation=90, fontsize=6.8)
        axes3[c_j].set_yticks(range(len(ALL_24_FEATURES)))
        axes3[c_j].set_yticklabels(ALL_24_FEATURES, fontsize=6.8)
        axes3[c_j].set_title(f"Yöntem {m_code} — 24 Öznitelik Spearman Korelasyon Matrisi (Train)", fontsize=9.5, fontweight="bold")
        fig3.colorbar(im_h, ax=axes3[c_j], fraction=0.046, pad=0.04)
    fig3.tight_layout()
    fig3.savefig(str(fig_dir / "stage6_spearman_heatmap.png"), dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig3)

    # 4) İlk 10 Özellik Sıralama Grafiği (Üst: Ham İlk 10 Fisher + Erteleme, Alt: Korelasyon Elemesi Sonrası Seçilen Nihai 10 Özellik [D08])
    fig4, axes4 = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=170)
    for c_j, (m_code, df_s) in enumerate((("A", sel_a), ("B", sel_b))):
        top10_raw = df_s.sort_values("fisher_rank").head(10).iloc[::-1]
        colors_raw = ["#94A3B8" if d == 1 else "#1D4ED8" for d in top10_raw["deferred_by_spearman_ge_090"]]
        axes4[0, c_j].barh(top10_raw["feature"], top10_raw["fisher_score"], color=colors_raw)
        axes4[0, c_j].set_title(
            f"Yöntem {m_code} — Ham İlk 10 Fisher Puanı\n(Mavi: Doğrudan Seçilen, Gri: |ρ|≥0.90 ile Ertelenen)",
            fontsize=8.8, fontweight="bold",
        )
        axes4[0, c_j].set_xlabel("Fisher Ayrışma Puanı (Train)")
        axes4[0, c_j].grid(True, axis="x", ls="--", alpha=0.35)

        sel10 = df_s[df_s["selected_top10"] == 1].copy()
        sel10["_ord"] = pd.to_numeric(sel10["selection_order_top10"], errors="coerce")
        sel10 = sel10.sort_values("_ord").iloc[::-1]
        colors_sel = ["#F59E0B" if b == 1 else "#059669" for b in sel10["backfilled_into_top10"]]
        axes4[1, c_j].barh(
            [f"#{int(o)} {fn}" for o, fn in zip(sel10["_ord"], sel10["feature"])],
            sel10["fisher_score"],
            color=colors_sel,
        )
        axes4[1, c_j].set_title(
            f"Yöntem {m_code} — Seçilen Nihai 10 Öznitelik (D08)\n(Yeşil: |ρ|<0.90 Tekrarsız, Turuncu: Geri Eklenen)",
            fontsize=8.8, fontweight="bold",
        )
        axes4[1, c_j].set_xlabel("Fisher Ayrışma Puanı (Train)")
        axes4[1, c_j].grid(True, axis="x", ls="--", alpha=0.35)

    fig4.suptitle("Aşama 6 — Yöntem A ve Yöntem B Öznitelik Sıralaması ve Seçilen İlk 10 Özellik Karşılaştırması", fontsize=11, fontweight="bold")
    fig4.tight_layout()
    fig4.savefig(str(fig_dir / "stage6_top10_fisher_ranking.png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig4)


def run_stage6(project_root: str | Path | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    enable_prelock_test_ref_guard(active=True, reset=True)

    df_cells = pd.read_csv(root / "cells.csv", dtype={"sequence": str}, na_values=["NA", ""])
    df_frames = pd.read_csv(root / "frames.csv", dtype={"sequence": str}, na_values=["NA", ""])

    frame_72_cols = [
        f"{feat}__{stat}"
        for feat in ALL_24_FEATURES
        for stat in ("mean", "std", "median")
    ]
    assert len(frame_72_cols) == 72

    sel_tables = []
    artifacts = {"nucleus_24": {}, "frame_72": {}}

    for m_code in ("A", "B"):
        tr_cells = df_cells[(df_cells["method"] == m_code) & (df_cells["split"] == "train")].copy()
        st_c, art_c = fit_selection_on_train(tr_cells, ALL_24_FEATURES, target_sizes=(10, 5, 3, 1))
        st_c.insert(0, "level", "nucleus_24")
        st_c.insert(0, "method", m_code)
        sel_tables.append(st_c)
        artifacts["nucleus_24"][m_code] = art_c

        tr_frames = df_frames[
            (df_frames["method"] == m_code) & (df_frames["split"] == "train") & (df_frames["n_nuclei"] > 0)
        ].copy()
        st_f, art_f = fit_selection_on_train(tr_frames, frame_72_cols, target_sizes=(10, 5, 3, 1))
        st_f.insert(0, "level", "frame_72")
        st_f.insert(0, "method", m_code)
        sel_tables.append(st_f)
        artifacts["frame_72"][m_code] = art_f

    df_sel_all = pd.concat(sel_tables, ignore_index=True)
    df_sel_all.to_csv(root / "selection.csv", index=False, encoding="utf-8", na_rep="NA")

    # Seçilen özellik listelerini ve z-puanı parametrelerini kaydet (LF satır sonu ile platformlar arası birebir SHA-256)
    if not (root / "LOCK.json").is_file():
        (root / "selection_artifacts.json").write_text(
            json.dumps(artifacts, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
        )

    test_reads = get_test_ref_read_count()
    assert test_reads == 0, f"Aşama 6 kilit öncesi test referansı okumamalı! Sayaç={test_reads}"

    sel_summary = {
        m_code: {
            "nucleus_selected": artifacts["nucleus_24"][m_code]["selected_sets"],
            "nucleus_actual_sizes": artifacts["nucleus_24"][m_code]["actual_sizes"],
            "frame_top10": artifacts["frame_72"][m_code]["selected_sets"]["top_10"],
        }
        for m_code in ("A", "B")
    }
    update_config_json(root, {
        "selected_features_summary": sel_summary,
        "prelock_test_ref_read_counts": {"stage6_selection": test_reads},
    })

    tr_all = df_cells[df_cells["split"] == "train"].copy()
    sel_a_24 = df_sel_all[(df_sel_all["method"] == "A") & (df_sel_all["level"] == "nucleus_24")]
    sel_b_24 = df_sel_all[(df_sel_all["method"] == "B") & (df_sel_all["level"] == "nucleus_24")]
    render_stage6_figures(root, tr_all, sel_a_24, sel_b_24)

    print(f"[AŞAMA 6 TAMAMLANDI] selection.csv ve 4 analiz grafiği üretildi | Test ref okuma sayacı = {test_reads}")
    for m_code in ("A", "B"):
        print(f"  Yöntem {m_code} seçilen ilk 5 çekirdek özelliği:", artifacts["nucleus_24"][m_code]["selected_sets"]["top_5"])
    return sel_summary


if __name__ == "__main__":
    run_stage6()

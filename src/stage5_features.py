"""
AŞAMA 5 — Her Çekirdek İçin 24 Öznitelik, El Yazımı Maske-İçi Simetrik GLCM,
GLCM Parametre Izgara Deneyi (L∈{16,32} × d∈{1,2}), D15 Çekirdek-İçi Normalize Doku
ve Kare Düzeyi 72 Özet Öznitelik (frames.csv).

KESİN KURALLAR:
- skimage.feature.graycomatrix KULLANILMAZ; GLCM yalnızca İKİ UCU DA çekirdek maskesi içinde olan
  piksel çiftleriyle sıfırdan kurulur, simetrikleştirilir (C + C^T) ve toplamı 1 olacak şekilde normalize edilir.
- Birinci derece yoğunluk özellikleri yalnızca çekirdek maskesi içindeki float64 piksellerden hesaplanır
  (kırpılmış sınırlayıcı kutunun siyah arka planı ASLA dahil edilmez!).
- Kimlik alanları (method, sequence, frame, split, object_id, class_label, ...) öznitelik matrisinin DIŞINDADIR.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from skimage.measure import regionprops

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import (
    SEED,
    SEQ_TO_CLASS,
    enable_prelock_test_ref_guard,
    ensure_dataset,
    ensure_sequence_str_col,
    frame_paths,
    get_test_ref_read_count,
    read_image_safe,
    update_config_json,
)

INTENSITY_COLS = [
    "int_mean",
    "int_median",
    "int_std",
    "int_min",
    "int_max",
    "int_skewness",
    "int_kurtosis",
    "int_entropy",
]

SHAPE_COLS = [
    "shp_area",
    "shp_perimeter",
    "shp_circularity",
    "shp_eccentricity",
    "shp_solidity",
    "shp_major_axis",
    "shp_minor_axis",
    "shp_axis_ratio",
]

TEXTURE_COLS = [
    "tex_contrast",
    "tex_dissimilarity",
    "tex_homogeneity",
    "tex_energy",
    "tex_asm",
    "tex_correlation",
    "tex_entropy",
    "tex_max_prob",
]

ALL_24_FEATURES = INTENSITY_COLS + SHAPE_COLS + TEXTURE_COLS
D15_TEXTURE_COLS = [f"d15_{c}" for c in TEXTURE_COLS]

# 4 yön: 0° (sağ), 45° (yukarı-sağ), 90° (yukarı), 135° (yukarı-sol)
GLCM_OFFSETS = {
    0: (0, 1),
    45: (-1, 1),
    90: (-1, 0),
    135: (-1, -1),
}


def quantize_pixels(arr_f64: np.ndarray, lo: float, hi: float, levels: int) -> np.ndarray:
    """
    Yönerge Sayfa 6 Kuantalama Kuralı:
    x = (clip(arr, lo, hi) - lo) / (hi - lo)
    q = min(L - 1, floor(L * x))
    """
    assert hi > lo, f"Geçersiz kuantalama aralığı: [{lo}, {hi}]"
    x = (np.clip(arr_f64, lo, hi) - lo) / (hi - lo)
    q = np.floor(levels * x).astype(np.int32)
    return np.clip(q, 0, levels - 1)


def compute_masked_glcm_features(
    q_crop: np.ndarray,
    mask_crop: np.ndarray,
    levels: int = 32,
    distance: int = 1,
) -> tuple[dict[str, float], int]:
    """
    El yazımı, yalnızca İKİ UCU DA mask_crop içinde kalan piksel çiftleriyle kurulan simetrik GLCM.
    4 yön (0°, 45°, 90°, 135°) ayrı hesaplanır ve en az 1 geçerli çifte sahip yönler üzerinden
    eşit ağırlıkla ortalanır.
    Döndürür: (8 özellik sözlüğü [tanımsızlar np.nan], geçerli yön sayısı)
    """
    H, W = mask_crop.shape
    ii = np.arange(levels, dtype=np.float64)[:, None]
    jj = np.arange(levels, dtype=np.float64)[None, :]
    diff_abs = np.abs(ii - jj)
    diff_sq = (ii - jj) ** 2
    hom_weights = 1.0 / (1.0 + diff_sq)

    angle_vals: dict[str, list[float]] = {k: [] for k in TEXTURE_COLS}
    valid_angles = 0

    for deg, (uy, ux) in GLCM_OFFSETS.items():
        dy = uy * int(distance)
        dx = ux * int(distance)

        r0_start = max(0, -dy)
        r0_end = min(H, H - dy)
        c0_start = max(0, -dx)
        c0_end = min(W, W - dx)
        if r0_end <= r0_start or c0_end <= c0_start:
            continue

        m1 = mask_crop[r0_start:r0_end, c0_start:c0_end]
        m2 = mask_crop[r0_start + dy:r0_end + dy, c0_start + dx:c0_end + dx]
        both_in_mask = m1 & m2
        n_pairs = int(np.count_nonzero(both_in_mask))
        if n_pairs == 0:
            continue

        valid_angles += 1
        q1 = q_crop[r0_start:r0_end, c0_start:c0_end][both_in_mask]
        q2 = q_crop[r0_start + dy:r0_end + dy, c0_start + dx:c0_end + dx][both_in_mask]

        # Hızlı bincount ile L x L eş oluşum matrisi ve simetrikleştirme
        flat_idx = q1 * levels + q2
        counts = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        sym = counts + counts.T
        total = float(sym.sum())
        if total <= 0.0:
            continue
        P = sym / total

        contrast = float(np.sum(diff_sq * P))
        dissim = float(np.sum(diff_abs * P))
        homog = float(np.sum(hom_weights * P))
        asm = float(np.sum(P * P))
        energy = math.sqrt(max(asm, 0.0))
        nz = P[P > 0.0]
        j_entropy = float(-np.sum(nz * np.log2(nz)))
        max_prob = float(np.max(P))

        # Korelasyon: sabit yoğunlukta (sigma == 0) tanımsız -> bu yön için NaN
        marg = np.sum(P, axis=1)  # simetrik matriste satır ve sütun marjinalleri özdeştir
        levels_vec = np.arange(levels, dtype=np.float64)
        mu = float(np.sum(levels_vec * marg))
        var = float(np.sum(((levels_vec - mu) ** 2) * marg))
        if var > 1e-15:
            cov = float(np.sum(((ii - mu) * (jj - mu)) * P))
            angle_vals["tex_correlation"].append(cov / var)

        angle_vals["tex_contrast"].append(contrast)
        angle_vals["tex_dissimilarity"].append(dissim)
        angle_vals["tex_homogeneity"].append(homog)
        angle_vals["tex_asm"].append(asm)
        angle_vals["tex_energy"].append(energy)
        angle_vals["tex_entropy"].append(j_entropy)
        angle_vals["tex_max_prob"].append(max_prob)

    out: dict[str, float] = {}
    for k in TEXTURE_COLS:
        vals = angle_vals[k]
        out[k] = float(np.mean(vals)) if len(vals) > 0 else float("nan")
    return out, valid_angles


def compute_first_order_features(
    pix_f64: np.ndarray,
    hist_lo: float,
    hist_hi: float,
    n_bins: int = 256,
) -> dict[str, float]:
    """Maske içindeki float64 piksellerden 8 birinci derece yoğunluk ölçüsü."""
    n = pix_f64.size
    assert n > 0
    mean_v = float(np.mean(pix_f64))
    med_v = float(np.median(pix_f64))
    std_v = float(np.std(pix_f64, ddof=0))
    min_v = float(np.min(pix_f64))
    max_v = float(np.max(pix_f64))

    if n >= 3 and std_v > 1e-15:
        skew_v = float(sp_stats.skew(pix_f64, bias=False))
        kurt_v = float(sp_stats.kurtosis(pix_f64, fisher=True, bias=False))
    else:
        skew_v = float("nan")
        kurt_v = float("nan")

    clipped = np.clip(pix_f64, hist_lo, hist_hi)
    counts, _ = np.histogram(clipped, bins=n_bins, range=(hist_lo, hist_hi))
    probs = counts[counts > 0].astype(np.float64) / float(n)
    ent_v = float(-np.sum(probs * np.log2(probs)))

    return {
        "int_mean": mean_v,
        "int_median": med_v,
        "int_std": std_v,
        "int_min": min_v,
        "int_max": max_v,
        "int_skewness": skew_v,
        "int_kurtosis": kurt_v,
        "int_entropy": ent_v,
    }


def extract_features_for_frame(
    raw_img: np.ndarray,
    label_map: np.ndarray,
    lo: float,
    hi: float,
    glcm_levels: int = 32,
    glcm_distance: int = 1,
    compute_d15: bool = True,
) -> list[dict]:
    """Tek bir karedeki tüm etiketli çekirdekler için 24 ana öznitelik (+ isteğe bağlı 8 D15 doku) üretir."""
    H, W = raw_img.shape
    raw_f64 = raw_img.astype(np.float64)
    q_full = quantize_pixels(raw_f64, lo=lo, hi=hi, levels=glcm_levels)

    props = regionprops(label_map)
    rows = []
    for rp in props:
        oid = int(rp.label)
        r0, c0, r1, c1 = rp.bbox
        mask_crop = rp.image  # boolean mask strictly for this object
        raw_crop = raw_f64[r0:r1, c0:c1]
        pix = raw_crop[mask_crop]
        if pix.size == 0:
            continue

        touches_border = int(r0 == 0 or c0 == 0 or r1 == H or c1 == W)

        # 1) Birinci derece (8)
        f_int = compute_first_order_features(pix, hist_lo=lo, hist_hi=hi, n_bins=256)

        # 2) Şekil (8)
        area_v = float(rp.area)
        perim_v = float(rp.perimeter)
        circ_v = float(4.0 * math.pi * area_v / (perim_v * perim_v)) if perim_v > 1e-12 else float("nan")
        ecc_v = float(rp.eccentricity)
        conv_area = float(rp.area_convex)
        sol_v = float(area_v / conv_area) if conv_area > 0.0 else float("nan")
        maj_v = float(rp.axis_major_length)
        min_ax = float(rp.axis_minor_length)
        ax_ratio = float(maj_v / min_ax) if min_ax > 1e-12 else float("nan")

        f_shp = {
            "shp_area": area_v,
            "shp_perimeter": perim_v,
            "shp_circularity": circ_v,
            "shp_eccentricity": ecc_v,
            "shp_solidity": sol_v,
            "shp_major_axis": maj_v,
            "shp_minor_axis": min_ax,
            "shp_axis_ratio": ax_ratio,
        }

        # 3) GLCM Doku (8) — ortak aralık kuantalaması
        q_crop = q_full[r0:r1, c0:c1]
        f_tex, valid_dirs = compute_masked_glcm_features(
            q_crop, mask_crop, levels=glcm_levels, distance=glcm_distance
        )

        rec = {
            "object_id": oid,
            "bbox_r0": int(r0),
            "bbox_c0": int(c0),
            "bbox_r1": int(r1),
            "bbox_c1": int(c1),
            "touches_border": touches_border,
            "glcm_valid_angles": valid_dirs,
            **f_int,
            **f_shp,
            **f_tex,
        }

        # 4) D15 Çekirdek-İçi Normalize Doku (yalnızca bu çekirdeğin m=min, M=max değerleriyle)
        if compute_d15:
            m_val = float(np.min(pix))
            M_val = float(np.max(pix))
            if M_val <= m_val + 1e-15:
                rec["d15_constant_nucleus"] = 1
                for col_d15 in D15_TEXTURE_COLS:
                    rec[col_d15] = float("nan")
            else:
                rec["d15_constant_nucleus"] = 0
                norm_crop = np.zeros_like(raw_crop, dtype=np.float64)
                norm_crop[mask_crop] = (raw_crop[mask_crop] - m_val) / (M_val - m_val)
                q_d15 = np.clip(np.floor(32.0 * norm_crop).astype(np.int32), 0, 31)
                f_d15, _ = compute_masked_glcm_features(q_d15, mask_crop, levels=32, distance=1)
                for k_t, v_t in f_d15.items():
                    rec[f"d15_{k_t}"] = v_t

        rows.append(rec)
    return rows


def build_frames_summary_df(df_cells: pd.DataFrame, df_split: pd.DataFrame) -> pd.DataFrame:
    """
    Kare düzeyi özet (frames.csv): split.csv'deki 164 aktif karenin tamamı için her yönteme ait
    24 x 3 = 72 sütun (mean, std [ddof=0; tek nesnede 0], median) üretir.
    Hiç çekirdeği olmayan karelerde n_valid_nuclei = 0 ve 72 özellik NaN ('NA') olur.
    """
    active_frames = df_split[df_split["split"].isin(["train", "val", "test"])].copy()
    frame_rows = []

    for m_code in ("A", "B"):
        sub_m = df_cells[df_cells["method"] == m_code]
        grouped = {(str(s), int(f)): grp for (s, f), grp in sub_m.groupby(["sequence", "frame"])}

        for _, r in active_frames.iterrows():
            seq, fi, sp = str(r["sequence"]), int(r["frame"]), str(r["split"])
            row_out = {
                "method": m_code,
                "sequence": seq,
                "frame": fi,
                "split": sp,
                "class_label": SEQ_TO_CLASS[seq],
            }
            grp = grouped.get((seq, fi))
            if grp is None or len(grp) == 0:
                row_out["n_nuclei"] = 0
                for feat in ALL_24_FEATURES:
                    row_out[f"{feat}__mean"] = float("nan")
                    row_out[f"{feat}__std"] = float("nan")
                    row_out[f"{feat}__median"] = float("nan")
            else:
                n_nuc = len(grp)
                row_out["n_nuclei"] = int(n_nuc)
                for feat in ALL_24_FEATURES:
                    vals = grp[feat].dropna().to_numpy(dtype=np.float64)
                    if vals.size == 0:
                        row_out[f"{feat}__mean"] = float("nan")
                        row_out[f"{feat}__std"] = float("nan")
                        row_out[f"{feat}__median"] = float("nan")
                    elif vals.size == 1:
                        row_out[f"{feat}__mean"] = float(vals[0])
                        row_out[f"{feat}__std"] = 0.0  # Yönerge kuralı: tek nesneli karede std = 0
                        row_out[f"{feat}__median"] = float(vals[0])
                    else:
                        row_out[f"{feat}__mean"] = float(np.mean(vals))
                        row_out[f"{feat}__std"] = float(np.std(vals, ddof=0))
                        row_out[f"{feat}__median"] = float(np.median(vals))
            frame_rows.append(row_out)

    return pd.DataFrame(frame_rows)


def run_glcm_grid_experiment(
    root: Path,
    dataset_root: Path,
    df_split: pd.DataFrame,
    lo: float,
    hi: float,
) -> pd.DataFrame:
    """
    Yönerge Sayfa 5 GLCM Deneyi:
    Geliştirme (train) kümesinden iki sekansı temsil eden deterministik küçük alt küme (sekans başına 5 kare,
    toplam 10 train karesi) seçilir; L ∈ {16, 32} × d ∈ {1, 2} dört ayarı kontrast, homojenlik ve
    kullanılabilir nesne sayısıyla A ve B yöntemleri için karşılaştırılır.
    """
    rng = np.random.default_rng(SEED)
    tr_01 = sorted(df_split[(df_split["sequence"] == "01") & (df_split["split"] == "train")]["frame"].astype(int).tolist())
    tr_02 = sorted(df_split[(df_split["sequence"] == "02") & (df_split["split"] == "train")]["frame"].astype(int).tolist())
    sub_01 = sorted(int(x) for x in rng.choice(tr_01, size=5, replace=False))
    sub_02 = sorted(int(x) for x in rng.choice(tr_02, size=5, replace=False))
    subset_pairs = [("01", f) for f in sub_01] + [("02", f) for f in sub_02]

    grid_rows = []
    for m_code, mask_folder in (("A", "masks_a"), ("B", "masks_b")):
        for L in (16, 32):
            for dist in (1, 2):
                contrasts_0, contrasts_1 = [], []
                homogs_0, homogs_1 = [], []
                total_objs, usable_all8, usable_corr = 0, 0, 0

                for seq, fi in subset_pairs:
                    raw_im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"])
                    lbl = read_image_safe(root / mask_folder / "labels" / seq / f"t{fi:03d}.tif")
                    feats = extract_features_for_frame(
                        raw_im, lbl, lo=lo, hi=hi, glcm_levels=L, glcm_distance=dist, compute_d15=False
                    )
                    for fr in feats:
                        total_objs += 1
                        c_val = fr["tex_contrast"]
                        h_val = fr["tex_homogeneity"]
                        corr_val = fr["tex_correlation"]
                        if not math.isnan(c_val) and not math.isnan(h_val):
                            if seq == "01":
                                contrasts_0.append(c_val)
                                homogs_0.append(h_val)
                            else:
                                contrasts_1.append(c_val)
                                homogs_1.append(h_val)
                        if not math.isnan(corr_val):
                            usable_corr += 1
                        if all(not math.isnan(fr[col]) for col in TEXTURE_COLS):
                            usable_all8 += 1

                def _f_score(a0, a1):
                    if len(a0) < 2 or len(a1) < 2:
                        return float("nan")
                    m0, m1 = float(np.mean(a0)), float(np.mean(a1))
                    v0, v1 = float(np.var(a0, ddof=1)), float(np.var(a1, ddof=1))
                    return round(((m1 - m0) ** 2) / (v1 + v0 + 1e-12), 4)

                grid_rows.append({
                    "method": m_code,
                    "levels_L": L,
                    "distance_d": dist,
                    "n_subset_train_frames": len(subset_pairs),
                    "total_nuclei": total_objs,
                    "usable_nuclei_all8_valid": usable_all8,
                    "usable_ratio": round(usable_all8 / max(total_objs, 1), 4),
                    "mean_contrast_seq01": round(float(np.mean(contrasts_0)), 4) if contrasts_0 else float("nan"),
                    "mean_contrast_seq02": round(float(np.mean(contrasts_1)), 4) if contrasts_1 else float("nan"),
                    "fisher_contrast": _f_score(contrasts_0, contrasts_1),
                    "mean_homogeneity_seq01": round(float(np.mean(homogs_0)), 4) if homogs_0 else float("nan"),
                    "mean_homogeneity_seq02": round(float(np.mean(homogs_1)), 4) if homogs_1 else float("nan"),
                    "fisher_homogeneity": _f_score(homogs_0, homogs_1),
                })

    df_grid = pd.DataFrame(grid_rows)

    # B8: A ve B için ortak ayar önerisi ve sayısal gerekçe (kullanılabilir nesne oranı ve sekans ayrımı farkı)
    rec_rows = df_grid[(df_grid["levels_L"] == 32) & (df_grid["distance_d"] == 1)]
    mean_u_32_1 = float(rec_rows["usable_ratio"].mean()) if len(rec_rows) else 1.0
    mean_fh_32_1 = float(rec_rows["fisher_homogeneity"].mean()) if len(rec_rows) else float("nan")
    mean_fc_32_1 = float(rec_rows["fisher_contrast"].mean()) if len(rec_rows) else float("nan")
    rec_16_1 = df_grid[(df_grid["levels_L"] == 16) & (df_grid["distance_d"] == 1)]
    mean_fc_16_1 = float(rec_16_1["fisher_contrast"].mean()) if len(rec_16_1) else float("nan")
    rec_32_2 = df_grid[(df_grid["levels_L"] == 32) & (df_grid["distance_d"] == 2)]
    mean_u_32_2 = float(rec_32_2["usable_ratio"].mean()) if len(rec_32_2) else float("nan")

    rationale = (
        f"Ortak öneri L=32, d=1: kullanılabilir nesne oranı A ve B'de ort. {mean_u_32_1:.4f} (d=2'de {mean_u_32_2:.4f}; "
        f"d=1 ince/küçük çekirdeklerde maksimum iç çift korur), 32 gri düzeyi L=16'ya kıyasla kontrast dinamik aralığını "
        f"genişletirken sekans ayrımını korur (ort. Fisher homojenlik={mean_fh_32_1:.4f}, kontrast={mean_fc_32_1:.4f} vs L=16 kontrast={mean_fc_16_1:.4f}). "
        f"Ana deneylerde Sayfa 6 uyarınca L=32, d=1 sabit tutulmuştur."
    )
    df_grid["is_main_experiment_setting"] = ((df_grid["levels_L"] == 32) & (df_grid["distance_d"] == 1)).astype(int)
    df_grid["recommended_common_setting"] = "L=32, d=1"
    df_grid["recommendation_rationale"] = rationale

    df_grid.to_csv(root / "glcm_grid_experiment.csv", index=False, encoding="utf-8", na_rep="NA")
    return df_grid


def compute_train_confound_summary(
    root: Path,
    dataset_root: Path,
    df_split: pd.DataFrame,
) -> pd.DataFrame:
    """
    B4 Kuralı — Karıştırıcı Faktör Tablosu (confound_summary.csv):
    Sekans başına YALNIZCA train karelerinde (043..091; her sekansta n=49) ham görüntü
    arka plan ortalaması, çekirdek ortalama parlaklığı, p99, ön plan/arka plan parlaklık
    ve alan oranlarını hesaplar. Yeni öznitelik veya model eklemez.
    """
    tr_df = df_split[df_split["split"] == "train"].copy()
    conf_rows = []

    for mask_src, mask_folder in (("A", "masks_a"), ("B", "masks_b"), ("ST_ref", None)):
        for seq in ("01", "02"):
            sub_s = tr_df[tr_df["sequence"] == seq]
            bg_sum, bg_cnt = 0.0, 0
            fg_sum, fg_cnt = 0.0, 0
            frame_means = []
            frame_p99s = []

            for _, r in sub_s.iterrows():
                fi = int(r["frame"])
                raw_im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"]).astype(np.float64)
                if mask_folder is not None:
                    fg_mask = read_image_safe(root / mask_folder / "labels" / seq / f"t{fi:03d}.tif") > 0
                else:
                    fg_mask = read_image_safe(frame_paths(dataset_root, seq, fi)["st"]) > 0

                bg_pix = raw_im[~fg_mask]
                fg_pix = raw_im[fg_mask]
                bg_sum += float(np.sum(bg_pix))
                bg_cnt += int(bg_pix.size)
                fg_sum += float(np.sum(fg_pix))
                fg_cnt += int(fg_pix.size)
                frame_means.append(float(np.mean(raw_im)))
                frame_p99s.append(float(np.percentile(raw_im, 99.0)))

            bg_mean = bg_sum / max(bg_cnt, 1)
            fg_mean = fg_sum / max(fg_cnt, 1)
            fg_bg_int_ratio = (fg_mean / bg_mean) if bg_mean > 1e-12 else float("nan")
            fg_bg_area_ratio = fg_cnt / max(bg_cnt, 1)

            conf_rows.append({
                "split": "train",
                "sequence": seq,
                "class_label": SEQ_TO_CLASS[seq],
                "mask_source": mask_src,
                "n_train_frames": int(len(sub_s)),
                "raw_frame_mean": round(float(np.mean(frame_means)), 4),
                "background_mean_intensity": round(bg_mean, 4),
                "nucleus_mean_intensity": round(fg_mean, 4),
                "raw_p99_mean": round(float(np.mean(frame_p99s)), 4),
                "fg_to_bg_intensity_ratio": round(fg_bg_int_ratio, 4) if not math.isnan(fg_bg_int_ratio) else "NA",
                "fg_to_bg_area_ratio": round(fg_bg_area_ratio, 6),
                "confound_note": (
                    "Kare düzeyi %100 sonuçlar iki kayıt arasındaki parlaklık/koşul farkını da yansıtabilir; "
                    "Kontrol 2'de D07 başarısının ham -> min-max -> CLAHE ile düşmesi bunun kanıtıdır."
                ),
            })

    df_conf = ensure_sequence_str_col(pd.DataFrame(conf_rows))
    df_conf.to_csv(root / "confound_summary.csv", index=False, encoding="utf-8", na_rep="NA")
    return df_conf


def write_feature_definitions_table(root: Path) -> None:
    defs = [
        ("1", "int_mean", "Birinci derece yoğunluk", "μ = (1/N) Σ_{p∈M} I(p)", "yoğunluk (0–255)", "Çekirdek içi ortalama floresan parlaklık"),
        ("2", "int_median", "Birinci derece yoğunluk", "medyan({I(p) : p∈M})", "yoğunluk (0–255)", "Uç değerlere dayanıklı çekirdek parlaklık merkezi"),
        ("3", "int_std", "Birinci derece yoğunluk", "σ = √[(1/N) Σ (I(p)−μ)²] (ddof=0)", "yoğunluk", "Çekirdek içi kromatin parlaklık yayılımı"),
        ("4", "int_min", "Birinci derece yoğunluk", "min_{p∈M} I(p)", "yoğunluk", "Çekirdek içindeki en karanlık piksel (nükleol tabanı)"),
        ("5", "int_max", "Birinci derece yoğunluk", "max_{p∈M} I(p)", "yoğunluk", "Çekirdek içindeki en parlak kromatin odak değeri"),
        ("6", "int_skewness", "Birinci derece yoğunluk", "SciPy skew(I_M, bias=False)", "boyutsuzdur", "Yoğunluk dağılımının kuyruk asimetrisi"),
        ("7", "int_kurtosis", "Birinci derece yoğunluk", "SciPy kurtosis(I_M, fisher=True, bias=False)", "boyutsuzdur", "Normal dağılıma (0) kıyasla sivrilik / kuyruk ağırlığı"),
        ("8", "int_entropy", "Birinci derece yoğunluk", "−Σ_{b: p_b>0} p_b log₂(p_b) (256 kutu, ortak [lo,hi])", "bit", "Birinci derece yoğunluk düzensizliği / bilgi içeriği"),
        ("9", "shp_area", "Şekil", "A = |M| (8-komşuluk)", "piksel²", "Çekirdek izdüşüm büyüklüğü"),
        ("10", "shp_perimeter", "Şekil", "P = regionprops.perimeter", "piksel", "Çekirdek sınır çevresi uzunluğu"),
        ("11", "shp_circularity", "Şekil", "4πA / P² (P=0 ise NA)", "boyutsuzdur (0–1]", "Tam daireye (1.0) geometrik yakınlık"),
        ("12", "shp_eccentricity", "Şekil", "√(1 − (b/a)²) (eşdeğer elips)", "boyutsuzdur [0,1)", "Çekirdek uzama derecesi (0=daire, →1=eliptik)"),
        ("13", "shp_solidity", "Şekil", "A / A_{convex} (A_{convex}=0 ise NA)", "boyutsuzdur (0–1]", "Girinti veya birleşim çentiklerine duyarlı doluluk"),
        ("14", "shp_major_axis", "Şekil", "Eşdeğer atalet elipsinin büyük ekseni", "piksel", "Çekirdeğin ana uzanım boyu"),
        ("15", "shp_minor_axis", "Şekil", "Eşdeğer atalet elipsinin küçük ekseni", "piksel", "Çekirdeğin dik genişliği"),
        ("16", "shp_axis_ratio", "Şekil", "axis_major / axis_minor (minor=0 ise NA)", "boyutsuzdur ≥1", "En-boy uzama oranı"),
        ("17", "tex_contrast", "İkinci derece doku (GLCM)", "Σ_{i,j} (i−j)² P_{ij} (L=32, d=1, 4 yön ort.)", "kuantalanmış düzey²", "Komşu çekirdek içi pikseller arasındaki yerel yoğunluk sıçraması"),
        ("18", "tex_dissimilarity", "İkinci derece doku (GLCM)", "Σ_{i,j} |i−j| P_{ij}", "kuantalanmış düzey", "Doğrusal ağırlıklı yerel doku farklılığı"),
        ("19", "tex_homogeneity", "İkinci derece doku (GLCM)", "Σ_{i,j} P_{ij} / (1 + (i−j)²)", "boyutsuzdur (0–1]", "Köşegene yakın yumuşak/tekdüze doku geçişleri"),
        ("20", "tex_energy", "İkinci derece doku (GLCM)", "√(ASM) = √[Σ_{i,j} P_{ij}²]", "boyutsuzdur (0–1]", "Doku tekdüzeliği ve tekrarlı çift yoğunlaşması"),
        ("21", "tex_asm", "İkinci derece doku (GLCM)", "Σ_{i,j} P_{ij}²", "boyutsuzdur (0–1]", "Açısal ikinci moment (düzenlilik ölçüsü)"),
        ("22", "tex_correlation", "İkinci derece doku (GLCM)", "Σ_{i,j} (i−μ)(j−μ)P_{ij}/σ² (σ=0 ise NA)", "boyutsuzdur [−1,1]", "Komşu pikseller arasındaki doğrusal gri düzey bağımlılığı"),
        ("23", "tex_entropy", "İkinci derece doku (GLCM)", "−Σ_{P_{ij}>0} P_{ij} log₂(P_{ij})", "bit", "Piksel çifti geçişlerinin karmaşıklığı / düzensizliği"),
        ("24", "tex_max_prob", "İkinci derece doku (GLCM)", "max_{i,j} P_{ij}", "olasılık (0–1]", "En baskın gri düzey komşuluk çiftinin sıklığı"),
    ]
    df_def = pd.DataFrame(defs, columns=["no", "feature_name", "group", "formula", "unit", "meaning"])
    df_def.to_csv(root / "feature_definitions.csv", index=False, encoding="utf-8")


def run_stage5(project_root: str | Path | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    enable_prelock_test_ref_guard(active=True, reset=True)

    dataset_root = ensure_dataset(root)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    lo = float(cfg["dataset"]["train_common_intensity_range"]["lo"])
    hi = float(cfg["dataset"]["train_common_intensity_range"]["hi"])

    df_split = pd.read_csv(root / "split.csv", dtype={"sequence": str})
    df_active = df_split[df_split["split"].isin(["train", "val", "test"])].copy().reset_index(drop=True)
    assert len(df_active) == 164

    write_feature_definitions_table(root)
    df_glcm_grid = run_glcm_grid_experiment(root, dataset_root, df_split, lo=lo, hi=hi)
    df_confound = compute_train_confound_summary(root, dataset_root, df_split)

    all_cell_rows = []
    for m_code, mask_folder in (("A", "masks_a"), ("B", "masks_b")):
        for _, r in df_active.iterrows():
            seq, fi, sp = str(r["sequence"]), int(r["frame"]), str(r["split"])
            raw_im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"])
            lbl = read_image_safe(root / mask_folder / "labels" / seq / f"t{fi:03d}.tif")
            f_rows = extract_features_for_frame(
                raw_im, lbl, lo=lo, hi=hi, glcm_levels=32, glcm_distance=1, compute_d15=True
            )
            for fr in f_rows:
                all_cell_rows.append({
                    "method": m_code,
                    "sequence": seq,
                    "frame": fi,
                    "split": sp,
                    "object_id": fr["object_id"],
                    "sample_id": f"{m_code}_{seq}_t{fi:03d}_obj{fr['object_id']:03d}",
                    "class_label": SEQ_TO_CLASS[seq],
                    **{k: v for k, v in fr.items() if k != "object_id"},
                })

    df_cells = ensure_sequence_str_col(pd.DataFrame(all_cell_rows))
    df_cells.to_csv(root / "cells.csv", index=False, encoding="utf-8", na_rep="NA")

    df_frames = ensure_sequence_str_col(build_frames_summary_df(df_cells, df_split))
    assert len(df_frames) == 328  # 164 aktif kare x 2 yöntem (A ve B)
    df_frames.to_csv(root / "frames.csv", index=False, encoding="utf-8", na_rep="NA")

    d15_const_a = int(df_cells[df_cells["method"] == "A"]["d15_constant_nucleus"].sum())
    d15_const_b = int(df_cells[df_cells["method"] == "B"]["d15_constant_nucleus"].sum())
    test_reads = get_test_ref_read_count()
    assert test_reads == 0, f"Aşama 5 kilit öncesi test referansı okumamalı! Okuma sayacı={test_reads}"
    update_config_json(root, {"prelock_test_ref_read_counts": {"stage5_features": test_reads}})

    summary = {
        "n_cells_A": int(len(df_cells[df_cells["method"] == "A"])),
        "n_cells_B": int(len(df_cells[df_cells["method"] == "B"])),
        "d15_constant_nuclei_A": d15_const_a,
        "d15_constant_nuclei_B": d15_const_b,
        "n_frame_rows": int(len(df_frames)),
        "glcm_grid_rows": int(len(df_glcm_grid)),
        "confound_rows": int(len(df_confound)),
        "prelock_test_ref_reads": test_reads,
    }
    print(f"[AŞAMA 5 TAMAMLANDI] {summary} | Kilit öncesi test GT/ST/TRA okuma sayacı = {test_reads}")
    return summary


if __name__ == "__main__":
    run_stage5()

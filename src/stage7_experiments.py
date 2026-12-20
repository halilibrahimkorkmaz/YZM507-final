"""
AŞAMA 7 — Karar Kuralları, 32 Ana Deney (A: D01–D16, B: D01–D16) ve Kilit Protokolü (LOCK.json) (A1, A2, B3, B7)

KESİN KURALLAR:
- sklearn sınıflandırıcıları (SVM, RF, LogisticRegression vb.) KESİNLİKLE KULLANILMAZ.
- Model girdilerine dosya adı, sekans kodu, kare numarası, koordinat veya nesne kimliği GİRMEZ.
- Ölçekleme (ddof=0 z-puanı), medyan doldurma ve sınıf merkezleri YALNIZCA ilgili yöntemin train kümesinden hesaplanır.
- B7 NA Kuralı: Tanımsız precision, recall, F1 ve balanced_accuracy değerleri 0.0 değil "NA" yazılır.
- B3 Güven Aralığı: metrics.csv içine accuracy ve balanced_accuracy için %95 Wilson aralığı (birim, n ve
  çekirdek düzeyinde bağımsızlık uyarısı: TRA iz kesişimi Seq01 %95.65, Seq02 %65.62) eklenir.
- A1 Kilit Protokolü (LOCK.json):
  * lock_only=True  -> Test GT/ST/TRA okuma sayacının 0 olduğu doğrulanır; predictions.csv yazılır ve
                       ayrı LOCK.json dosyasına (predictions.csv, selection_artifacts.json ve best_model.pth
                       SHA-256 özetleri + UTC zaman damgası) kilitlenir. Test metrikleri HESAPLANMAZ!
  * lock_only=False -> LOCK.json yoksa RuntimeError fırlatır! LOCK.json varsa hem diskteki dosyaların hem de
                       bellekte yeniden üretilen tahminlerin SHA-256 özetini LOCK.json ile karşılaştırır;
                       en küçük uyuşmazlıkta dosyayı EZMEDEN RuntimeError ile durur!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import (
    SEQ_TO_CLASS,
    enable_prelock_test_ref_guard,
    get_test_ref_read_count,
    sha256_file,
    update_config_json,
)
from src.stage5_features import (
    ALL_24_FEATURES,
    D15_TEXTURE_COLS,
    INTENSITY_COLS,
    SHAPE_COLS,
    TEXTURE_COLS,
)
from src.stage6_selection import apply_imputation_and_zscore, fit_selection_on_train

WILSON_Z95 = 1.959963984540054


def wilson_ci_95(p_hat: float | str, n: int) -> tuple[float | str, float | str]:
    """Oran p_hat (0..1) ve örneklem büyüklüğü n için %95 Wilson güven aralığı (tanımsızsa 'NA')."""
    if p_hat == "NA" or n <= 0:
        return "NA", "NA"
    p = min(max(float(p_hat), 0.0), 1.0)
    z2 = WILSON_Z95 * WILSON_Z95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    rad = (p * (1.0 - p) / n) + (z2 / (4.0 * n * n))
    half = (WILSON_Z95 * math.sqrt(max(rad, 0.0))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return round(lo, 6), round(hi, 6)


def fit_nearest_centroid(X_train_z: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c0 = np.mean(X_train_z[y_train == 0], axis=0)
    c1 = np.mean(X_train_z[y_train == 1], axis=0)
    return c0, c1


def predict_nearest_centroid(X_z: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Öklid uzaklığı daha küçük sınıfa atar; tam eşitlikte sınıf 0 verir."""
    d0 = np.linalg.norm(X_z - c0[None, :], axis=1)
    d1 = np.linalg.norm(X_z - c1[None, :], axis=1)
    pred = np.where(d1 < d0, 1, 0).astype(int)
    return pred, d0, d1


def predict_single_threshold(x_tr: np.ndarray, y_tr: np.ndarray, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """D11: Eşik = iki geliştirme sınıf ortalamasının ortası; yön ortalamalardan; eşitlikte sınıf 0."""
    mu0 = float(np.mean(x_tr[y_tr == 0]))
    mu1 = float(np.mean(x_tr[y_tr == 1]))
    thresh = 0.5 * (mu0 + mu1)
    d0 = np.abs(x_eval - mu0)
    d1 = np.abs(x_eval - mu1)
    if mu1 > mu0:
        pred = np.where(x_eval > thresh, 1, 0).astype(int)
    elif mu1 < mu0:
        pred = np.where(x_eval < thresh, 1, 0).astype(int)
    else:
        pred = np.zeros(len(x_eval), dtype=int)
    meta = {"mu0_train": round(mu0, 6), "mu1_train": round(mu1, 6), "threshold": round(thresh, 6), "class1_higher": bool(mu1 > mu0)}
    return pred, d0, d1, meta


def vote_frame_predictions(
    df_split_sub: pd.DataFrame,
    df_nuc_preds: pd.DataFrame,
    method_code: str,
    exp_code: str,
    split_name: str,
) -> list[dict]:
    """
    Yönerge Sayfa 8, 9 ve 19 Kare Oylama Kuralı (D12 ve D16):
    - Kare listesi split.csv üzerinden oluşturulur.
    - Geçerli çekirdeği olmayan kare (n0=0, n1=0) -> predicted_class = -1 ('no_decision'); eşit oy kuralına sokulmaz!
    - n0 != n1 -> fazla oy alan sınıf.
    - n0 == n1 > 0 -> karedeki geçerli çekirdeklerin d0 ve d1 ortalamalarından küçük olan sınıf;
      iki ortalama da eşitse sınıf 0.
    """
    if len(df_nuc_preds) > 0:
        grouped = {
            (str(s), int(f)): grp
            for (s, f), grp in df_nuc_preds.groupby(["sequence", "frame"])
        }
    else:
        grouped = {}

    rows = []
    for _, r in df_split_sub.iterrows():
        seq = str(r["sequence"])
        fi = int(r["frame"])
        true_cls = SEQ_TO_CLASS[seq]
        sample_id = f"{method_code}_{seq}_t{fi:03d}"
        grp = grouped.get((seq, fi))

        if grp is None or len(grp) == 0:
            rows.append({
                "method": method_code,
                "experiment": exp_code,
                "unit": "frame",
                "split": split_name,
                "sequence": seq,
                "frame": fi,
                "object_id": 0,
                "sample_id": sample_id,
                "true_class": true_cls,
                "predicted_class": -1,
                "d0": "",
                "d1": "",
                "n0_votes": 0,
                "n1_votes": 0,
                "mean_d0": "",
                "mean_d1": "",
                "decision_reason": "no_decision_empty_frame",
            })
            continue

        preds_arr = grp["predicted_class"].to_numpy(dtype=int)
        d0_arr = grp["d0"].to_numpy(dtype=np.float64)
        d1_arr = grp["d1"].to_numpy(dtype=np.float64)
        n0 = int(np.sum(preds_arr == 0))
        n1 = int(np.sum(preds_arr == 1))
        md0 = float(np.mean(d0_arr))
        md1 = float(np.mean(d1_arr))

        if n0 > n1:
            p_cls = 0
            reason = "majority_class_0"
        elif n1 > n0:
            p_cls = 1
            reason = "majority_class_1"
        else:
            if md1 < md0:
                p_cls = 1
                reason = "tie_broken_by_smaller_mean_d1"
            elif md0 < md1:
                p_cls = 0
                reason = "tie_broken_by_smaller_mean_d0"
            else:
                p_cls = 0
                reason = "second_tie_default_class_0"

        rows.append({
            "method": method_code,
            "experiment": exp_code,
            "unit": "frame",
            "split": split_name,
            "sequence": seq,
            "frame": fi,
            "object_id": 0,
            "sample_id": sample_id,
            "true_class": true_cls,
            "predicted_class": p_cls,
            "d0": round(md0, 6),
            "d1": round(md1, 6),
            "n0_votes": n0,
            "n1_votes": n1,
            "mean_d0": round(md0, 6),
            "mean_d1": round(md1, 6),
            "decision_reason": reason,
        })
    return rows


def compute_classification_metrics(
    df_pred_sub: pd.DataFrame,
    dim_label: str,
    unit_name: str = "nucleus",
) -> dict:
    """
    Yönerge Sayfa 9 Sınıflandırma Metrikleri + B7 ('NA' kuralı) + B3 (%95 Wilson güven aralığı):
    - Satır: gerçek (0, 1), Sütun: tahmin (0, 1, no_decision [-1]).
    - no_decision kareleri doğrulukta hata, kendi sınıfının duyarlılığında kaçırılmış örnek sayılır.
    - Paydası sıfır / tanımsız olan precision, recall, F1 ve balanced_accuracy 0.0 değil 'NA' yazılır!
    """
    y_true = df_pred_sub["true_class"].to_numpy(dtype=int) if len(df_pred_sub) > 0 else np.array([], dtype=int)
    y_pred = df_pred_sub["predicted_class"].to_numpy(dtype=int) if len(df_pred_sub) > 0 else np.array([], dtype=int)
    n_tot = int(len(y_true))
    n0_true = int(np.sum(y_true == 0))
    n1_true = int(np.sum(y_true == 1))

    cm_00 = int(np.sum((y_true == 0) & (y_pred == 0)))
    cm_01 = int(np.sum((y_true == 0) & (y_pred == 1)))
    cm_0n = int(np.sum((y_true == 0) & (y_pred == -1)))

    cm_10 = int(np.sum((y_true == 1) & (y_pred == 0)))
    cm_11 = int(np.sum((y_true == 1) & (y_pred == 1)))
    cm_1n = int(np.sum((y_true == 1) & (y_pred == -1)))

    n_decided = int(np.sum(y_pred != -1))
    coverage: float | str = round(float(n_decided / n_tot), 6) if n_tot > 0 else "NA"
    acc: float | str = round(float((cm_00 + cm_11) / n_tot), 6) if n_tot > 0 else "NA"
    rec0: float | str = round(float(cm_00 / n0_true), 6) if n0_true > 0 else "NA"
    rec1: float | str = round(float(cm_11 / n1_true), 6) if n1_true > 0 else "NA"
    bal_acc: float | str = (
        round(0.5 * (float(rec0) + float(rec1)), 6)
        if (rec0 != "NA" and rec1 != "NA")
        else "NA"
    )

    tp = cm_11
    fp = cm_01
    fn = cm_10 + cm_1n
    prec1: float | str = round(float(tp / (tp + fp)), 6) if (tp + fp) > 0 else "NA"
    f1: float | str = (
        round(float(2.0 * tp / (2 * tp + fp + fn)), 6)
        if (prec1 != "NA" and rec1 != "NA" and (2 * tp + fp + fn) > 0)
        else "NA"
    )

    acc_lo, acc_hi = wilson_ci_95(acc, n_tot)
    bal_lo, bal_hi = wilson_ci_95(bal_acc, n_tot)

    if unit_name == "nucleus":
        indep_note = (
            "UYARI: Çekirdek düzeyinde örnekler bağımsız değildir (ardışık kareler ve tekrarlayan izler: "
            "TRA train-test iz kesişimi Seq01 %95.65, Seq02 %65.62); %95 Wilson aralığı yalnızca betimseldir."
        )
    else:
        indep_note = (
            f"Kare düzeyi (n={n_tot}); aynı kayıttaki ardışık zaman kareleri zamansal otokorelasyon içerir."
        )

    return {
        "dimension": dim_label,
        "n_total": n_tot,
        "n_class0": n0_true,
        "n_class1": n1_true,
        "n_decided": n_decided,
        "decision_coverage": coverage,
        "accuracy": acc,
        "acc_wilson95_low": acc_lo,
        "acc_wilson95_high": acc_hi,
        "balanced_accuracy": bal_acc,
        "bal_acc_wilson95_low": bal_lo,
        "bal_acc_wilson95_high": bal_hi,
        "ci_unit": unit_name,
        "ci_n": n_tot,
        "precision_pos1": prec1,
        "recall_pos1": rec1,
        "recall_neg0": rec0,
        "f1_pos1": f1,
        "cm_r0_p0": cm_00,
        "cm_r0_p1": cm_01,
        "cm_r0_p_nodec": cm_0n,
        "cm_r1_p0": cm_10,
        "cm_r1_p1": cm_11,
        "cm_r1_p_nodec": cm_1n,
        "independence_note": indep_note,
    }


def make_nucleus_pred_rows(
    df_sub: pd.DataFrame,
    method_code: str,
    exp_code: str,
    split_name: str,
    preds: np.ndarray,
    d0: np.ndarray,
    d1: np.ndarray,
    reason_label: str = "nearest_centroid",
) -> list[dict]:
    rows = []
    for idx_i, (_, r) in enumerate(df_sub.iterrows()):
        rows.append({
            "method": method_code,
            "experiment": exp_code,
            "unit": "nucleus",
            "split": split_name,
            "sequence": str(r["sequence"]),
            "frame": int(r["frame"]),
            "object_id": int(r["object_id"]),
            "sample_id": str(r["sample_id"]),
            "true_class": int(r["class_label"]),
            "predicted_class": int(preds[idx_i]),
            "d0": round(float(d0[idx_i]), 6),
            "d1": round(float(d1[idx_i]), 6),
            "n0_votes": "",
            "n1_votes": "",
            "mean_d0": "",
            "mean_d1": "",
            "decision_reason": reason_label,
        })
    return rows


def _resolve_best_model_path(root: Path) -> Path:
    if (root / "best_model.pth").is_file():
        return root / "best_model.pth"
    cands = sorted((root / "unet_output").rglob("best_model.pth")) if (root / "unet_output").is_dir() else []
    if cands:
        return cands[-1]
    raise FileNotFoundError(
        f"LOCK.json için best_model.pth bulunamadı ({root / 'best_model.pth'} veya unet_output/**/best_model.pth)!"
    )


def _serialize_predictions_csv_bytes(df_preds: pd.DataFrame) -> bytes:
    """İşletim sisteminden (CRLF vs LF) bağımsız deterministik SHA-256 için LF satır sonlu UTF-8 baytları üretir."""
    csv_text = df_preds.to_csv(index=False, lineterminator="\n")
    return csv_text.encode("utf-8")


def _generate_all_32_predictions(
    df_split: pd.DataFrame,
    df_cells: pd.DataFrame,
    df_frames: pd.DataFrame,
    sel_art: dict,
) -> tuple[pd.DataFrame, dict[str, str], dict, dict, dict]:
    frame_72_cols = [f"{feat}__{st}" for feat in ALL_24_FEATURES for st in ("mean", "std", "median")]
    d15_16_cols = SHAPE_COLS + D15_TEXTURE_COLS
    assert len(d15_16_cols) == 16

    all_pred_rows: list[dict] = []
    exp_dim_map: dict[str, str] = {}
    d12_selection_log: dict[str, dict] = {}
    d11_threshold_log: dict[str, dict] = {}
    d15_imputation_log: dict[str, dict] = {}

    for m_code in ("A", "B"):
        art_nuc = sel_art["nucleus_24"][m_code]
        z_nuc = art_nuc["z_params"]
        sel_sets = art_nuc["selected_sets"]

        art_frm = sel_art["frame_72"][m_code]
        z_frm = art_frm["z_params"]
        top10_frm = art_frm["selected_sets"]["top_10"]

        sub_c = df_cells[df_cells["method"] == m_code].copy()
        tr_c = sub_c[sub_c["split"] == "train"].reset_index(drop=True)
        va_c = sub_c[sub_c["split"] == "val"].reset_index(drop=True)
        te_c = sub_c[sub_c["split"] == "test"].reset_index(drop=True)
        y_tr_c = tr_c["class_label"].to_numpy(dtype=int)

        nuc_exp_specs = [
            ("D01", INTENSITY_COLS),
            ("D02", SHAPE_COLS),
            ("D03", TEXTURE_COLS),
            ("D04", INTENSITY_COLS + SHAPE_COLS),
            ("D05", INTENSITY_COLS + TEXTURE_COLS),
            ("D06", SHAPE_COLS + TEXTURE_COLS),
            ("D07", ALL_24_FEATURES),
            ("D08", sel_sets["top_10"]),
            ("D09", sel_sets["top_5"]),
            ("D10", sel_sets["top_3"]),
        ]

        cached_nuc_preds: dict[tuple[str, str], pd.DataFrame] = {}

        for exp_code, f_list in nuc_exp_specs:
            exp_dim_map[f"{m_code}-{exp_code}"] = str(len(f_list))
            X_tr = apply_imputation_and_zscore(tr_c, f_list, z_nuc, standardize=True)
            c0, c1 = fit_nearest_centroid(X_tr, y_tr_c)

            for sp_name, df_ev in (("val", va_c), ("test", te_c)):
                X_ev = apply_imputation_and_zscore(df_ev, f_list, z_nuc, standardize=True)
                pr, d0, d1 = predict_nearest_centroid(X_ev, c0, c1)
                rows_e = make_nucleus_pred_rows(df_ev, m_code, exp_code, sp_name, pr, d0, d1)
                all_pred_rows.extend(rows_e)
                if exp_code in ("D08", "D09", "D10"):
                    cached_nuc_preds[(exp_code, sp_name)] = pd.DataFrame(rows_e)

        # D11: En yüksek Fisher puanlı 1 özellik, tek eşik
        top1_feat = sel_sets["top_1"][0]
        exp_dim_map[f"{m_code}-D11"] = "1"
        x_tr_1 = apply_imputation_and_zscore(tr_c, [top1_feat], z_nuc, standardize=True)[:, 0]
        for sp_name, df_ev in (("val", va_c), ("test", te_c)):
            x_ev_1 = apply_imputation_and_zscore(df_ev, [top1_feat], z_nuc, standardize=True)[:, 0]
            pr1, d0_1, d1_1, meta11 = predict_single_threshold(x_tr_1, y_tr_c, x_ev_1)
            d11_threshold_log[m_code] = {"feature": top1_feat, **meta11}
            all_pred_rows.extend(
                make_nucleus_pred_rows(df_ev, m_code, "D11", sp_name, pr1, d0_1, d1_1, reason_label="single_midpoint_threshold")
            )

        # D12: D08(10), D09(5), D10(3) arasından YALNIZCA val dengeli doğruluğuna göre kare oylama seçimi (eşitlikte az özellik)
        sp_val_df = df_split[df_split["split"] == "val"].reset_index(drop=True)
        sp_test_df = df_split[df_split["split"] == "test"].reset_index(drop=True)
        d12_candidates = []
        for cand_exp, cand_k in (("D10", len(sel_sets["top_3"])), ("D09", len(sel_sets["top_5"])), ("D08", len(sel_sets["top_10"]))):
            val_vote_rows = vote_frame_predictions(sp_val_df, cached_nuc_preds[(cand_exp, "val")], m_code, "D12", "val")
            m_val_vote = compute_classification_metrics(pd.DataFrame(val_vote_rows), str(cand_k), unit_name="frame")
            ba_num = float(m_val_vote["balanced_accuracy"]) if m_val_vote["balanced_accuracy"] != "NA" else -1.0
            d12_candidates.append((ba_num, -cand_k, cand_exp, cand_k, val_vote_rows))

        d12_best = sorted(d12_candidates, reverse=True)[0]
        chosen_exp_for_d12 = d12_best[2]
        chosen_k_for_d12 = d12_best[3]
        exp_dim_map[f"{m_code}-D12"] = f"{chosen_k_for_d12} ({chosen_exp_for_d12})"
        d12_selection_log[m_code] = {
            "selected_source": chosen_exp_for_d12,
            "selected_dim": chosen_k_for_d12,
            "val_balanced_accuracy_by_candidate": {c[2]: c[0] for c in d12_candidates},
        }
        all_pred_rows.extend(d12_best[4])
        all_pred_rows.extend(
            vote_frame_predictions(sp_test_df, cached_nuc_preds[(chosen_exp_for_d12, "test")], m_code, "D12", "test")
        )

        # D13 (72 kare özelliği) ve D14 (seçilmiş 10 kare özelliği)
        sub_f = df_frames[df_frames["method"] == m_code].copy()
        tr_f_valid = sub_f[(sub_f["split"] == "train") & (sub_f["n_nuclei"] > 0)].reset_index(drop=True)
        y_tr_f = tr_f_valid["class_label"].to_numpy(dtype=int)

        for f_exp_code, f_cols in (("D13", frame_72_cols), ("D14", top10_frm)):
            exp_dim_map[f"{m_code}-{f_exp_code}"] = str(len(f_cols))
            Xf_tr = apply_imputation_and_zscore(tr_f_valid, f_cols, z_frm, standardize=True)
            cf0, cf1 = fit_nearest_centroid(Xf_tr, y_tr_f)

            for sp_name in ("val", "test"):
                ev_f = sub_f[sub_f["split"] == sp_name].reset_index(drop=True)
                valid_idx = ev_f["n_nuclei"].to_numpy(dtype=int) > 0
                Xf_ev = apply_imputation_and_zscore(ev_f, f_cols, z_frm, standardize=True)
                pf, df0, df1 = predict_nearest_centroid(Xf_ev, cf0, cf1)

                for i_r, (_, rf) in enumerate(ev_f.iterrows()):
                    seq_r, fi_r = str(rf["sequence"]), int(rf["frame"])
                    if not valid_idx[i_r]:
                        all_pred_rows.append({
                            "method": m_code, "experiment": f_exp_code, "unit": "frame", "split": sp_name,
                            "sequence": seq_r, "frame": fi_r, "object_id": 0,
                            "sample_id": f"{m_code}_{seq_r}_t{fi_r:03d}",
                            "true_class": int(rf["class_label"]), "predicted_class": -1,
                            "d0": "", "d1": "", "n0_votes": "", "n1_votes": "",
                            "mean_d0": "", "mean_d1": "", "decision_reason": "no_decision_empty_frame",
                        })
                    else:
                        all_pred_rows.append({
                            "method": m_code, "experiment": f_exp_code, "unit": "frame", "split": sp_name,
                            "sequence": seq_r, "frame": fi_r, "object_id": 0,
                            "sample_id": f"{m_code}_{seq_r}_t{fi_r:03d}",
                            "true_class": int(rf["class_label"]), "predicted_class": int(pf[i_r]),
                            "d0": round(float(df0[i_r]), 6), "d1": round(float(df1[i_r]), 6),
                            "n0_votes": "", "n1_votes": "", "mean_d0": "", "mean_d1": "",
                            "decision_reason": "frame_summary_nearest_centroid",
                        })

        # D15: Şekil(8) + Çekirdek-İçi Normalize Doku(8) = 16 özellik
        _, art_d15 = fit_selection_on_train(tr_c, d15_16_cols, target_sizes=(16, 1))
        z_d15 = art_d15["z_params"]
        exp_dim_map[f"{m_code}-D15"] = "16"
        exp_dim_map[f"{m_code}-D16"] = "D15"

        d15_imputation_log[m_code] = {
            "constant_nuclei_train": int(tr_c["d15_constant_nucleus"].sum()),
            "constant_nuclei_val": int(va_c["d15_constant_nucleus"].sum()),
            "constant_nuclei_test": int(te_c["d15_constant_nucleus"].sum()),
        }

        X15_tr = apply_imputation_and_zscore(tr_c, d15_16_cols, z_d15, standardize=True)
        c15_0, c15_1 = fit_nearest_centroid(X15_tr, y_tr_c)

        for sp_name, df_ev, sp_frame_df in (("val", va_c, sp_val_df), ("test", te_c, sp_test_df)):
            X15_ev = apply_imputation_and_zscore(df_ev, d15_16_cols, z_d15, standardize=True)
            p15, d15_0, d15_1 = predict_nearest_centroid(X15_ev, c15_0, c15_1)
            rows_15 = make_nucleus_pred_rows(df_ev, m_code, "D15", sp_name, p15, d15_0, d15_1, reason_label="per_nucleus_norm_nearest_centroid")
            all_pred_rows.extend(rows_15)

            rows_16 = vote_frame_predictions(sp_frame_df, pd.DataFrame(rows_15), m_code, "D16", sp_name)
            all_pred_rows.extend(rows_16)

    return pd.DataFrame(all_pred_rows), exp_dim_map, d11_threshold_log, d12_selection_log, d15_imputation_log


def _verify_against_lock_file(
    root: Path,
    lock_obj: dict,
    regen_pred_bytes: bytes,
    sel_art_path: Path,
    best_model_path: Path,
) -> None:
    """
    LOCK.json ile hem diskteki dosyaların hem de yeniden üretilen tahminlerin SHA-256 özetini doğrular.
    En küçük farkta hiçbir dosyayı EZMEDEN RuntimeError fırlatır (A1).
    """
    pred_csv = root / "predictions.csv"
    if not pred_csv.is_file():
        raise RuntimeError("A1 KİLİT İHLALİ: LOCK.json mevcut ancak diskte predictions.csv bulunamadı!")

    disk_pred_sha = sha256_file(pred_csv)
    regen_pred_sha = hashlib.sha256(regen_pred_bytes).hexdigest()
    sel_sha = sha256_file(sel_art_path)
    model_sha = sha256_file(best_model_path)

    expected_pred_sha = lock_obj["predictions_csv_sha256"]
    expected_sel_sha = lock_obj["selection_artifacts_json_sha256"]
    expected_model_sha = lock_obj["best_model_pth_sha256"]

    if disk_pred_sha != expected_pred_sha:
        raise RuntimeError(
            f"A1 SHA-256 KİLİT İHLALİ: Diskteki predictions.csv kilitten sonra değiştirilmiş! "
            f"(disk={disk_pred_sha} != LOCK={expected_pred_sha}). Dosya ezilmedi."
        )
    if regen_pred_sha != expected_pred_sha:
        raise RuntimeError(
            f"A1 SHA-256 KİLİT İHLALİ: Yeniden üretilen tahminler LOCK.json ile uyuşmuyor! "
            f"(regen={regen_pred_sha} != LOCK={expected_pred_sha}). predictions.csv ezilmedi."
        )
    if sel_sha != expected_sel_sha:
        raise RuntimeError(
            f"A1 SHA-256 KİLİT İHLALİ: selection_artifacts.json kilitten sonra değişmiş! "
            f"(disk={sel_sha} != LOCK={expected_sel_sha})."
        )
    if model_sha != expected_model_sha:
        raise RuntimeError(
            f"A1 SHA-256 KİLİT İHLALİ: best_model.pth kilitten sonra değişmiş! "
            f"(disk={model_sha} != LOCK={expected_model_sha})."
        )


def run_stage7(project_root: str | Path | None = None, lock_only: bool = False) -> dict:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    lock_path = root / "LOCK.json"

    # A1: lock_only=False iken LOCK.json yoksa derhal RuntimeError fırlat!
    if (not lock_only) and (not lock_path.is_file()):
        raise RuntimeError(
            "A1 KİLİT HATASI: LOCK.json bulunamadı! Test metrikleri hesaplanmadan önce "
            "run_stage7(lock_only=True) çalıştırılmalı ve 1. LOCK commit'i alınmalıdır."
        )

    if lock_only:
        enable_prelock_test_ref_guard(active=True, reset=True)

    sel_art_path = root / "selection_artifacts.json"
    best_model_path = _resolve_best_model_path(root)

    df_split = pd.read_csv(root / "split.csv", dtype={"sequence": str})
    df_cells = pd.read_csv(root / "cells.csv", dtype={"sequence": str}, na_values=["NA", ""])
    df_frames = pd.read_csv(root / "frames.csv", dtype={"sequence": str}, na_values=["NA", ""])
    sel_art = json.loads(sel_art_path.read_text(encoding="utf-8"))

    # Her koşulda tahminleri deterministik olarak bellekte üret
    df_preds, exp_dim_map, d11_log, d12_log, d15_log = _generate_all_32_predictions(
        df_split, df_cells, df_frames, sel_art
    )
    pred_bytes = _serialize_predictions_csv_bytes(df_preds)
    pred_sha = hashlib.sha256(pred_bytes).hexdigest()

    if lock_only:
        test_reads = get_test_ref_read_count()
        assert test_reads == 0, f"Aşama 7 kilit öncesi test referansı okumamalı! Sayaç={test_reads}"

        if lock_path.is_file():
            lock_obj = json.loads(lock_path.read_text(encoding="utf-8"))
            _verify_against_lock_file(root, lock_obj, pred_bytes, sel_art_path, best_model_path)
            print(
                f"[AŞAMA 7 MEVCUT KİLİT DOĞRULANDI] LOCK.json korundu | predictions SHA-256 = {pred_sha} | "
                f"Test ref okuma sayacı = {test_reads}"
            )
            return {"locked": True, "predictions_sha256": pred_sha, "reused_existing_lock": True}

        # İlk kez kilitleme: predictions.csv ve LOCK.json yazılır; test metrikleri HESAPLANMAZ!
        (root / "predictions.csv").write_bytes(pred_bytes)
        update_config_json(root, {
            "d11_single_threshold_rules": d11_log,
            "d12_val_majority_selection": d12_log,
            "d15_constant_nuclei_counts": d15_log,
            "experiment_dimensions": exp_dim_map,
            "locked_before_test_metrics": True,
            "prelock_test_ref_read_counts": {"stage7_lock": test_reads},
        })

        lock_payload = {
            "locked_at_utc": datetime.now(timezone.utc).isoformat(),
            "predictions_csv_sha256": pred_sha,
            "selection_artifacts_json_sha256": sha256_file(sel_art_path),
            "best_model_pth_sha256": sha256_file(best_model_path),
            "best_model_pth_relpath": best_model_path.relative_to(root).as_posix(),
            "prelock_test_ref_read_count": test_reads,
        }
        lock_path.write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print("[AŞAMA 7 KİLİTLENDİ — LOCK.json OLUŞTURULDU (1. GITHUB COMMIT İÇİN HAZIR)]")
        print(f"  predictions.csv SHA-256        : {lock_payload['predictions_csv_sha256']}")
        print(f"  selection_artifacts.json SHA-256: {lock_payload['selection_artifacts_json_sha256']}")
        print(f"  best_model.pth SHA-256          : {lock_payload['best_model_pth_sha256']}")
        print(f"  Kilit öncesi test ref okuma sayacı: {test_reads}")
        print("  Test metrikleri HESAPLANMADI. Şimdi 'LOCK: config + test predictions' mesajıyla 1. commit alınmalıdır.")
        return {"locked": True, "predictions_sha256": pred_sha, "lock_file": "LOCK.json"}

    # lock_only == False -> LOCK.json ve yeniden üretilen tahminlerin SHA-256 özetini doğrula (farklıysa EZME, DUR!)
    lock_obj = json.loads(lock_path.read_text(encoding="utf-8"))
    _verify_against_lock_file(root, lock_obj, pred_bytes, sel_art_path, best_model_path)

    # KİLİT DOĞRULAMASI GEÇTİ -> 32 deney x (val, test) = 64 satırlık metrics.csv üretimi
    metric_rows = []
    exp_codes = [f"D{i:02d}" for i in range(1, 17)]
    for sp_name in ("val", "test"):
        for m_code in ("A", "B"):
            for exp_code in exp_codes:
                sub_p = df_preds[
                    (df_preds["split"] == sp_name)
                    & (df_preds["method"] == m_code)
                    & (df_preds["experiment"] == exp_code)
                ]
                assert len(sub_p) > 0, f"Eksik tahmin grubu: {sp_name} {m_code}-{exp_code}"
                unit_name = str(sub_p["unit"].iloc[0])
                m_dict = compute_classification_metrics(
                    sub_p, exp_dim_map[f"{m_code}-{exp_code}"], unit_name=unit_name
                )
                metric_rows.append({
                    "split": sp_name,
                    "method": m_code,
                    "experiment": exp_code,
                    "exp_full_id": f"{m_code}-{exp_code}",
                    "unit": unit_name,
                    **m_dict,
                })

    df_metrics = pd.DataFrame(metric_rows)
    assert len(df_metrics) == 64
    df_metrics.to_csv(root / "metrics.csv", index=False, encoding="utf-8", na_rep="NA")
    print("[AŞAMA 7 KİLİT SONRASI METRİKLERİ TAMAMLANDI] SHA-256 doğrulandı ve 64 satırlık metrics.csv yazıldı.")
    return {"locked": True, "sha256_verified": True, "n_metric_rows": len(df_metrics)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock-only", action="store_true", help="Test metriklerini hesaplamadan LOCK.json + predictions.csv kilitle")
    args = ap.parse_args()
    run_stage7(lock_only=args.lock_only)

"""
AŞAMA 8 — Üç Kontrol İncelemesi, Sınır Hatası Dağılımı ve Hata Taksonomisi (A2, A3, B2, B5)

1. Kontrol 1 (Görsel Tahmin — A3): YALNIZCA öğrencinin doldurduğu 'visual_predictions.csv' (10 satır 0/1)
   dosyasını okur (TEMPLATE'e düşme YOKTUR); visual_key.csv ve aynı 10 val karesindeki A-D12 / B-D12 ile karşılaştırır.
2. Kontrol 2 (D07 Ön İşleme Etkisi — B4 kanıtı): Maskeleri SABİT tutarak D07 deneyini (a) ham görüntü,
   (b) kare bazlı min-max [0,1], (c) OpenCV CLAHE(clipLimit=2.0, tileGridSize=(8,8)) ile karşılaştırır.
3. Kontrol 3 (Sınır Hatası Etkisi — B2): GT/SEG bulunan karelerde A ve B nesnelerini aynı referans GT çekirdeğiyle
   IoU >= 0.50 bire bir eşleştirir; GT çekirdeklerinin sekans ve split dağılımını (control3_gt_distribution.csv
   ve control3_boundary_summary.csv içinde n sütunları) kaydeder ve 6 özelliğin |tahmin - GT| farkını özetler.
4. Hata Taksonomisi ve Galerisi (B5): Birleşmiş (merged), parçalanmış (split), fazladan saptanmış (extra/FP)
   ve kaçırılmış (missed/FN) çekirdek sayılarını yöntem × sekans × split bazında error_taxonomy_summary.csv
   tablosuna döker (seçilen ortak son işlem parametreleri ve val önce/sonra MAE ile birlikte).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import (
    SEQ_TO_CLASS,
    enable_prelock_test_ref_guard,
    ensure_dataset,
    ensure_sequence_str_col,
    frame_paths,
    read_image_safe,
)
from src.stage2_blind_prep import verify_visual_predictions_gate
from src.stage5_features import ALL_24_FEATURES, extract_features_for_frame
from src.stage6_selection import apply_imputation_and_zscore, fit_selection_on_train
from src.stage7_experiments import (
    compute_classification_metrics,
    fit_nearest_centroid,
    predict_nearest_centroid,
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def run_control1_visual_comparison(root: Path) -> pd.DataFrame:
    """Kontrol 1 (A3): YALNIZCA visual_predictions.csv kabul edilir; TEMPLATE fallback yoktur."""
    verify_visual_predictions_gate(root)
    key_path = root / "visual_key.csv"
    user_csv = root / "visual_predictions.csv"
    assert key_path.is_file() and user_csv.is_file(), "visual_key.csv veya visual_predictions.csv bulunamadı!"

    df_key = pd.read_csv(key_path, dtype={"sequence": str})
    df_usr = pd.read_csv(user_csv, keep_default_na=False)
    df_usr["user_pred"] = pd.to_numeric(df_usr["predicted_class"]).astype(int)
    if "note" not in df_usr.columns:
        df_usr["note"] = ""

    df_all_p = pd.read_csv(root / "predictions.csv", dtype={"sequence": str}, low_memory=False)
    d12_a = df_all_p[(df_all_p["method"] == "A") & (df_all_p["experiment"] == "D12") & (df_all_p["split"] == "val")].set_index(["sequence", "frame"])
    d12_b = df_all_p[(df_all_p["method"] == "B") & (df_all_p["experiment"] == "D12") & (df_all_p["split"] == "val")].set_index(["sequence", "frame"])

    merged = df_key.merge(df_usr[["blind_id", "user_pred", "note"]], on="blind_id", how="inner")
    assert len(merged) == 10

    merged["A_D12_pred"] = [int(d12_a.loc[(str(r["sequence"]), int(r["frame"])), "predicted_class"]) for _, r in merged.iterrows()]
    merged["B_D12_pred"] = [int(d12_b.loc[(str(r["sequence"]), int(r["frame"])), "predicted_class"]) for _, r in merged.iterrows()]
    merged["user_correct"] = (merged["user_pred"] == merged["true_class"]).astype(int)
    merged["A_D12_correct"] = (merged["A_D12_pred"] == merged["true_class"]).astype(int)
    merged["B_D12_correct"] = (merged["B_D12_pred"] == merged["true_class"]).astype(int)

    merged = ensure_sequence_str_col(merged)
    merged.to_csv(root / "control1_visual_vs_d12.csv", index=False, encoding="utf-8")
    return merged


def preprocess_frame_mode(raw_u8: np.ndarray, mode: str) -> tuple[np.ndarray, bool]:
    f = raw_u8.astype(np.float64)
    mn, mx = float(f.min()), float(f.max())
    if mx <= mn + 1e-15:
        mm = np.zeros_like(f, dtype=np.float64)
        is_const = True
    else:
        mm = (f - mn) / (mx - mn)
        is_const = False

    if mode == "minmax":
        return mm, is_const
    if mode == "clahe":
        u8 = np.clip(np.round(mm * 255.0), 0, 255).astype(np.uint8)
        clahe_u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
        return clahe_u8.astype(np.float64) / 255.0, is_const
    raise ValueError(f"Bilinmeyen ön işleme modu: {mode}")


def run_control2_preprocessing_d07(root: Path, dataset_root: Path) -> pd.DataFrame:
    """Kontrol 2: Sabit maskelerle D07 (a) Ham [metrics.csv'den tekrar kullanılır], (b) Kare min-max, (c) CLAHE."""
    df_split = pd.read_csv(root / "split.csv", dtype={"sequence": str})
    df_active = df_split[df_split["split"].isin(["train", "val", "test"])].copy().reset_index(drop=True)
    df_metrics = pd.read_csv(root / "metrics.csv", keep_default_na=False)

    rows = []
    for m_code in ("A", "B"):
        for sp_name in ("val", "test"):
            r_raw = df_metrics[
                (df_metrics["method"] == m_code) & (df_metrics["experiment"] == "D07") & (df_metrics["split"] == sp_name)
            ].iloc[0]
            rows.append({
                "method": m_code,
                "preprocessing": "raw_original",
                "clahe_settings": "yok (ham piksel)",
                "split": sp_name,
                "n_nuclei": int(r_raw["n_total"]),
                "constant_frames_flagged": 0,
                "accuracy": float(r_raw["accuracy"]) if r_raw["accuracy"] != "NA" else "NA",
                "balanced_accuracy": float(r_raw["balanced_accuracy"]) if r_raw["balanced_accuracy"] != "NA" else "NA",
                "f1_pos1": float(r_raw["f1_pos1"]) if r_raw["f1_pos1"] != "NA" else "NA",
            })

    for mode_name in ("minmax", "clahe"):
        clahe_tag = "clipLimit=2.0, tileGridSize=(8,8)" if mode_name == "clahe" else "yok (kare min-max [0,1])"
        for m_code, mask_folder in (("A", "masks_a"), ("B", "masks_b")):
            cell_recs = []
            const_frames = 0
            for _, r in df_active.iterrows():
                seq, fi, sp = str(r["sequence"]), int(r["frame"]), str(r["split"])
                raw_im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"])
                proc_im, is_c = preprocess_frame_mode(raw_im, mode_name)
                if is_c:
                    const_frames += 1
                lbl = read_image_safe(root / mask_folder / "labels" / seq / f"t{fi:03d}.tif")
                f_list = extract_features_for_frame(
                    proc_im, lbl, lo=0.0, hi=1.0, glcm_levels=32, glcm_distance=1, compute_d15=False
                )
                for fr in f_list:
                    cell_recs.append({"split": sp, "class_label": SEQ_TO_CLASS[seq], **fr})

            df_c = pd.DataFrame(cell_recs)
            tr_c = df_c[df_c["split"] == "train"].reset_index(drop=True)
            _, art = fit_selection_on_train(tr_c, ALL_24_FEATURES, target_sizes=(24, 1))
            X_tr = apply_imputation_and_zscore(tr_c, ALL_24_FEATURES, art["z_params"], standardize=True)
            y_tr = tr_c["class_label"].to_numpy(dtype=int)
            c0, c1 = fit_nearest_centroid(X_tr, y_tr)

            for sp_name in ("val", "test"):
                ev_c = df_c[df_c["split"] == sp_name].reset_index(drop=True)
                X_ev = apply_imputation_and_zscore(ev_c, ALL_24_FEATURES, art["z_params"], standardize=True)
                pr, _, _ = predict_nearest_centroid(X_ev, c0, c1)
                tmp_df = pd.DataFrame({"true_class": ev_c["class_label"].to_numpy(int), "predicted_class": pr})
                met = compute_classification_metrics(tmp_df, "24", unit_name="nucleus")
                rows.append({
                    "method": m_code,
                    "preprocessing": mode_name,
                    "clahe_settings": clahe_tag,
                    "split": sp_name,
                    "n_nuclei": int(met["n_total"]),
                    "constant_frames_flagged": const_frames,
                    "accuracy": met["accuracy"],
                    "balanced_accuracy": met["balanced_accuracy"],
                    "f1_pos1": met["f1_pos1"],
                })

    df_c2 = pd.DataFrame(rows)
    df_c2.to_csv(root / "control2_preprocessing_d07.csv", index=False, encoding="utf-8", na_rep="NA")
    return df_c2


def greedy_iou_match(gt_lbl: np.ndarray, pred_lbl: np.ndarray, iou_thresh: float = 0.50) -> tuple[dict[int, tuple[int, float]], list[tuple[int, int, float]]]:
    gt_ids = [int(x) for x in np.unique(gt_lbl) if x > 0]
    pr_ids = [int(x) for x in np.unique(pred_lbl) if x > 0]
    if not gt_ids or not pr_ids:
        return {}, []

    both_pos = (gt_lbl > 0) & (pred_lbl > 0)
    if not np.any(both_pos):
        return {}, []

    gt_areas = {gid: int(np.count_nonzero(gt_lbl == gid)) for gid in gt_ids}
    pr_areas = {pid: int(np.count_nonzero(pred_lbl == pid)) for pid in pr_ids}

    pairs_arr = np.stack([gt_lbl[both_pos], pred_lbl[both_pos]], axis=1)
    uniq_pairs, inter_counts = np.unique(pairs_arr, axis=0, return_counts=True)

    cand_pairs = []
    all_overlaps = []
    for (gid_raw, pid_raw), inter_raw in zip(uniq_pairs, inter_counts):
        gid, pid, inter = int(gid_raw), int(pid_raw), int(inter_raw)
        union = gt_areas[gid] + pr_areas[pid] - inter
        iou = float(inter / union) if union > 0 else 0.0
        all_overlaps.append((gid, pid, iou))
        if iou >= iou_thresh:
            cand_pairs.append((iou, gid, pid))

    cand_pairs.sort(reverse=True)
    used_gt: set[int] = set()
    used_pr: set[int] = set()
    matched: dict[int, tuple[int, float]] = {}
    for iou, gid, pid in cand_pairs:
        if gid not in used_gt and pid not in used_pr:
            used_gt.add(gid)
            used_pr.add(pid)
            matched[gid] = (pid, iou)
    return matched, all_overlaps


def run_control3_boundary_and_error_gallery(root: Path, dataset_root: Path) -> dict:
    """
    Kontrol 3 (B2): GT çekirdeklerinin sekans ve split dağılımını (n) kaydeder ve ortak eşleşen
    GT çekirdeklerinde 6 özelliğin |tahmin - GT| mutlak farkını karşılaştırır.
    Hata Taksonomisi (B5): birleşmiş, parçalanmış, fazla ve kaçırılmış çekirdekleri yöntem × sekans × split
    bazında error_taxonomy_summary.csv tablosuna döker.
    """
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    lo = float(cfg["dataset"]["train_common_intensity_range"]["lo"])
    hi = float(cfg["dataset"]["train_common_intensity_range"]["hi"])
    sel_post = cfg.get("common_postprocessing_val_selection", {}).get("selected", {})

    df_inv = pd.read_csv(root / "inventory.csv", dtype={"sequence": str})
    df_cells = pd.read_csv(root / "cells.csv", dtype={"sequence": str}, na_values=["NA", ""])
    cells_idx = df_cells.set_index(["method", "sequence", "frame", "object_id"])

    gt_active = df_inv[(df_inv["split"].isin(["train", "val", "test"])) & (df_inv["gt_exists"] == 1)].copy()

    compare_6_cols = [
        ("shp_area", "Alan (px²)"),
        ("shp_perimeter", "Çevre (px)"),
        ("shp_circularity", "Dairesellik"),
        ("int_mean", "Ortalama Yoğunluk"),
        ("tex_contrast", "GLCM Kontrast"),
        ("int_entropy", "Yoğunluk Entropisi (bit)"),
    ]

    common_rows = []
    gt_dist_acc: dict[tuple[str, str], dict[str, int]] = {
        (sp, sq): {"n_gt_frames": 0, "n_total_gt_nuclei": 0, "n_matched_A": 0, "n_matched_B": 0, "n_common_AB": 0}
        for sp in ("train", "val", "test")
        for sq in ("01", "02")
    }
    unmatched_gt_a = 0
    unmatched_gt_b = 0
    total_gt_objects = 0

    for _, r in gt_active.iterrows():
        seq, fi, sp = str(r["sequence"]), int(r["frame"]), str(r["split"])
        raw_im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"])
        gt_lbl = read_image_safe(frame_paths(dataset_root, seq, fi)["gt"])
        lbl_a = read_image_safe(root / "masks_a" / "labels" / seq / f"t{fi:03d}.tif")
        lbl_b = read_image_safe(root / "masks_b" / "labels" / seq / f"t{fi:03d}.tif")

        gt_feats_list = extract_features_for_frame(raw_im, gt_lbl, lo=lo, hi=hi, glcm_levels=32, glcm_distance=1, compute_d15=False)
        gt_feat_map = {int(fr["object_id"]): fr for fr in gt_feats_list}
        n_gt_f = len(gt_feat_map)
        total_gt_objects += n_gt_f

        match_a, _ = greedy_iou_match(gt_lbl, lbl_a, iou_thresh=0.50)
        match_b, _ = greedy_iou_match(gt_lbl, lbl_b, iou_thresh=0.50)
        unmatched_gt_a += (n_gt_f - len(match_a))
        unmatched_gt_b += (n_gt_f - len(match_b))

        common_gids = sorted(set(match_a.keys()) & set(match_b.keys()))
        d_slot = gt_dist_acc[(sp, seq)]
        d_slot["n_gt_frames"] += 1
        d_slot["n_total_gt_nuclei"] += n_gt_f
        d_slot["n_matched_A"] += len(match_a)
        d_slot["n_matched_B"] += len(match_b)
        d_slot["n_common_AB"] += len(common_gids)

        for gid in common_gids:
            aid, iou_a = match_a[gid]
            bid, iou_b = match_b[gid]
            gf = gt_feat_map[gid]
            af = cells_idx.loc[("A", seq, fi, aid)]
            bf = cells_idx.loc[("B", seq, fi, bid)]

            rec = {
                "sequence": seq,
                "frame": fi,
                "split": sp,
                "gt_object_id": gid,
                "a_object_id": aid,
                "b_object_id": bid,
                "iou_A_GT": round(iou_a, 4),
                "iou_B_GT": round(iou_b, 4),
            }
            for col_k, _ in compare_6_cols:
                gv = float(gf[col_k])
                av = float(af[col_k])
                bv = float(bf[col_k])
                rec[f"gt_{col_k}"] = gv
                rec[f"abs_err_A_{col_k}"] = abs(av - gv)
                rec[f"abs_err_B_{col_k}"] = abs(bv - gv)
            common_rows.append(rec)

    df_common = ensure_sequence_str_col(pd.DataFrame(common_rows))
    df_common.to_csv(root / "control3_boundary_matched_objects.csv", index=False, encoding="utf-8")

    # B2: GT çekirdeklerinin sekans × split dağılım tablosu
    dist_rows = []
    for sp in ("train", "val", "test"):
        for sq in ("01", "02"):
            s_d = gt_dist_acc[(sp, sq)]
            dist_rows.append({"split": sp, "sequence": sq, **s_d})
    df_gt_dist = ensure_sequence_str_col(pd.DataFrame(dist_rows))
    df_gt_dist.to_csv(root / "control3_gt_distribution.csv", index=False, encoding="utf-8")

    # B2: Kontrol 3 özet tablosuna sekans ve split başına n dağılımını ekle
    c3_sum_rows = []
    scopes = [
        ("all_active_GT", df_common),
        ("train_GT_only", df_common[df_common["split"] == "train"] if len(df_common) else df_common),
        ("val_GT_only", df_common[df_common["split"] == "val"] if len(df_common) else df_common),
        ("test_GT_only", df_common[df_common["split"] == "test"] if len(df_common) else df_common),
        ("seq01_GT_only", df_common[df_common["sequence"] == "01"] if len(df_common) else df_common),
        ("seq02_GT_only", df_common[df_common["sequence"] == "02"] if len(df_common) else df_common),
    ]
    for scope_name, df_sub_c3 in scopes:
        n_s01 = int((df_sub_c3["sequence"] == "01").sum()) if len(df_sub_c3) else 0
        n_s02 = int((df_sub_c3["sequence"] == "02").sum()) if len(df_sub_c3) else 0
        n_tr = int((df_sub_c3["split"] == "train").sum()) if len(df_sub_c3) else 0
        n_va = int((df_sub_c3["split"] == "val").sum()) if len(df_sub_c3) else 0
        n_te = int((df_sub_c3["split"] == "test").sum()) if len(df_sub_c3) else 0

        for col_k, col_title in compare_6_cols:
            ea = df_sub_c3[f"abs_err_A_{col_k}"].dropna().to_numpy() if len(df_sub_c3) else np.array([])
            eb = df_sub_c3[f"abs_err_B_{col_k}"].dropna().to_numpy() if len(df_sub_c3) else np.array([])
            c3_sum_rows.append({
                "scope": scope_name,
                "feature": col_k,
                "feature_label": col_title,
                "n_common_gt_nuclei": int(len(ea)),
                "n_seq01": n_s01,
                "n_seq02": n_s02,
                "n_train": n_tr,
                "n_val": n_va,
                "n_test": n_te,
                "mean_abs_diff_A": round(float(np.mean(ea)), 4) if len(ea) else "NA",
                "median_abs_diff_A": round(float(np.median(ea)), 4) if len(ea) else "NA",
                "mean_abs_diff_B": round(float(np.mean(eb)), 4) if len(eb) else "NA",
                "median_abs_diff_B": round(float(np.median(eb)), 4) if len(eb) else "NA",
            })
    df_c3_sum = pd.DataFrame(c3_sum_rows)
    df_c3_sum.to_csv(root / "control3_boundary_summary.csv", index=False, encoding="utf-8", na_rep="NA")

    # B5: Hata Taksonomisi — yöntem × sekans × split (train, val, test) sayısal tablo (error_taxonomy_summary.csv)
    active_frames = df_inv[df_inv["split"].isin(["train", "val", "test"])].copy()
    df_seg = pd.read_csv(root / "segmentation.csv", dtype={"sequence": str}, keep_default_na=False).set_index(
        ["method", "sequence", "frame"]
    )

    per_frame_tax_rows = []
    example_cases: dict[str, tuple] = {}

    for m_code, mask_folder in (("A", "masks_a"), ("B", "masks_b")):
        for _, r in active_frames.iterrows():
            seq, fi, sp = str(r["sequence"]), int(r["frame"]), str(r["split"])
            tra = read_image_safe(frame_paths(dataset_root, seq, fi)["tra"])
            st = read_image_safe(frame_paths(dataset_root, seq, fi)["st"])
            lbl = read_image_safe(root / mask_folder / "labels" / seq / f"t{fi:03d}.tif")

            tra_ids = [int(x) for x in np.unique(tra) if x > 0]
            pr_ids = [int(x) for x in np.unique(lbl) if x > 0]
            st_ids = [int(x) for x in np.unique(st) if x > 0]

            f_merged, f_split, f_extra, f_missed, f_unmatched_pred = 0, 0, 0, 0, 0
            pred_to_tras: dict[int, list[int]] = {pid: [] for pid in pr_ids}

            for tid in tra_ids:
                p_vals = lbl[tra == tid]
                pos_p = p_vals[p_vals > 0]
                if pos_p.size == 0:
                    f_missed += 1
                    if sp in ("val", "test") and "missed" not in example_cases:
                        example_cases["missed"] = (m_code, seq, fi, tid)
                else:
                    u_p, c_p = np.unique(pos_p, return_counts=True)
                    dom_p = int(u_p[int(np.argmax(c_p))])
                    pred_to_tras[dom_p].append(tid)

            for pid, tlist in pred_to_tras.items():
                p_mask_cur = (lbl == pid)
                st_under = st[p_mask_cur]
                pos_st_u = st_under[st_under > 0]
                covered_sts = []
                if pos_st_u.size > 0:
                    u_st, c_st = np.unique(pos_st_u, return_counts=True)
                    for us_id, cs_cnt in zip(u_st, c_st):
                        st_tot = max(int(np.count_nonzero(st == int(us_id))), 1)
                        if (cs_cnt / st_tot) >= 0.30:
                            covered_sts.append(int(us_id))

                if len(tlist) >= 2 or len(covered_sts) >= 2:
                    f_merged += 1
                    if sp in ("val", "test") and "merged" not in example_cases:
                        example_cases["merged"] = (m_code, seq, fi, pid)
                elif len(tlist) == 0:
                    f_unmatched_pred += 1
                    if not np.any(st[p_mask_cur] > 0):
                        f_extra += 1
                        if sp in ("val", "test") and "extra" not in example_cases:
                            example_cases["extra"] = (m_code, seq, fi, pid)

            for sid in st_ids:
                s_mask = (st == sid)
                s_area = max(int(np.count_nonzero(s_mask)), 1)
                p_under = lbl[s_mask]
                pos_pu = p_under[p_under > 0]
                if pos_pu.size > 0:
                    up, cp = np.unique(pos_pu, return_counts=True)
                    pieces = [int(u) for u, c in zip(up, cp) if (c / s_area) >= 0.20]
                    if len(pieces) >= 2:
                        f_split += 1
                        if sp in ("val", "test") and "split" not in example_cases:
                            example_cases["split"] = (m_code, seq, fi, sid)

            seg_row = df_seg.loc[(m_code, seq, fi)]
            per_frame_tax_rows.append({
                "method": m_code,
                "split": sp,
                "sequence": seq,
                "frame": fi,
                "n_tra": len(tra_ids),
                "n_pred": len(pr_ids),
                "count_error": len(pr_ids) - len(tra_ids),
                "dice_st": float(seg_row["dice_st"]) if seg_row["dice_st"] != "NA" else np.nan,
                "merged_objects": f_merged,
                "split_nuclei": f_split,
                "extra_false_positive_objects": f_extra,
                "missed_tra_nuclei": f_missed,
                "unmatched_pred_vs_tra": f_unmatched_pred,
            })

    df_tax_frames = pd.DataFrame(per_frame_tax_rows)

    tax_sum_rows = []
    morph_str = json.dumps(sel_post.get("morph_ops", []))
    for sp in ("val", "test", "train"):
        for m_code in ("A", "B"):
            val_before = sel_post.get(f"raw_before_post_val_mae_{m_code}", "NA")
            val_after = sel_post.get(f"val_mae_{m_code}", "NA")
            for seq_filter, seq_label in ((["01"], "01"), (["02"], "02"), (["01", "02"], "Toplam")):
                sub = df_tax_frames[
                    (df_tax_frames["split"] == sp)
                    & (df_tax_frames["method"] == m_code)
                    & (df_tax_frames["sequence"].isin(seq_filter))
                ]
                errs = sub["count_error"].to_numpy(dtype=float)
                tax_sum_rows.append({
                    "method": m_code,
                    "split": sp,
                    "sequence": seq_label,
                    "n_frames": int(len(sub)),
                    "n_tra_total": int(sub["n_tra"].sum()),
                    "n_pred_total": int(sub["n_pred"].sum()),
                    "Bias_TRA": round(float(np.mean(errs)), 4),
                    "MAE_TRA": round(float(np.mean(np.abs(errs))), 4),
                    "mean_dice_ST": round(float(sub["dice_st"].mean()), 4),
                    "merged_objects": int(sub["merged_objects"].sum()),
                    "split_nuclei": int(sub["split_nuclei"].sum()),
                    "extra_false_positive_objects": int(sub["extra_false_positive_objects"].sum()),
                    "missed_tra_nuclei": int(sub["missed_tra_nuclei"].sum()),
                    "unmatched_pred_vs_tra": int(sub["unmatched_pred_vs_tra"].sum()),
                    "selected_postproc": sel_post.get("name", ""),
                    "min_area": sel_post.get("min_area", ""),
                    "morph_ops": morph_str,
                    "watershed_dmin": sel_post.get("min_distance", ""),
                    "watershed_h": sel_post.get("h_prominence", ""),
                    "val_MAE_before_post": val_before,
                    "val_MAE_after_post": val_after,
                })

    df_tax_sum = ensure_sequence_str_col(pd.DataFrame(tax_sum_rows))
    df_tax_sum.to_csv(root / "error_taxonomy_summary.csv", index=False, encoding="utf-8", na_rep="NA")

    # Val+Test toplam hata sayıları (hata galerisi başlığı için)
    error_counts = {}
    for m_code in ("A", "B"):
        vt = df_tax_frames[(df_tax_frames["method"] == m_code) & (df_tax_frames["split"].isin(["val", "test"]))]
        error_counts[m_code] = {
            "merged_objects": int(vt["merged_objects"].sum()),
            "split_nuclei": int(vt["split_nuclei"].sum()),
            "extra_false_positive_objects": int(vt["extra_false_positive_objects"].sum()),
            "missed_tra_nuclei": int(vt["missed_tra_nuclei"].sum()),
            "unmatched_pred_vs_tra": int(vt["unmatched_pred_vs_tra"].sum()),
        }

    err_summary = {
        "total_gt_annotated_objects_active": total_gt_objects,
        "unmatched_gt_objects_A_iou05": unmatched_gt_a,
        "unmatched_gt_objects_B_iou05": unmatched_gt_b,
        "common_matched_gt_objects_AB": int(len(df_common)),
        "gt_distribution_by_split_sequence": dist_rows,
        "val_test_error_taxonomy_counts": error_counts,
        "example_cases": {k: list(v) for k, v in example_cases.items()},
    }
    (root / "error_analysis_summary.json").write_text(
        json.dumps(err_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    render_error_gallery_figure(root, dataset_root, example_cases, error_counts)
    return err_summary


def render_error_gallery_figure(root: Path, dataset_root: Path, example_cases: dict, error_counts: dict) -> None:
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_preds = pd.read_csv(root / "predictions.csv", dtype={"sequence": str}, low_memory=False)
    mis_d15 = df_preds[
        (df_preds["experiment"] == "D15")
        & (df_preds["split"] == "test")
        & (df_preds["true_class"] != df_preds["predicted_class"])
    ]

    cats = [
        ("merged", "Birleşmiş (Merged) Çekirdek"),
        ("split", "Parçalanmış (Split) Çekirdek"),
        ("extra", "Fazladan Saptanan (Extra/FP)"),
        ("missed", "Kaçırılmış (Missed/FN) Çekirdek"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6), dpi=165)

    for idx_c, (ckey, ctitle) in enumerate(cats):
        ax = axes[idx_c]
        if ckey not in example_cases:
            ax.text(0.5, 0.5, f"{ctitle}\n\nVal+Test kümesinde\nGÖZLENMEDİ (0 adet)", ha="center", va="center", fontsize=9)
            ax.set_title(ctitle, fontsize=8.5, fontweight="bold")
            ax.axis("off")
            continue

        m_code, seq, fi, target_id = example_cases[ckey]
        raw_im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"])
        lbl = read_image_safe(root / ("masks_a" if m_code == "A" else "masks_b") / "labels" / seq / f"t{fi:03d}.tif")
        tra = read_image_safe(frame_paths(dataset_root, seq, fi)["tra"])
        st = read_image_safe(frame_paths(dataset_root, seq, fi)["st"])

        if ckey in ("merged", "extra"):
            ys, xs = np.where(lbl == target_id)
        elif ckey == "missed":
            ys, xs = np.where(tra == target_id)
        else:
            ys, xs = np.where(st == target_id)

        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        pad = 75
        r0, r1 = max(0, cy - pad), min(raw_im.shape[0], cy + pad)
        c0, c1 = max(0, cx - pad), min(raw_im.shape[1], cx + pad)

        crop_vis = np.power(raw_im[r0:r1, c0:c1].astype(np.float32) / 255.0, 0.5)
        rgb = np.stack([crop_vis] * 3, axis=-1)

        st_crop = (st[r0:r1, c0:c1] > 0).astype(np.uint8) * 255
        st_edge = cv2.Canny(st_crop, 50, 150) > 0
        rgb[st_edge] = [0.15, 0.85, 0.95]

        b_cnt = cv2.Canny(((lbl[r0:r1, c0:c1] > 0).astype(np.uint8)) * 255, 50, 150) > 0
        rgb[b_cnt] = [0.1, 0.95, 0.2]

        tra_sub = tra[r0:r1, c0:c1]
        for tid_v in [int(x) for x in np.unique(tra_sub) if x > 0]:
            ty, tx = np.where(tra_sub == tid_v)
            tcy, tcx = int(np.round(np.mean(ty))), int(np.round(np.mean(tx)))
            for d_arm in range(-4, 5):
                if 0 <= tcy + d_arm < rgb.shape[0] and 0 <= tcx < rgb.shape[1]:
                    rgb[tcy + d_arm, tcx] = [1.0, 0.15, 0.15]
                if 0 <= tcy < rgb.shape[0] and 0 <= tcx + d_arm < rgb.shape[1]:
                    rgb[tcy, tcx + d_arm] = [1.0, 0.15, 0.15]

        ax.imshow(rgb)
        ax.set_title(f"{ctitle}\nYöntem {m_code} | {seq}/t{fi:03d}\n(Yeşil: Tahmin, Mavi: ST, Kırmızı +: TRA)", fontsize=7.8, fontweight="bold")
        ax.axis("off")

    ax5 = axes[4]
    if len(mis_d15) > 0:
        mr = mis_d15.iloc[0]
        mc, sq, fi, oid = str(mr["method"]), str(mr["sequence"]), int(mr["frame"]), int(mr["object_id"])
        raw_im = read_image_safe(frame_paths(dataset_root, sq, fi)["raw"])
        lbl = read_image_safe(root / ("masks_a" if mc == "A" else "masks_b") / "labels" / sq / f"t{fi:03d}.tif")
        ys, xs = np.where(lbl == oid)
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        r0, r1 = max(0, cy - 65), min(raw_im.shape[0], cy + 65)
        c0, c1 = max(0, cx - 65), min(raw_im.shape[1], cx + 65)
        crop_vis = np.power(raw_im[r0:r1, c0:c1].astype(np.float32) / 255.0, 0.5)
        rgb = np.stack([crop_vis] * 3, axis=-1)
        cnt_m = cv2.Canny(((lbl[r0:r1, c0:c1] == oid).astype(np.uint8)) * 255, 50, 150) > 0
        rgb[cnt_m] = [1.0, 0.85, 0.1]
        ax5.imshow(rgb)
        ax5.set_title(
            f"Yanlış Sınıflanan (D15 Test)\n{mc} | {sq}/t{fi:03d} obj#{oid}\nGerçek={mr['true_class']}, Tahmin={mr['predicted_class']}",
            fontsize=8, fontweight="bold",
        )
    else:
        ax5.text(0.5, 0.5, "Yanlış Sınıflanan Örnek Yok", ha="center", va="center")
    ax5.axis("off")

    fig.suptitle(
        f"Aşama 8 — Hata Galerisi | Val+Test Sayıları -> A(Birleşmiş={error_counts['A']['merged_objects']}, Parçalı={error_counts['A']['split_nuclei']}, "
        f"FP={error_counts['A']['extra_false_positive_objects']}, FN={error_counts['A']['missed_tra_nuclei']}) | "
        f"B(Birleşmiş={error_counts['B']['merged_objects']}, Parçalı={error_counts['B']['split_nuclei']}, "
        f"FP={error_counts['B']['extra_false_positive_objects']}, FN={error_counts['B']['missed_tra_nuclei']})",
        fontsize=9.2, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(str(fig_dir / "stage8_error_gallery.png"), dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_stage8(project_root: str | Path | None = None, allow_pending_visual: bool = False) -> dict:
    if allow_pending_visual:
        raise ValueError(
            "A3 PROTOKOL KURALI: allow_pending_visual=False olmalıdır; visual_predictions.csv "
            "(10 satır 0/1) doldurulmadan Aşama 8 çalıştırılamaz."
        )

    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    if not (root / "LOCK.json").is_file():
        raise RuntimeError(
            "A2 KİLİT HATASI: LOCK.json bulunamadı! Test sonuçlarını içeren Aşama 8 kontrol analizleri "
            "yalnızca LOCK.json oluşturulduktan sonra çalıştırılabilir."
        )

    enable_prelock_test_ref_guard(active=False, reset=False)
    dataset_root = ensure_dataset(root)

    df_c1 = run_control1_visual_comparison(root)
    c1_acc = round(float(df_c1["user_correct"].mean()), 4)
    c1_a = round(float(df_c1["A_D12_correct"].mean()), 4)
    c1_b = round(float(df_c1["B_D12_correct"].mean()), 4)

    df_c2 = run_control2_preprocessing_d07(root, dataset_root)
    err_c3 = run_control3_boundary_and_error_gallery(root, dataset_root)

    summary = {
        "control1_user_accuracy": c1_acc,
        "control1_A_D12_accuracy_same10": c1_a,
        "control1_B_D12_accuracy_same10": c1_b,
        "control2_rows": int(len(df_c2)),
        "control3_common_gt_nuclei": err_c3["common_matched_gt_objects_AB"],
    }
    print("[AŞAMA 8 TAMAMLANDI]", summary)
    return summary


if __name__ == "__main__":
    run_stage8(allow_pending_visual=False)

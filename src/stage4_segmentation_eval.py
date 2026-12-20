"""
AŞAMA 4 — Segmentasyon Karşılaştırması (Yöntem A vs Yöntem B) — Kilit Öncesi ve Kilit Sonrası Ayrımı (A2, A3, A4, B1, B5, B9, B10)

Protokol Ayrımı:
- run_stage4_masks():
  1) Kör görsel tahmin kapısını (visual_predictions.csv, 10 satır 0/1) doğrular (A3).
  2) Kilit öncesi test referansı okuma korumasını (enable_prelock_test_ref_guard) açar (A2).
  3) U-Net çıktısını (UNet_Starter.ipynb ZIP -> unet_output/) doğrular; unet_predict_ms_per_frame
     için 15.0 varsayılanı YOKTUR (yoksa hata fırlatır, A4).
  4) Ortak son işlem parametrelerini YALNIZCA val kümesinde (32 kare) seçer, postproc_val_comparison.csv
     ve config.json içine önce/sonra MAE, çekirdek kaybı, donanım ve ayrı eğitim süresini yazar (A4, B5).
  5) 164 aktif karenin tamamı için son işlem sonrası maske ve etiket haritalarını üretir (LOCK.json varsa
     mevcut maskeleri korur ve yeniden üretmez, C3).
  6) YALNIZCA train ve val kareleri için tam kare (GT_full ve ST), TRA sayım ve kısmi GT nesne düzeyi
     (segmentation_gt_objects.csv, B1) metriklerini hesaplar; test GT/ST/TRA dosyalarını HİÇ OKUMAZ!
  7) Aşama 4 karşılaştırma görselini her sekans için GT'si olan bir val karesini otomatik seçerek
     7 panelli (Ham, GT/SEG, ST/SEG, A Öncesi, A Sonrası, B Öncesi, B Sonrası) olarak çizer (B10).
- run_stage4_test_metrics():
  1) YALNIZCA LOCK.json mevcutken çalışır (yoksa RuntimeError fırlatır, A2).
  2) Test (000–016) karelerinin GT/SEG, ST/SEG ve GT/TRA referanslarını okuyarak tam segmentation.csv,
     segmentation_summary.csv, segmentation_gt_objects.csv, segmentation_gt_objects_summary.csv ve
     group_counts.csv (B9) tablolarını tamamlar.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import time
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    save_label_tiff,
    save_mask_png,
    update_config_json,
)
from src.stage1_method_a import postprocess_and_separate
from src.stage2_blind_prep import verify_visual_predictions_gate

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def locate_and_extract_unet_bundle(root: Path) -> Path:
    """
    unet_output/ altında UNet_Starter.ipynb ZIP çıktısını açar veya doğrudan binary/,
    training.csv, config.json, best_model.pth içeren klasörü döndürür.
    """
    u_dir = root / "unet_output"
    u_dir.mkdir(parents=True, exist_ok=True)

    for cand in [u_dir, *sorted([p for p in u_dir.rglob("*") if p.is_dir()])]:
        if (cand / "binary" / "01").is_dir() and (cand / "training.csv").is_file() and (cand / "config.json").is_file():
            return cand

    zips = sorted(list(u_dir.glob("*.zip")) + list(root.glob("UNet_final_*.zip")))
    if not zips:
        raise FileNotFoundError(
            f"U-Net Colab çıktısı bulunamadı! Lütfen uyarlanmış UNet_Starter.ipynb (SON_BES='27009', PILOT=False) "
            f"ile üretilen UNet_final_{SEED}.zip dosyasını '{u_dir}' klasörüne koyunuz."
        )
    zf_path = zips[-1]
    extract_dir = u_dir / zf_path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zf_path, "r") as zf:
        zf.extractall(extract_dir)

    for cand in [extract_dir, *sorted([p for p in extract_dir.rglob("*") if p.is_dir()])]:
        if (cand / "binary" / "01").is_dir() and (cand / "training.csv").is_file() and (cand / "config.json").is_file():
            return cand
    raise RuntimeError(f"ZIP açıldı ancak binary/01, training.csv ve config.json bulunamadı: {zf_path}")


def pixel_metrics_binary(pred_bool: np.ndarray, ref_bool: np.ndarray) -> dict[str, float | int | str]:
    tp = int(np.count_nonzero(pred_bool & ref_bool))
    fp = int(np.count_nonzero(pred_bool & (~ref_bool)))
    fn = int(np.count_nonzero((~pred_bool) & ref_bool))

    denom_dice = 2 * tp + fp + fn
    denom_iou = tp + fp + fn
    denom_prec = tp + fp
    denom_rec = tp + fn

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": round(2.0 * tp / denom_dice, 6) if denom_dice > 0 else "NA",
        "iou": round(tp / denom_iou, 6) if denom_iou > 0 else "NA",
        "precision": round(tp / denom_prec, 6) if denom_prec > 0 else "NA",
        "recall": round(tp / denom_rec, 6) if denom_rec > 0 else "NA",
    }


def evaluate_gt_objects_single_frame(gt_lbl: np.ndarray, pred_lbl: np.ndarray) -> list[dict]:
    """
    B1 Kuralı — Kısmi GT İçin Nesne Düzeyi Değerlendirme:
    - GT/SEG içindeki her pozitif GT çekirdeği için tahmin etiket haritasında en yüksek IoU'lu
      eşleşen nesneyi bulur; best_iou, best_dice ve found_iou_ge_050 (IoU >= 0.5) kaydeder.
    - FP değerlendirilmez ve etiketlenmemiş (gt_lbl == 0) bölgelerdeki tahmin nesneleri ASLA
      arka plan hatası sayılmaz!
    """
    gt_ids = [int(x) for x in np.unique(gt_lbl) if x > 0]
    rows: list[dict] = []
    if not gt_ids:
        return rows

    pr_ids = [int(x) for x in np.unique(pred_lbl) if x > 0]
    pr_areas = {pid: int(np.count_nonzero(pred_lbl == pid)) for pid in pr_ids}

    for gid in gt_ids:
        g_mask = (gt_lbl == gid)
        g_area = int(np.count_nonzero(g_mask))
        under = pred_lbl[g_mask]
        pos_under = under[under > 0]

        if pos_under.size == 0:
            rows.append({
                "gt_object_id": gid,
                "gt_area_px": g_area,
                "best_pred_object_id": 0,
                "best_iou": 0.0,
                "best_dice": 0.0,
                "found_iou_ge_050": 0,
            })
            continue

        u_pids, inter_cnts = np.unique(pos_under, return_counts=True)
        best_pid = 0
        best_iou = -1.0
        best_dice = 0.0
        best_inter = -1

        for pid_raw, inter_raw in zip(u_pids, inter_cnts):
            pid = int(pid_raw)
            inter = int(inter_raw)
            p_area = pr_areas[pid]
            union = g_area + p_area - inter
            iou = float(inter / union) if union > 0 else 0.0
            dice = float(2.0 * inter / (g_area + p_area)) if (g_area + p_area) > 0 else 0.0
            if (iou > best_iou) or (iou == best_iou and inter > best_inter):
                best_iou = iou
                best_dice = dice
                best_pid = pid
                best_inter = inter

        rows.append({
            "gt_object_id": gid,
            "gt_area_px": g_area,
            "best_pred_object_id": best_pid,
            "best_iou": round(max(best_iou, 0.0), 6),
            "best_dice": round(max(best_dice, 0.0), 6),
            "found_iou_ge_050": int(best_iou >= 0.50),
        })
    return rows


def summarize_gt_objects(df_gt_obj: pd.DataFrame, df_inv_sub: pd.DataFrame, splits_included: tuple[str, ...]) -> pd.DataFrame:
    """B1 özet tablosu: sequence × split × method bazında kısmi GT nesne düzeyi duyarlılık@0.5, IoU ve Dice."""
    sum_rows = []
    for sp in splits_included:
        for m_code in ("A", "B"):
            for seq_filter, seq_label in ((["01"], "01"), (["02"], "02"), (["01", "02"], "Toplam")):
                inv_f = df_inv_sub[(df_inv_sub["split"] == sp) & (df_inv_sub["sequence"].isin(seq_filter))]
                n_gt_frames = int(inv_f["gt_exists"].sum())
                n_gt_full = int(inv_f["gt_full_coverage"].sum())

                sub = (
                    df_gt_obj[
                        (df_gt_obj["split"] == sp)
                        & (df_gt_obj["method"] == m_code)
                        & (df_gt_obj["sequence"].isin(seq_filter))
                    ]
                    if len(df_gt_obj) > 0
                    else pd.DataFrame()
                )
                n_obj = int(len(sub))
                if n_obj == 0:
                    rec_05, m_iou, m_dice, all_iou, all_dice = "NA", "NA", "NA", "NA", "NA"
                    n_found = 0
                else:
                    n_found = int(sub["found_iou_ge_050"].sum())
                    rec_05 = round(float(n_found / n_obj), 4)
                    all_iou = round(float(sub["best_iou"].mean()), 4)
                    all_dice = round(float(sub["best_dice"].mean()), 4)
                    matched_sub = sub[sub["found_iou_ge_050"] == 1]
                    m_iou = round(float(matched_sub["best_iou"].mean()), 4) if len(matched_sub) > 0 else "NA"
                    m_dice = round(float(matched_sub["best_dice"].mean()), 4) if len(matched_sub) > 0 else "NA"

                note = "Kısmi GT, nesne düzeyi (FP değerlendirilmez; eksik GT arka plan sayılmaz)."
                if sp == "test" and seq_label == "02":
                    note += " Sekans 02 test bloğunda yalnızca 1 GT/SEG dosyası (t001, kısmi kapsam) vardır."
                elif sp == "val" and seq_label == "01":
                    note += " Tam kapsamlı doğrulanmış GT yalnızca val Seq01 t031 ve t033 karelerindedir (n=2)."

                sum_rows.append({
                    "evaluation_scope": "kismi_GT_nesne_duzeyi",
                    "split": sp,
                    "method": m_code,
                    "sequence": seq_label,
                    "n_kare_GT": n_gt_frames,
                    "n_kare_GT_tam_kapsam": n_gt_full,
                    "n_GT_nesne": n_obj,
                    "n_bulunan_iou_ge_050": n_found,
                    "duyarlilik_at_050": rec_05,
                    "ort_eslesen_IoU": m_iou,
                    "ort_eslesen_Dice": m_dice,
                    "ort_tum_GT_IoU": all_iou,
                    "ort_tum_GT_Dice": all_dice,
                    "not": note,
                })
    return pd.DataFrame(sum_rows)


def summarize_frame_segmentation(df_seg: pd.DataFrame, df_inv_sub: pd.DataFrame, splits_included: tuple[str, ...]) -> pd.DataFrame:
    """Sayfa 11 Tablo 1 düzeni: Tam kare GT Dice YALNIZCA doğrulanmış tam kapsamlı karelerde (val Seq01 t031,t033; n=2)."""
    sum_rows = []
    for sp in splits_included:
        for m_code in ("A", "B"):
            for seq_filter, seq_label in ((["01"], "01"), (["02"], "02"), (["01", "02"], "Toplam")):
                sub = df_seg[(df_seg["split"] == sp) & (df_seg["method"] == m_code) & (df_seg["sequence"].isin(seq_filter))]
                inv_f = df_inv_sub[(df_inv_sub["split"] == sp) & (df_inv_sub["sequence"].isin(seq_filter))]
                if len(sub) == 0:
                    continue
                sub_gt = sub[sub["gt_full_coverage"] == 1]
                n_cnt = int(len(sub))
                n_gt_files = int(inv_f["gt_exists"].sum())
                n_gt_full = int(len(sub_gt))
                errs = sub["count_error"].to_numpy(dtype=float)

                def _mean_or_na(series_obj):
                    vals = [float(x) for x in series_obj if x != "NA" and pd.notna(x)]
                    return round(float(np.mean(vals)), 4) if vals else "NA"

                gt_note = (
                    f"Tam kapsamlı GT n={n_gt_full} (toplam GT dosyası={n_gt_files})"
                    + ("; Seq02 test'te yalnızca 1 kısmi GT dosyası (t001) vardır -> tam kare GT=NA" if (sp == "test" and seq_label in ("02", "Toplam")) else "")
                    + ("; val Seq01 tam kapsamlı GT kareleri: t031, t033 (n=2)" if (sp == "val" and seq_label in ("01", "Toplam")) else "")
                )

                sum_rows.append({
                    "split": sp,
                    "method": m_code,
                    "sequence": seq_label,
                    "n_frames_count_TRA": n_cnt,
                    "n_gt_files_total": n_gt_files,
                    "n_frames_pixel_GT_full": n_gt_full,
                    "dice_GT_full": _mean_or_na(sub_gt["dice_gt"]),
                    "iou_GT_full": _mean_or_na(sub_gt["iou_gt"]),
                    "precision_GT_full": _mean_or_na(sub_gt["precision_gt"]),
                    "recall_GT_full": _mean_or_na(sub_gt["recall_gt"]),
                    "n_frames_pixel_ST": n_cnt,
                    "dice_ST": _mean_or_na(sub["dice_st"]),
                    "iou_ST": _mean_or_na(sub["iou_st"]),
                    "MAE_TRA": round(float(np.mean(np.abs(errs))), 4),
                    "RMSE_TRA": round(float(np.sqrt(np.mean(errs ** 2))), 4),
                    "Bias_TRA": round(float(np.mean(errs)), 4),
                    "Exact_Match_TRA": round(float(np.mean(errs == 0)), 4),
                    "pre_or_infer_ms": round(float(sub["pre_or_infer_ms"].mean()), 3),
                    "post_ms": round(float(sub["post_ms"].mean()), 3),
                    "ms_per_frame": round(float(sub["ms_per_frame"].mean()), 3),
                    "ms_source": str(sub["ms_source"].iloc[0]),
                    "timing_note": "B tahmin süresi tüm karelere sabit ortalama, T4'te ölçüldü; A süresi CPU'da ölçüldü",
                    "gt_coverage_note": gt_note,
                })
    return ensure_sequence_str_col(pd.DataFrame(sum_rows))


def select_common_postproc_on_val(
    root: Path,
    dataset_root: Path,
    unet_bundle: Path,
    df_inv: pd.DataFrame,
) -> dict:
    """
    Ortak son işlem / ayrıştırma parametrelerini YALNIZCA val kümesinde (32 kare) TRA sayım MAE'sine
    ve gerçek çekirdek kaybı kontrolüne göre değerlendirir.
    PROTOKOL KURALI: İlk kuru deneme (sonuc-colab-main.ipynb) sonrasında hiçbir model/parametre/aday ızgarası
    veya seçim kuralı değiştirilmemiştir; aşağıdaki 3 aday birebir korunmuştur.
    """
    val_df = df_inv[df_inv["split"] == "val"].copy().reset_index(drop=True)
    candidates = [
        {
            "name": "post_vize_ma250_d14",
            "morph_ops": [["open", 3], ["close", 5]],
            "fill_holes": True,
            "watershed": True,
            "min_area": 250,
            "min_distance": 14,
            "h_prominence": 4.0,
            "dist_sigma": 3.0,
        },
        {
            "name": "post_ma180_d14",
            "morph_ops": [["open", 3], ["close", 5]],
            "fill_holes": True,
            "watershed": True,
            "min_area": 180,
            "min_distance": 14,
            "h_prominence": 3.5,
            "dist_sigma": 2.5,
        },
        {
            "name": "post_ma150_d12",
            "morph_ops": [["open", 3], ["close", 3]],
            "fill_holes": True,
            "watershed": True,
            "min_area": 150,
            "min_distance": 12,
            "h_prominence": 3.0,
            "dist_sigma": 2.0,
        },
    ]

    raw_errs_a, raw_errs_b = [], []
    for _, r in val_df.iterrows():
        seq, fi = str(r["sequence"]), int(r["frame"])
        tra_im_raw = read_image_safe(frame_paths(dataset_root, seq, fi)["tra"])
        n_tra = int(np.sum(np.unique(tra_im_raw) > 0))
        raw_a = read_image_safe(root / "masks_a" / "raw_binary" / seq / f"t{fi:03d}.png") > 0
        raw_b = read_image_safe(unet_bundle / "binary" / seq / f"t{fi:03d}.png") > 0
        cc_a = cv2.connectedComponents(raw_a.astype(np.uint8), connectivity=8)[0] - 1
        cc_b = cv2.connectedComponents(raw_b.astype(np.uint8), connectivity=8)[0] - 1
        raw_errs_a.append(abs(int(cc_a) - n_tra))
        raw_errs_b.append(abs(int(cc_b) - n_tra))
    raw_val_mae_a = round(float(np.mean(raw_errs_a)), 4)
    raw_val_mae_b = round(float(np.mean(raw_errs_b)), 4)

    eval_records = []
    for cand in candidates:
        errs_a, errs_b = [], []
        tra_hit_before_a, tra_hit_after_a = 0, 0
        tra_hit_before_b, tra_hit_after_b = 0, 0
        total_tra_val = 0

        for _, r in val_df.iterrows():
            seq, fi = str(r["sequence"]), int(r["frame"])
            tra_img = read_image_safe(frame_paths(dataset_root, seq, fi)["tra"])
            tra_ids = [int(x) for x in np.unique(tra_img) if x > 0]
            n_tra = len(tra_ids)
            total_tra_val += n_tra

            raw_a = read_image_safe(root / "masks_a" / "raw_binary" / seq / f"t{fi:03d}.png") > 0
            raw_b = read_image_safe(unet_bundle / "binary" / seq / f"t{fi:03d}.png") > 0

            post_a, lbl_a = postprocess_and_separate(
                raw_a, cand["morph_ops"], cand["fill_holes"], cand["watershed"],
                cand["min_area"], cand["min_distance"], cand["h_prominence"], cand["dist_sigma"],
            )
            post_b, lbl_b = postprocess_and_separate(
                raw_b, cand["morph_ops"], cand["fill_holes"], cand["watershed"],
                cand["min_area"], cand["min_distance"], cand["h_prominence"], cand["dist_sigma"],
            )

            errs_a.append(abs(int(lbl_a.max()) - n_tra))
            errs_b.append(abs(int(lbl_b.max()) - n_tra))

            for tid in tra_ids:
                tm = (tra_img == tid)
                if np.any(raw_a[tm]):
                    tra_hit_before_a += 1
                if np.any(post_a[tm]):
                    tra_hit_after_a += 1
                if np.any(raw_b[tm]):
                    tra_hit_before_b += 1
                if np.any(post_b[tm]):
                    tra_hit_after_b += 1

        mae_a = float(np.mean(errs_a))
        mae_b = float(np.mean(errs_b))
        eval_records.append({
            **cand,
            "raw_before_post_val_mae_A": raw_val_mae_a,
            "raw_before_post_val_mae_B": raw_val_mae_b,
            "val_mae_A": round(mae_a, 4),
            "val_mae_B": round(mae_b, 4),
            "val_mean_mae_AB": round(0.5 * (mae_a + mae_b), 4),
            "val_total_tra": total_tra_val,
            "tra_covered_before_A": tra_hit_before_a,
            "tra_covered_after_A": tra_hit_after_a,
            "real_nuclei_lost_by_post_A": tra_hit_before_a - tra_hit_after_a,
            "tra_covered_before_B": tra_hit_before_b,
            "tra_covered_after_B": tra_hit_after_b,
            "real_nuclei_lost_by_post_B": tra_hit_before_b - tra_hit_after_b,
        })

    pd.DataFrame(eval_records).to_csv(root / "postproc_val_comparison.csv", index=False, encoding="utf-8")
    best = sorted(eval_records, key=lambda d: (d["val_mean_mae_AB"], d["val_mae_B"], d["val_mae_A"]))[0]
    return {"selected": best, "all_val_candidates": eval_records}


def _evaluate_frame_pair_metrics(
    root: Path,
    dataset_root: Path,
    seq: str,
    fi: int,
    sp: str,
    gt_exists: int,
    gt_full: bool,
    pre_a_ms: float,
    post_a_ms: float,
    unet_infer_ms: float,
    post_b_ms: float,
    ms_source_a: str,
    ms_source_b: str,
) -> tuple[list[dict], list[dict]]:
    """Verilen tek kare için A ve B tam-kare + kısmi-GT nesne düzeyi metrik satırlarını üretir."""
    tra_img = read_image_safe(frame_paths(dataset_root, seq, fi)["tra"])
    n_tra = int(np.sum(np.unique(tra_img) > 0))
    st_bool = read_image_safe(frame_paths(dataset_root, seq, fi)["st"]) > 0
    gt_lbl = read_image_safe(frame_paths(dataset_root, seq, fi)["gt"]) if gt_exists == 1 else None
    gt_bool = (gt_lbl > 0) if (gt_full and gt_lbl is not None) else None

    post_a = read_image_safe(root / "masks_a" / "post_binary" / seq / f"t{fi:03d}.png") > 0
    lbl_a = read_image_safe(root / "masks_a" / "labels" / seq / f"t{fi:03d}.tif")
    post_b = read_image_safe(root / "masks_b" / "post_binary" / seq / f"t{fi:03d}.png") > 0
    lbl_b = read_image_safe(root / "masks_b" / "labels" / seq / f"t{fi:03d}.tif")

    frame_rows = []
    gt_obj_rows = []

    for m_code, post_bw, lbl_map, pre_ms, pst_ms, src_lbl in (
        ("A", post_a, lbl_a, pre_a_ms, post_a_ms, ms_source_a),
        ("B", post_b, lbl_b, unet_infer_ms, post_b_ms, ms_source_b),
    ):
        pred_cnt = int(lbl_map.max())
        cnt_err = pred_cnt - n_tra
        pm_gt = pixel_metrics_binary(post_bw, gt_bool) if (gt_full and gt_bool is not None) else {
            "dice": "NA", "iou": "NA", "precision": "NA", "recall": "NA"
        }
        pm_st = pixel_metrics_binary(post_bw, st_bool)

        frame_rows.append({
            "method": m_code,
            "sequence": seq,
            "frame": fi,
            "split": sp,
            "gt_exists": int(gt_exists),
            "gt_full_coverage": int(gt_full),
            "pixel_ref_gt": "GT_full" if gt_full else "NA",
            "dice_gt": pm_gt["dice"],
            "iou_gt": pm_gt["iou"],
            "precision_gt": pm_gt["precision"],
            "recall_gt": pm_gt["recall"],
            "dice_st": pm_st["dice"],
            "iou_st": pm_st["iou"],
            "precision_st": pm_st["precision"],
            "recall_st": pm_st["recall"],
            "tra_ref_count": n_tra,
            "pred_count": pred_cnt,
            "count_error": cnt_err,
            "abs_count_error": abs(cnt_err),
            "exact_count_match": int(cnt_err == 0),
            "pre_or_infer_ms": round(pre_ms, 4),
            "post_ms": round(pst_ms, 4),
            "ms_per_frame": round(pre_ms + pst_ms, 4),
            "ms_source": src_lbl,
            "timing_note": "B tahmin süresi tüm karelere sabit ortalama, T4'te ölçüldü; A süresi CPU'da ölçüldü",
        })

        if gt_lbl is not None:
            for obj_r in evaluate_gt_objects_single_frame(gt_lbl, lbl_map):
                gt_obj_rows.append({
                    "evaluation_scope": "kismi_GT_nesne_duzeyi",
                    "method": m_code,
                    "sequence": seq,
                    "frame": fi,
                    "split": sp,
                    "gt_full_coverage": int(gt_full),
                    **obj_r,
                })

    return frame_rows, gt_obj_rows


def run_stage4_masks(project_root: str | Path | None = None) -> dict:
    """
    A2 Kilit Öncesi Aşama 4:
    - Kör görsel tahmin kapısını (visual_predictions.csv) doğrular (A3).
    - Test GT/ST/TRA okuma korumasını açar; sayacın 0 kaldığını garanti eder.
    - Yalnızca val üzerinde ortak son işlem seçer, 164 karenin maskelerini üretir ve YALNIZCA
      train + val metriklerini yazar. Test sonuçları hesaplanmaz ve gösterilmez!
    """
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()

    # A3: Kör görsel tahmin kapısı (10 satır 0/1 dolu visual_predictions.csv zorunlu!)
    vis_gate = verify_visual_predictions_gate(root)

    # A2: Kilit öncesi test referansı okuma korumasını aç
    enable_prelock_test_ref_guard(active=True, reset=True)

    dataset_root = ensure_dataset(root)
    unet_bundle = locate_and_extract_unet_bundle(root)

    # C3: LOCK.json mevcutsa best_model.pth veya maskeler yeniden üretilmez!
    lock_exists = (root / "LOCK.json").is_file()
    if not lock_exists:
        shutil.copy2(unet_bundle / "training.csv", root / "training.csv")
        if (unet_bundle / "best_model.pth").is_file():
            shutil.copy2(unet_bundle / "best_model.pth", root / "best_model.pth")

    unet_cfg = json.loads((unet_bundle / "config.json").read_text(encoding="utf-8"))
    assert not bool(unet_cfg.get("pilot", False)), "HATA: U-Net çıktısı PILOT=True modunda üretilmiş! Nihai çalışma PILOT=False olmalı."
    assert int(unet_cfg.get("seed", 0)) == SEED, f"U-Net seed uyuşmazlığı: {unet_cfg.get('seed')} != {SEED}"

    # A4: 15.0 ms varsayılanı kaldırıldı — unet_predict_ms_per_frame yoksa açık hata!
    if "unet_predict_ms_per_frame" not in unet_cfg or unet_cfg["unet_predict_ms_per_frame"] is None:
        raise ValueError(
            "A4 KURALI: U-Net config.json içinde 'unet_predict_ms_per_frame' bulunamadı! "
            "Sabit 15.0 ms varsayılanı kaldırılmıştır; uyarlanmış UNet_Starter.ipynb çıktısını kullanınız."
        )
    unet_infer_ms = float(unet_cfg["unet_predict_ms_per_frame"])

    df_inv = pd.read_csv(root / "inventory.csv", dtype={"sequence": str})
    df_a_time = pd.read_csv(root / "method_a_timings.csv", dtype={"sequence": str}).set_index(["sequence", "frame"])

    cpu_host = platform.processor() or platform.machine() or platform.platform()
    unet_gpu_name = str(unet_cfg.get("gpu_name") or unet_cfg.get("device") or "unknown_device")
    ms_source_a = f"measured_cpu_pre+post({cpu_host})"
    ms_source_b = f"unet_starter_infer({unet_gpu_name})+measured_post({cpu_host})"

    if lock_exists and (root / "segmentation_val_train.csv").is_file() and (root / "postproc_timings_164.csv").is_file():
        lbl_b_existing = list((root / "masks_b" / "labels").rglob("t*.tif"))
        if len(lbl_b_existing) == 164:
            test_reads = get_test_ref_read_count()
            assert test_reads == 0
            print(f"[AŞAMA 4 MASKE — KİLİT AKTİF] LOCK.json mevcut; 164 kilitli maske korundu. Test ref okuma sayacı = {test_reads}")
            cfg_cur = json.loads((root / "config.json").read_text(encoding="utf-8"))
            return {
                "selected_postproc": cfg_cur.get("common_postprocessing_val_selection", {}).get("selected"),
                "unet_best_epoch": unet_cfg.get("best_epoch"),
                "prelock_test_ref_reads": test_reads,
                "locked_masks_reused": True,
            }

    # Val üzerinde ortak son işlem seçimi (yalnızca val kareleri okunur!)
    post_sel = select_common_postproc_on_val(root, dataset_root, unet_bundle, df_inv)
    sel_post = post_sel["selected"]

    df_active = df_inv[df_inv["split"].isin(["train", "val", "test"])].copy().reset_index(drop=True)
    assert len(df_active) == 164

    post_timing_rows = []
    seg_val_train_rows = []
    gt_obj_val_train_rows = []

    for _, r in df_active.iterrows():
        seq, fi, sp = str(r["sequence"]), int(r["frame"]), str(r["split"])

        raw_a = read_image_safe(root / "masks_a" / "raw_binary" / seq / f"t{fi:03d}.png") > 0
        t0 = time.perf_counter()
        post_a, lbl_a = postprocess_and_separate(
            raw_a, sel_post["morph_ops"], sel_post["fill_holes"], sel_post["watershed"],
            sel_post["min_area"], sel_post["min_distance"], sel_post["h_prominence"], sel_post["dist_sigma"],
        )
        post_a_ms = (time.perf_counter() - t0) * 1000.0
        save_mask_png(root / "masks_a" / "post_binary" / seq / f"t{fi:03d}.png", post_a)
        save_label_tiff(root / "masks_a" / "labels" / seq / f"t{fi:03d}.tif", lbl_a)
        pre_a_ms = float(df_a_time.loc[(seq, fi), "pre_seg_ms"])

        raw_b_path = unet_bundle / "binary" / seq / f"t{fi:03d}.png"
        assert raw_b_path.is_file(), f"Eksik U-Net maskesi: {raw_b_path}"
        raw_b = read_image_safe(raw_b_path) > 0
        save_mask_png(root / "masks_b" / "raw_binary" / seq / f"t{fi:03d}.png", raw_b)

        t0_b = time.perf_counter()
        post_b, lbl_b = postprocess_and_separate(
            raw_b, sel_post["morph_ops"], sel_post["fill_holes"], sel_post["watershed"],
            sel_post["min_area"], sel_post["min_distance"], sel_post["h_prominence"], sel_post["dist_sigma"],
        )
        post_b_ms = (time.perf_counter() - t0_b) * 1000.0
        save_mask_png(root / "masks_b" / "post_binary" / seq / f"t{fi:03d}.png", post_b)
        save_label_tiff(root / "masks_b" / "labels" / seq / f"t{fi:03d}.tif", lbl_b)

        post_timing_rows.append({
            "sequence": seq,
            "frame": fi,
            "split": sp,
            "pre_a_ms": round(pre_a_ms, 4),
            "post_a_ms": round(post_a_ms, 4),
            "unet_infer_ms": round(unet_infer_ms, 4),
            "post_b_ms": round(post_b_ms, 4),
            "ms_source_a": ms_source_a,
            "ms_source_b": ms_source_b,
        })

        # KİLİT ÖNCESİ: Yalnızca train ve val metrikleri hesaplanır; test karelerinin GT/ST/TRA dosyaları OKUNMAZ!
        if sp in ("train", "val"):
            f_rows, g_rows = _evaluate_frame_pair_metrics(
                root=root,
                dataset_root=dataset_root,
                seq=seq,
                fi=fi,
                sp=sp,
                gt_exists=int(r["gt_exists"]),
                gt_full=bool(int(r["gt_full_coverage"]) == 1),
                pre_a_ms=pre_a_ms,
                post_a_ms=post_a_ms,
                unet_infer_ms=unet_infer_ms,
                post_b_ms=post_b_ms,
                ms_source_a=ms_source_a,
                ms_source_b=ms_source_b,
            )
            seg_val_train_rows.extend(f_rows)
            gt_obj_val_train_rows.extend(g_rows)

    df_post_t = ensure_sequence_str_col(pd.DataFrame(post_timing_rows))
    df_post_t.to_csv(root / "postproc_timings_164.csv", index=False, encoding="utf-8")

    df_seg_vt = ensure_sequence_str_col(pd.DataFrame(seg_val_train_rows))
    df_seg_vt.to_csv(root / "segmentation_val_train.csv", index=False, encoding="utf-8", na_rep="NA")
    df_seg_vt.to_csv(root / "segmentation.csv", index=False, encoding="utf-8", na_rep="NA")

    df_sum_vt = ensure_sequence_str_col(summarize_frame_segmentation(df_seg_vt, df_active, splits_included=("val", "train")))
    df_sum_vt.to_csv(root / "segmentation_summary.csv", index=False, encoding="utf-8", na_rep="NA")

    df_gt_obj_vt = ensure_sequence_str_col(pd.DataFrame(gt_obj_val_train_rows))
    df_gt_obj_vt.to_csv(root / "segmentation_gt_objects_val_train.csv", index=False, encoding="utf-8", na_rep="NA")
    df_gt_obj_vt.to_csv(root / "segmentation_gt_objects.csv", index=False, encoding="utf-8", na_rep="NA")

    df_gt_sum_vt = ensure_sequence_str_col(summarize_gt_objects(df_gt_obj_vt, df_active, splits_included=("val", "train")))
    df_gt_sum_vt.to_csv(root / "segmentation_gt_objects_summary.csv", index=False, encoding="utf-8", na_rep="NA")

    df_tr_hist = pd.read_csv(root / "training.csv")
    train_epochs_run = int(len(df_tr_hist))
    train_total_sec = float(unet_cfg.get("seconds", df_tr_hist["seconds"].iloc[-1]))

    test_reads = get_test_ref_read_count()
    assert test_reads == 0, f"Kilit öncesi test referansı okuma sayacı 0 olmalı, bulunan: {test_reads}"

    method_a_upd: dict = {}
    if sel_post["name"] != "post_vize_ma250_d14":
        method_a_upd = {
            "modified_from_midterm": True,
            "applied_common_postproc": sel_post,
            "modification_justification": (
                "Aşama 4 adil karşılaştırma kuralı uyarınca Yöntem A ve B için val kümesinde en düşük ortalama "
                "TRA MAE değerini veren ortak son işlem çerçevesi seçilmiş; eski (post_vize_ma250_d14) ve yeni ayar "
                "aynı 32 val karesinde postproc_val_comparison.csv içinde karşılaştırılmıştır."
            ),
        }

    update_config_json(root, {
        "visual_predictions_sha256": vis_gate["sha256"],
        "method_b_training_record": unet_cfg,
        "method_b_training_summary_separate": {
            "epochs_completed": train_epochs_run,
            "best_epoch": int(unet_cfg["best_epoch"]),
            "total_training_seconds": round(train_total_sec, 2),
            "gpu_name": unet_gpu_name,
            "best_val_st_dice": round(float(unet_cfg.get("val_dice", df_tr_hist["val_dice"].max())), 6),
        },
        "common_postprocessing_val_selection": post_sel,
        "method_a": method_a_upd,
        "timing_and_hardware": {
            "method_a": {
                "hardware": cpu_host,
                "ms_source": ms_source_a,
                "mean_pre_or_infer_ms": round(float(df_post_t["pre_a_ms"].mean()), 4),
                "mean_post_ms": round(float(df_post_t["post_a_ms"].mean()), 4),
                "mean_ms_per_frame": round(float((df_post_t["pre_a_ms"] + df_post_t["post_a_ms"]).mean()), 4),
            },
            "method_b": {
                "inference_hardware": unet_gpu_name,
                "postproc_hardware": cpu_host,
                "ms_source": ms_source_b,
                "unet_predict_ms_per_frame": round(unet_infer_ms, 4),
                "mean_post_ms": round(float(df_post_t["post_b_ms"].mean()), 4),
                "mean_ms_per_frame": round(float((df_post_t["unet_infer_ms"] + df_post_t["post_b_ms"]).mean()), 4),
            },
        },
        "prelock_test_ref_read_counts": {"stage4_masks": test_reads},
    })

    render_stage4_figures(root, dataset_root, unet_cfg, df_inv)
    print(
        f"[AŞAMA 4 MASKE & VAL/TRAIN METRİKLERİ TAMAMLANDI] Seçilen ortak son işlem: {sel_post['name']} | "
        f"Kilit öncesi test GT/ST/TRA okuma sayacı = {test_reads}"
    )
    return {
        "selected_postproc": sel_post,
        "unet_best_epoch": unet_cfg.get("best_epoch"),
        "unet_training_seconds": train_total_sec,
        "unet_gpu_name": unet_gpu_name,
        "prelock_test_ref_reads": test_reads,
    }


def write_group_counts_table(root: Path, df_inv: pd.DataFrame) -> pd.DataFrame:
    """
    B9 Kuralı — group_counts.csv:
    yöntem × split × sekans için kare, çekirdek, GT dosyası, tam kapsamlı GT ve TRA sayıları.
    """
    df_cells = pd.read_csv(root / "cells.csv", dtype={"sequence": str}, keep_default_na=False)
    rows = []
    for m_code in ("A", "B"):
        sub_c = df_cells[df_cells["method"] == m_code]
        for sp in ("train", "val", "test"):
            for seq in ("01", "02"):
                inv_s = df_inv[(df_inv["split"] == sp) & (df_inv["sequence"] == seq)]
                c_s = sub_c[(sub_c["split"] == sp) & (sub_c["sequence"] == seq)]
                rows.append({
                    "method": m_code,
                    "split": sp,
                    "sequence": seq,
                    "class_label": SEQ_TO_CLASS[seq],
                    "n_frames": int(len(inv_s)),
                    "n_nuclei_detected": int(len(c_s)),
                    "n_gt_seg_files": int(inv_s["gt_exists"].sum()),
                    "n_gt_full_coverage_frames": int(inv_s["gt_full_coverage"].sum()),
                    "n_tra_frames": int(inv_s["tra_exists"].sum()),
                    "n_tra_total_markers": int(inv_s["tra_count"].sum()),
                })

    # Tampon karelerin dışarıda bırakıldığını doğrulayan referans satırları
    for seq in ("01", "02"):
        inv_b = df_inv[(df_inv["split"] == "buffer") & (df_inv["sequence"] == seq)]
        rows.append({
            "method": "EXCLUDED_BUFFER",
            "split": "buffer",
            "sequence": seq,
            "class_label": SEQ_TO_CLASS[seq],
            "n_frames": int(len(inv_b)),
            "n_nuclei_detected": 0,
            "n_gt_seg_files": int(inv_b["gt_exists"].sum()),
            "n_gt_full_coverage_frames": int(inv_b["gt_full_coverage"].sum()),
            "n_tra_frames": int(inv_b["tra_exists"].sum()),
            "n_tra_total_markers": int(inv_b["tra_count"].sum()),
        })

    df_gc = ensure_sequence_str_col(pd.DataFrame(rows))
    df_gc.to_csv(root / "group_counts.csv", index=False, encoding="utf-8")
    return df_gc


def run_stage4_test_metrics(project_root: str | Path | None = None) -> dict:
    """
    A2 Kilit Sonrası Aşama 4 Test Değerlendirmesi:
    - YALNIZCA LOCK.json mevcutken çalışır; yoksa RuntimeError fırlatır!
    - Test (000–016) kareleri için tam-kare ST/GT_full, TRA sayım ve kısmi GT nesne düzeyi (B1)
      metriklerini hesaplayarak val+train ile birleştirir ve group_counts.csv (B9) üretir.
    """
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    lock_path = root / "LOCK.json"
    if not lock_path.is_file():
        raise RuntimeError(
            "A2 KİLİT HATASI: LOCK.json bulunamadı! Test segmentasyon ve kısmi GT metrikleri "
            "yalnızca Aşama 7 kilitlemesi (LOCK.json) tamamlandıktan sonra hesaplanabilir."
        )

    enable_prelock_test_ref_guard(active=False, reset=False)
    dataset_root = ensure_dataset(root)

    df_inv = pd.read_csv(root / "inventory.csv", dtype={"sequence": str})
    df_active = df_inv[df_inv["split"].isin(["train", "val", "test"])].copy().reset_index(drop=True)
    df_post_t = pd.read_csv(root / "postproc_timings_164.csv", dtype={"sequence": str}).set_index(["sequence", "frame"])

    df_seg_vt = pd.read_csv(root / "segmentation_val_train.csv", dtype={"sequence": str}, keep_default_na=False)
    df_gt_vt = pd.read_csv(root / "segmentation_gt_objects_val_train.csv", dtype={"sequence": str}, keep_default_na=False)

    test_df = df_active[df_active["split"] == "test"].copy()
    seg_test_rows = []
    gt_obj_test_rows = []

    for _, r in test_df.iterrows():
        seq, fi = str(r["sequence"]), int(r["frame"])
        tr_row = df_post_t.loc[(seq, fi)]
        f_rows, g_rows = _evaluate_frame_pair_metrics(
            root=root,
            dataset_root=dataset_root,
            seq=seq,
            fi=fi,
            sp="test",
            gt_exists=int(r["gt_exists"]),
            gt_full=bool(int(r["gt_full_coverage"]) == 1),
            pre_a_ms=float(tr_row["pre_a_ms"]),
            post_a_ms=float(tr_row["post_a_ms"]),
            unet_infer_ms=float(tr_row["unet_infer_ms"]),
            post_b_ms=float(tr_row["post_b_ms"]),
            ms_source_a=str(tr_row["ms_source_a"]),
            ms_source_b=str(tr_row["ms_source_b"]),
        )
        seg_test_rows.extend(f_rows)
        gt_obj_test_rows.extend(g_rows)

    df_seg_all = pd.concat([df_seg_vt, pd.DataFrame(seg_test_rows)], ignore_index=True)
    for num_col in ("frame", "gt_exists", "gt_full_coverage", "tra_ref_count", "pred_count", "count_error", "abs_count_error", "exact_count_match"):
        df_seg_all[num_col] = pd.to_numeric(df_seg_all[num_col])
    for flt_col in ("pre_or_infer_ms", "post_ms", "ms_per_frame"):
        df_seg_all[flt_col] = pd.to_numeric(df_seg_all[flt_col])

    df_seg_all = ensure_sequence_str_col(df_seg_all)
    df_seg_all.to_csv(root / "segmentation.csv", index=False, encoding="utf-8", na_rep="NA")

    df_sum_all = ensure_sequence_str_col(summarize_frame_segmentation(df_seg_all, df_active, splits_included=("val", "test", "train")))
    df_sum_all.to_csv(root / "segmentation_summary.csv", index=False, encoding="utf-8", na_rep="NA")

    df_gt_all = pd.concat([df_gt_vt, pd.DataFrame(gt_obj_test_rows)], ignore_index=True)
    for c_num in ("frame", "gt_full_coverage", "gt_object_id", "gt_area_px", "best_pred_object_id", "found_iou_ge_050"):
        df_gt_all[c_num] = pd.to_numeric(df_gt_all[c_num])
    for c_flt in ("best_iou", "best_dice"):
        df_gt_all[c_flt] = pd.to_numeric(df_gt_all[c_flt])
    df_gt_all = ensure_sequence_str_col(df_gt_all)
    df_gt_all.to_csv(root / "segmentation_gt_objects.csv", index=False, encoding="utf-8", na_rep="NA")

    df_gt_sum_all = ensure_sequence_str_col(summarize_gt_objects(df_gt_all, df_active, splits_included=("val", "test", "train")))
    df_gt_sum_all.to_csv(root / "segmentation_gt_objects_summary.csv", index=False, encoding="utf-8", na_rep="NA")

    if (root / "cells.csv").is_file():
        write_group_counts_table(root, df_inv)

    print("[AŞAMA 4 KİLİT SONRASI TEST METRİKLERİ TAMAMLANDI] segmentation.csv, segmentation_gt_objects.csv ve group_counts.csv güncellendi.")
    return {"n_seg_rows": int(len(df_seg_all)), "n_gt_object_rows": int(len(df_gt_all))}


def render_stage4_figures(root: Path, dataset_root: Path, unet_cfg: dict, df_inv: pd.DataFrame) -> None:
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) U-Net eğitim ve doğrulama eğrileri
    df_tr = pd.read_csv(root / "training.csv")
    best_ep = int(unet_cfg.get("best_epoch", df_tr.loc[df_tr["val_dice"].idxmax(), "epoch"]))
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), dpi=170)
    axes[0].plot(df_tr["epoch"], df_tr["train_loss"], "-o", ms=4, lw=1.8, color="#1D4ED8", label="Eğitim Kaybı")
    axes[0].plot(df_tr["epoch"], df_tr["val_loss"], "--s", ms=4, lw=1.8, color="#DC2626", label="Doğrulama Kaybı (ST)")
    axes[0].axvline(best_ep, color="#374151", ls=":", lw=1.5, label=f"Seçilen Epoch ({best_ep})")
    axes[0].set_title("U-Net BCE + Yumuşak Dice Kaybı", fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Kayıp")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].plot(df_tr["epoch"], df_tr["train_dice"], "-o", ms=4, lw=1.8, color="#1D4ED8", label="Eğitim Dice")
    axes[1].plot(df_tr["epoch"], df_tr["val_dice"], "--s", ms=4, lw=1.8, color="#059669", label="Doğrulama Kare Ort. Dice (ST)")
    axes[1].axvline(best_ep, color="#374151", ls=":", lw=1.5, label=f"En İyi Epoch ({best_ep})")
    axes[1].set_title("U-Net Eğitim ve Doğrulama (ST) Dice Eğrisi", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(fig_dir / "stage3_unet_training_curves.png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2) B10: Sabit kodlu kare yerine her sekans için GT/SEG dosyası bulunan bir val karesini otomatik seç;
    #    7 panel çiz: Ham, GT/SEG, ST/SEG, A Öncesi, A Sonrası, B Öncesi, B Sonrası (aynı ölçekte).
    rng_c = np.random.default_rng(SEED)
    pal = rng_c.integers(70, 255, size=(512, 3), dtype=np.uint8)
    pal[0] = [0, 0, 0]

    sample_pairs: list[tuple[str, int, int]] = []
    for seq in ("01", "02"):
        val_gt_sub = df_inv[(df_inv["sequence"] == seq) & (df_inv["split"] == "val") & (df_inv["gt_exists"] == 1)].copy()
        assert len(val_gt_sub) > 0, f"Sekans {seq} val kümesinde GT/SEG bulunan kare yok!"
        val_gt_sub = val_gt_sub.sort_values(
            by=["gt_full_coverage", "gt_label_count", "frame"],
            ascending=[False, False, True],
        )
        chosen_row = val_gt_sub.iloc[0]
        sample_pairs.append((seq, int(chosen_row["frame"]), int(chosen_row["gt_full_coverage"])))

    fig2, axes2 = plt.subplots(2, 7, figsize=(20.5, 7.2), dpi=165)
    for r_i, (seq, fi, is_full_gt) in enumerate(sample_pairs):
        raw_im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"])
        vis_raw = np.power(raw_im.astype(np.float32) / 255.0, 0.5)
        gt_im = read_image_safe(frame_paths(dataset_root, seq, fi)["gt"])
        st_im = read_image_safe(frame_paths(dataset_root, seq, fi)["st"])
        tra_im = read_image_safe(frame_paths(dataset_root, seq, fi)["tra"])
        n_tra = int(np.sum(np.unique(tra_im) > 0))
        n_gt_lbl = int(np.sum(np.unique(gt_im) > 0))
        gt_tag = "Tam GT" if is_full_gt == 1 else "Kısmi GT"

        a_pre = read_image_safe(root / "masks_a" / "raw_binary" / seq / f"t{fi:03d}.png") > 0
        a_lbl = read_image_safe(root / "masks_a" / "labels" / seq / f"t{fi:03d}.tif")
        b_pre = read_image_safe(root / "masks_b" / "raw_binary" / seq / f"t{fi:03d}.png") > 0
        b_lbl = read_image_safe(root / "masks_b" / "labels" / seq / f"t{fi:03d}.tif")

        panels = [
            (vis_raw, f"Sekans {seq}/t{fi:03d} (val)\nHam (γ=0.5, TRA={n_tra})", "gray"),
            (pal[np.clip(gt_im, 0, len(pal) - 1)], f"Referans GT/SEG\n({gt_tag}: {n_gt_lbl}/{n_tra})", None),
            (pal[np.clip(st_im, 0, len(pal) - 1)], f"Referans ST/SEG\n(Etiket={int(np.sum(np.unique(st_im)>0))})", None),
            (a_pre, "Yöntem A\nSon İşlem Öncesi", "gray"),
            (pal[np.clip(a_lbl, 0, len(pal) - 1)], f"Yöntem A Sonrası\n(Sayım={int(a_lbl.max())})", None),
            (b_pre, "Yöntem B (U-Net)\nSon İşlem Öncesi", "gray"),
            (pal[np.clip(b_lbl, 0, len(pal) - 1)], f"Yöntem B Sonrası\n(Sayım={int(b_lbl.max())})", None),
        ]
        for c_j, (arr, ttl, cm) in enumerate(panels):
            axes2[r_i, c_j].imshow(arr, cmap=cm) if cm else axes2[r_i, c_j].imshow(arr)
            axes2[r_i, c_j].set_title(ttl, fontsize=8.3, fontweight="bold", pad=5)
            axes2[r_i, c_j].axis("off")
    fig2.suptitle("Aşama 4 — Otomatik Seçilen GT'li Doğrulama Karelerinde Ham, GT/SEG, ST/SEG ve Öncesi/Sonrası Maskeler", fontsize=11.5, fontweight="bold", y=0.99)
    fig2.subplots_adjust(hspace=0.26, wspace=0.05, top=0.89, bottom=0.02)
    fig2.savefig(str(fig_dir / "stage4_ab_pre_post_comparison.png"), dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig2)


if __name__ == "__main__":
    run_stage4_masks()

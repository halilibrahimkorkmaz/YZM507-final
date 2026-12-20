"""
AŞAMA 0 — Veri Envanteri, Ortak Zaman Bölünmesi (split.csv), GT/SEG Tam Kapsam Doğrulaması,
TRA İz Kesişimi ve Vize Kareleriyle Örtüşme / Sızıntı Denetimi.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import (
    MIDTERM_FRAMES,
    SEED,
    SEQ_TO_CLASS,
    SON_BES,
    STUDENT_NAME,
    STUDENT_NO,
    assign_split,
    ensure_dataset,
    frame_paths,
    read_image_safe,
)


def verify_gt_seg_full_coverage(gt_mask: np.ndarray, tra_mask: np.ndarray) -> dict:
    """
    Yönerge Aşama 0 Kuralı:
    Bir GT/SEG karesini 'tam kapsamlı' say ancak şu koşulla:
      (1) aynı karedeki TRA benzersiz pozitif kimlik sayısı == GT/SEG pozitif etiket sayısı VE
      (2) her TRA işareti bir GT/SEG etiketinin içinde.
    Hem 'her TRA kimliğinin piksellerinin tamamı tek bir pozitif GT etiketi içinde' (strict)
    hem de 'her TRA kimliğinin pozitif bir GT etiketiyle örtüşmesi ve bire bir eşleşmesi' ayrı ayrı kontrol edilir.
    """
    gt_ids = [int(x) for x in np.unique(gt_mask) if x > 0]
    tra_ids = [int(x) for x in np.unique(tra_mask) if x > 0]
    n_gt = len(gt_ids)
    n_tra = len(tra_ids)

    all_tra_touch_gt = True
    all_tra_centroid_inside_gt = True
    all_tra_strictly_inside_gt = True
    mapped_gt_labels: set[int] = set()
    unmatched_tra_ids: list[int] = []
    partial_outside_tra_ids: list[int] = []

    for tid in tra_ids:
        t_pix = (tra_mask == tid)
        ys_t, xs_t = np.where(t_pix)
        cy_t, cx_t = int(np.round(np.mean(ys_t))), int(np.round(np.mean(xs_t)))
        if int(gt_mask[cy_t, cx_t]) <= 0:
            all_tra_centroid_inside_gt = False
        gt_vals_under_tra = gt_mask[t_pix]
        pos_vals = gt_vals_under_tra[gt_vals_under_tra > 0]
        if pos_vals.size == 0:
            all_tra_touch_gt = False
            all_tra_centroid_inside_gt = False
            all_tra_strictly_inside_gt = False
            unmatched_tra_ids.append(tid)
        else:
            # En çok örtüşen pozitif GT etiketini kaydet
            vals, cnts = np.unique(pos_vals, return_counts=True)
            dom_gt = int(vals[int(np.argmax(cnts))])
            mapped_gt_labels.add(dom_gt)
            if np.any(gt_vals_under_tra == 0) or len(vals) > 1:
                all_tra_strictly_inside_gt = False
                partial_outside_tra_ids.append(tid)

    # Kural: n_tra == n_gt VE her TRA işaretinin merkezi/baskın bölgesi benzersiz bir GT/SEG etiketinin içinde
    bijective_inside = (
        (n_gt > 0)
        and (n_tra == n_gt)
        and all_tra_touch_gt
        and all_tra_centroid_inside_gt
        and (len(mapped_gt_labels) == n_gt)
    )
    strict_pixel_inside = bijective_inside and all_tra_strictly_inside_gt

    return {
        "n_gt_labels": n_gt,
        "n_tra_ids": n_tra,
        "count_equal": (n_tra == n_gt),
        "all_tra_touch_gt": all_tra_touch_gt,
        "all_tra_centroid_inside_gt": all_tra_centroid_inside_gt,
        "bijective_1to1_gt": (len(mapped_gt_labels) == n_gt),
        "all_tra_strictly_inside_gt_pixels": all_tra_strictly_inside_gt,
        "gt_full_coverage": bool(bijective_inside),
        "gt_full_coverage_strict_pixel": bool(strict_pixel_inside),
        "unmatched_tra_ids": unmatched_tra_ids,
        "partial_outside_tra_ids": partial_outside_tra_ids,
    }


def run_stage0(project_root: str | Path | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    dataset_root = ensure_dataset(root)

    inv_rows: list[dict] = []
    split_rows: list[dict] = []
    tra_ids_by_seq_split: dict[str, dict[str, set[int]]] = {
        "01": {"train": set(), "val": set(), "test": set(), "buffer": set()},
        "02": {"train": set(), "val": set(), "test": set(), "buffer": set()},
    }

    for seq in ("01", "02"):
        raw_files = sorted((dataset_root / seq).glob("t*.tif"))
        assert len(raw_files) == 92, f"Sekans {seq} içinde 92 kare bekleniyordu, bulunan: {len(raw_files)}"

        for frame_idx in range(92):
            paths = frame_paths(dataset_root, seq, frame_idx)
            assert paths["raw"].is_file(), f"Eksik ham görüntü: {paths['raw']}"
            sp = assign_split(frame_idx)

            raw_img = read_image_safe(paths["raw"])
            has_gt = int(paths["gt"].is_file())
            has_st = int(paths["st"].is_file())
            has_tra = int(paths["tra"].is_file())
            assert has_st == 1 and has_tra == 1, f"Eksik ST veya TRA: {seq} t{frame_idx:03d}"

            tra_img = read_image_safe(paths["tra"])
            tra_unique = [int(x) for x in np.unique(tra_img) if x > 0]
            tra_ids_by_seq_split[seq][sp].update(tra_unique)

            st_img = read_image_safe(paths["st"])
            st_unique_n = int(np.sum(np.unique(st_img) > 0))

            cov_info = {
                "n_gt_labels": 0,
                "count_equal": False,
                "all_tra_touch_gt": False,
                "all_tra_strictly_inside_gt_pixels": False,
                "gt_full_coverage": False,
                "gt_full_coverage_strict_pixel": False,
                "unmatched_tra_ids": [],
                "partial_outside_tra_ids": [],
            }
            gt_dtype = ""
            if has_gt:
                gt_img = read_image_safe(paths["gt"])
                assert gt_img.shape == raw_img.shape, "GT boyutu ham görüntüyle uyuşmuyor!"
                gt_dtype = str(gt_img.dtype)
                cov_info = verify_gt_seg_full_coverage(gt_img, tra_img)

            # Not: Aşama 2 kör görsel tahmin öncesinde val/test yoğunluk özetlerini ekrana basmayacağız,
            # ancak envanter dosyası (inventory.csv) yönerge gereği tüm karelerin teknik envanterini tutar.
            inv_rows.append({
                "sequence": seq,
                "class_label": SEQ_TO_CLASS[seq],
                "frame": frame_idx,
                "split": sp,
                "height": int(raw_img.shape[0]),
                "width": int(raw_img.shape[1]),
                "raw_dtype": str(raw_img.dtype),
                "raw_min": int(raw_img.min()),
                "raw_max": int(raw_img.max()),
                "gt_exists": has_gt,
                "st_exists": has_st,
                "tra_exists": has_tra,
                "gt_dtype": gt_dtype,
                "st_dtype": str(st_img.dtype),
                "tra_dtype": str(tra_img.dtype),
                "tra_count": len(tra_unique),
                "st_label_count": st_unique_n,
                "gt_label_count": cov_info["n_gt_labels"],
                "gt_tra_count_equal": int(cov_info["count_equal"]) if has_gt else 0,
                "gt_all_tra_inside": int(cov_info["all_tra_touch_gt"]) if has_gt else 0,
                "gt_all_tra_strict_pixel_inside": int(cov_info["all_tra_strictly_inside_gt_pixels"]) if has_gt else 0,
                "gt_full_coverage": int(cov_info["gt_full_coverage"]) if has_gt else 0,
            })

            split_rows.append({
                "sequence": seq,
                "frame": frame_idx,
                "split": sp,
                "gt": has_gt,
                "tra": has_tra,
                "st": has_st,
            })

    df_inv = pd.DataFrame(inv_rows)
    df_split = pd.DataFrame(split_rows)

    # split.csv ve inventory.csv yazımı (sequence metin '01','02' olarak korunur)
    inv_csv = root / "inventory.csv"
    split_csv = root / "split.csv"
    df_inv.to_csv(inv_csv, index=False, encoding="utf-8")
    df_split.to_csv(split_csv, index=False, encoding="utf-8")

    # Sayım doğrulamaları (assert)
    split_counts = df_split["split"].value_counts().to_dict()
    assert split_counts == {"train": 98, "val": 32, "test": 34, "buffer": 20}, f"Beklenmeyen split dağılımı: {split_counts}"

    # Yönerge Aşama 0 GT/SEG test sayısı kontrolü: testte 01'de 11, 02'de yalnız 1 GT/SEG dosyası olmalı
    gt_test_01 = int(df_inv[(df_inv["sequence"] == "01") & (df_inv["split"] == "test")]["gt_exists"].sum())
    gt_test_02 = int(df_inv[(df_inv["sequence"] == "02") & (df_inv["split"] == "test")]["gt_exists"].sum())
    assert gt_test_01 == 11 and gt_test_02 == 1, f"Test GT/SEG sayıları beklenenden farklı: 01={gt_test_01}, 02={gt_test_02}"

    # Okuma geri-doğrulaması: sequence kolonu metin ('01','02') olarak okunabilmeli
    df_split_check = pd.read_csv(split_csv, dtype={"sequence": str})
    assert set(df_split_check["sequence"].unique()) == {"01", "02"}

    # TRA İz Kesişimi Analizi (sekans içinde bloklar arası)
    tra_overlap_report: dict[str, dict] = {}
    for seq in ("01", "02"):
        s_tr = tra_ids_by_seq_split[seq]["train"]
        s_va = tra_ids_by_seq_split[seq]["val"]
        s_te = tra_ids_by_seq_split[seq]["test"]
        tra_overlap_report[seq] = {
            "n_unique_tra_train": len(s_tr),
            "n_unique_tra_val": len(s_va),
            "n_unique_tra_test": len(s_te),
            "train_val_intersection_count": len(s_tr & s_va),
            "train_val_shared_ids": sorted(s_tr & s_va),
            "val_test_intersection_count": len(s_va & s_te),
            "val_test_shared_ids": sorted(s_va & s_te),
            "train_test_intersection_count": len(s_tr & s_te),
            "train_test_shared_ids": sorted(s_tr & s_te),
            "pct_test_tracks_seen_in_train": round(100.0 * len(s_tr & s_te) / max(len(s_te), 1), 2),
            "pct_val_tracks_seen_in_train": round(100.0 * len(s_tr & s_va) / max(len(s_va), 1), 2),
        }

    # Vize Kareleriyle Örtüşme ve Sızıntı Denetimi
    midterm_overlap: dict[str, dict] = {}
    for seq, groups in MIDTERM_FRAMES.items():
        midterm_overlap[seq] = {}
        for m_group, f_list in groups.items():
            by_new_split: dict[str, list[int]] = {"train": [], "val": [], "test": [], "buffer": []}
            for f_i in f_list:
                by_new_split[assign_split(f_i)].append(f_i)
            midterm_overlap[seq][m_group] = by_new_split

    # GT/SEG kapsam özeti (blok x sekans bazında mevcut GT dosyası vs tam kapsamlı GT dosyası)
    gt_coverage_summary = []
    for seq in ("01", "02"):
        for sp in ("train", "val", "test", "buffer"):
            sub = df_inv[(df_inv["sequence"] == seq) & (df_inv["split"] == sp)]
            sub_gt = sub[sub["gt_exists"] == 1]
            gt_coverage_summary.append({
                "sequence": seq,
                "split": sp,
                "n_frames": int(len(sub)),
                "n_gt_files": int(len(sub_gt)),
                "gt_frames": sub_gt["frame"].astype(int).tolist(),
                "n_gt_full_coverage": int(sub_gt["gt_full_coverage"].sum()),
                "full_coverage_frames": sub_gt[sub_gt["gt_full_coverage"] == 1]["frame"].astype(int).tolist(),
                "partial_gt_frames": sub_gt[sub_gt["gt_full_coverage"] == 0]["frame"].astype(int).tolist(),
                "n_gt_strict_pixel_inside": int(sub_gt["gt_all_tra_strict_pixel_inside"].sum()),
            })

    # Ortak train yoğunluk aralığı (Aşama 5 ve U-Net normalizasyonu için YALNIZCA train'den!)
    sub_train = df_inv[df_inv["split"] == "train"]
    train_common_lo = int(sub_train["raw_min"].min())
    train_common_hi = int(sub_train["raw_max"].max())

    stage0_report = {
        "student_name": STUDENT_NAME,
        "student_no": STUDENT_NO,
        "son_bes": SON_BES,
        "seed": SEED,
        "split_counts": split_counts,
        "train_common_intensity_range": {"lo": train_common_lo, "hi": train_common_hi},
        "sequence_technical_summary": {
            seq: {
                "total_frames": 92,
                "shape": [
                    int(df_inv[df_inv["sequence"] == seq]["height"].iloc[0]),
                    int(df_inv[df_inv["sequence"] == seq]["width"].iloc[0]),
                ],
                "raw_dtype": str(df_inv[df_inv["sequence"] == seq]["raw_dtype"].iloc[0]),
                "gt_files_total": int(df_inv[df_inv["sequence"] == seq]["gt_exists"].sum()),
                "gt_full_coverage_total": int(df_inv[df_inv["sequence"] == seq]["gt_full_coverage"].sum()),
                "st_files_total": int(df_inv[df_inv["sequence"] == seq]["st_exists"].sum()),
                "tra_files_total": int(df_inv[df_inv["sequence"] == seq]["tra_exists"].sum()),
            }
            for seq in ("01", "02")
        },
        "gt_coverage_by_split": gt_coverage_summary,
        "tra_track_overlap": tra_overlap_report,
        "midterm_frame_overlap": midterm_overlap,
    }

    (root / "stage0_summary.json").write_text(
        json.dumps(stage0_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[AŞAMA 0 TAMAMLANDI]")
    print("  split dağılımı:", split_counts)
    print(f"  Yalnızca train ortak yoğunluk aralığı: [{train_common_lo}, {train_common_hi}]")
    print("  GT/SEG kapsam özeti:")
    for row in gt_coverage_summary:
        if row["split"] != "buffer":
            print(
                f"    Seq {row['sequence']} | {row['split']:5s} | kare={row['n_frames']:2d} | "
                f"GT dosyası={row['n_gt_files']:2d} | Tam kapsamlı GT={row['n_gt_full_coverage']:2d} | "
                f"Kısmi GT kareleri={row['partial_gt_frames']}"
            )
    print("  TRA iz kesişimleri (sekans içi):")
    for seq, rep in tra_overlap_report.items():
        print(
            f"    Seq {seq}: train={rep['n_unique_tra_train']}, val={rep['n_unique_tra_val']}, test={rep['n_unique_tra_test']} | "
            f"train∩val={rep['train_val_intersection_count']}, val∩test={rep['val_test_intersection_count']}, "
            f"train∩test={rep['train_test_intersection_count']} (%{rep['pct_test_tracks_seen_in_train']})"
        )
    print("  Vize kareleriyle örtüşme:", json.dumps(midterm_overlap, ensure_ascii=False))
    return stage0_report


if __name__ == "__main__":
    run_stage0()

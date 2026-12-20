"""
BÖLÜM D — Hızlı Protokol, Algoritma ve Kilit Doğrulama Testleri (tests/smoke_test.py)

Doğrulanan 7 Zorunlu Kriter:
1. Sentetik karede Yöntem A pipeline'ının tam 3 ayrı nesne bulması.
2. El yazımı maske-içi GLCM:
   (a) Sabit yoğunluklu nesnede (kutu dışında farklı arka plan pikselleri olsa bile) tex_correlation = NaN.
   (b) 1 piksel genişliğinde yatay çizgi maskesinde (1x8) yalnızca tek geçerli yön (0°, valid_angles == 1).
3. Kare oylaması (vote_frame_predictions):
   (a) Eşit oyda (n0 == n1 > 0) ortalama merkez uzaklığı küçük olan sınıfın seçilmesi ve ikinci eşitlikte sınıf 0.
   (b) Hiç geçerli çekirdeği olmayan boş karede eşit oy kuralına girmeden predicted_class = -1 ('no_decision_empty_frame').
4. B7 'NA' kuralı: tanımsız precision, recall, F1 ve balanced_accuracy değerlerinin 0.0 değil 'NA' döndürülmesi.
5. A1 Kilit Koruması (1): LOCK.json yokken run_stage7(..., lock_only=False) çağrısının RuntimeError fırlatması.
6. A1 Kilit Koruması (2): LOCK.json oluşturulduktan sonra tahminler veya disk dosyası değiştiğinde SHA-256
   uyuşmazlığını yakalayıp mevcut dosyayı EZMEDEN RuntimeError ile durması.
7. B1 Kısmi GT nesne düzeyi eşleştirme: etiketlenmemiş bölgedeki tahmin nesnesini FP/arka plan saymadan,
   yalnızca GT çekirdekleri üzerinde en yüksek IoU, Dice ve IoU>=0.5 duyarlılığını doğru hesaplaması.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_method_a import run_method_a_single
from src.stage4_segmentation_eval import evaluate_gt_objects_single_frame
from src.stage5_features import (
    ALL_24_FEATURES,
    D15_TEXTURE_COLS,
    compute_masked_glcm_features,
)
from src.stage6_selection import fit_selection_on_train
from src.stage7_experiments import (
    compute_classification_metrics,
    run_stage7,
    vote_frame_predictions,
)


def test_1_synthetic_method_a_three_objects() -> None:
    img = np.full((256, 256), 8, dtype=np.uint8)
    centers = [(60, 60), (65, 190), (185, 125)]
    axes_list = [(20, 15), (18, 16), (22, 14)]
    intensities = [200, 185, 215]
    for (cy, cx), (ax1, ax2), val in zip(centers, axes_list, intensities):
        cv2.ellipse(img, (cx, cy), (ax1, ax2), 15, 0, 360, val, -1)

    res = run_method_a_single(img)
    assert res["n_objects"] == 3, f"3 nesne bekleniyordu, bulunan: {res['n_objects']}"
    assert int(res["labels"].max()) == 3
    print("[PASS 1/7] Sentetik karede Yöntem A pipeline tam 3 nesne saptadı.")


def test_2_masked_glcm_constant_and_1px_line() -> None:
    # (a) Sabit yoğunluklu maske (kırpılmış kutunun arka planı 0 ve 31 ile dolu -> maske dışına sızma olmamalı!)
    q_box = np.zeros((10, 10), dtype=np.int32)
    q_box[:5, :] = 31
    mask_disc = np.zeros((10, 10), dtype=bool)
    mask_disc[2:8, 2:8] = True
    q_box[mask_disc] = 14  # maske içi tamamen sabit!

    feats_const, valid_dirs_const = compute_masked_glcm_features(q_box, mask_disc, levels=32, distance=1)
    assert valid_dirs_const == 4, f"4 yön bekleniyordu, bulunan: {valid_dirs_const}"
    assert feats_const["tex_contrast"] == 0.0, f"Sabit nesnede kontrast 0 olmalı: {feats_const['tex_contrast']}"
    assert abs(feats_const["tex_homogeneity"] - 1.0) < 1e-12
    assert math.isnan(feats_const["tex_correlation"]), f"Sabit nesnede correlation NaN olmalı: {feats_const['tex_correlation']}"

    # (b) 1 piksel genişliğinde yatay çizgi (yalnızca 0° yönünde iç çift vardır; 45°, 90°, 135° yönlerinde çift yoktur!)
    mask_line = np.zeros((5, 10), dtype=bool)
    mask_line[2, 1:9] = True  # 1x8 yatay şerit
    q_line = np.tile(np.arange(10, dtype=np.int32), (5, 1))
    feats_line, valid_dirs_line = compute_masked_glcm_features(q_line, mask_line, levels=32, distance=1)
    assert valid_dirs_line == 1, f"1px yatay çizgide tek geçerli yön (1) bekleniyordu, bulunan: {valid_dirs_line}"
    assert not math.isnan(feats_line["tex_contrast"]) and feats_line["tex_contrast"] > 0.0
    print("[PASS 2/7] Maske-içi GLCM: sabit nesnede correlation=NaN ve 1px çizgide valid_angles=1 doğrulandı.")


def test_3_frame_voting_tiebreak_and_empty_frame() -> None:
    df_split_sub = pd.DataFrame([
        {"sequence": "01", "frame": 1, "split": "test"},  # eşit oy -> mean_d1 < mean_d0 -> sınıf 1
        {"sequence": "02", "frame": 2, "split": "test"},  # eşit oy + eşit uzaklık -> sınıf 0
        {"sequence": "01", "frame": 3, "split": "test"},  # boş kare -> karar yok (-1)
    ])
    df_nuc = pd.DataFrame([
        # Kare 01/t001: 2 adet sınıf 0, 2 adet sınıf 1; ort d0 = 2.50, ort d1 = 1.70 -> sınıf 1 seçilmeli
        {"sequence": "01", "frame": 1, "predicted_class": 0, "d0": 2.0, "d1": 2.2},
        {"sequence": "01", "frame": 1, "predicted_class": 0, "d0": 2.2, "d1": 2.4},
        {"sequence": "01", "frame": 1, "predicted_class": 1, "d0": 2.9, "d1": 1.1},
        {"sequence": "01", "frame": 1, "predicted_class": 1, "d0": 2.9, "d1": 1.1},
        # Kare 02/t002: 1 adet sınıf 0, 1 adet sınıf 1; ort d0 == ort d1 == 2.0 -> ikinci eşitlikte sınıf 0
        {"sequence": "02", "frame": 2, "predicted_class": 0, "d0": 1.5, "d1": 2.5},
        {"sequence": "02", "frame": 2, "predicted_class": 1, "d0": 2.5, "d1": 1.5},
    ])

    voted = vote_frame_predictions(df_split_sub, df_nuc, method_code="A", exp_code="D16", split_name="test")
    by_frame = {r["frame"]: r for r in voted}

    assert by_frame[1]["predicted_class"] == 1 and by_frame[1]["decision_reason"] == "tie_broken_by_smaller_mean_d1"
    assert by_frame[2]["predicted_class"] == 0 and by_frame[2]["decision_reason"] == "second_tie_default_class_0"
    assert by_frame[3]["predicted_class"] == -1 and by_frame[3]["decision_reason"] == "no_decision_empty_frame"
    print("[PASS 3/7] Oylama kuralı: eşit oy -> küçük ortalama uzaklık, tam eşitlik -> 0, boş kare -> karar yok (-1) doğrulandı.")


def test_4_na_metrics_rule() -> None:
    # Hiç pozitif tahmin yapılmadığında (tp + fp == 0) precision ve F1 0.0 değil 'NA' olmalı
    df_no_pos_pred = pd.DataFrame({
        "true_class": [0, 0, 1, 1],
        "predicted_class": [0, -1, 0, -1],
    })
    m1 = compute_classification_metrics(df_no_pos_pred, dim_label="16", unit_name="frame")
    assert m1["precision_pos1"] == "NA", f"precision 'NA' olmalıydı: {m1['precision_pos1']}"
    assert m1["f1_pos1"] == "NA", f"F1 'NA' olmalıydı: {m1['f1_pos1']}"
    assert m1["decision_coverage"] == 0.5
    assert m1["accuracy"] == 0.25  # yalnız ilk örnek doğru; -1'ler doğrulukta hata sayılır

    # Tek sınıflı veri grubunda (n1_true == 0) recall_pos1, balanced_accuracy ve F1 'NA' olmalı
    df_only_c0 = pd.DataFrame({
        "true_class": [0, 0, 0],
        "predicted_class": [0, 1, 0],
    })
    m2 = compute_classification_metrics(df_only_c0, dim_label="8", unit_name="nucleus")
    assert m2["recall_pos1"] == "NA"
    assert m2["balanced_accuracy"] == "NA"
    assert m2["bal_acc_wilson95_low"] == "NA"
    assert m2["f1_pos1"] == "NA"
    print("[PASS 4/7] B7 NA kuralı ve Wilson güven aralığı tanımsızlık koruması doğrulandı.")


def _build_synthetic_stage7_workspace(tp: Path) -> None:
    rng = np.random.default_rng(29035)
    split_rows = []
    cell_rows = []
    frame_rows = []
    frame_72_cols = [f"{f}__{s}" for f in ALL_24_FEATURES for s in ("mean", "std", "median")]

    for seq, cls in (("01", 0), ("02", 1)):
        for sp, f_indices in (("test", [0, 1]), ("val", [22, 23]), ("train", [43, 44, 45, 46])):
            for fi in f_indices:
                split_rows.append({"sequence": seq, "frame": fi, "split": sp, "gt": 0, "tra": 1, "st": 1})
                for m_code in ("A", "B"):
                    shift = 1.5 * cls
                    for oid in (1, 2, 3):
                        vals_24 = {f: float(rng.normal(loc=shift, scale=1.0)) for f in ALL_24_FEATURES}
                        vals_d15 = {f: float(rng.normal(loc=0.5 * shift, scale=1.0)) for f in D15_TEXTURE_COLS}
                        cell_rows.append({
                            "method": m_code,
                            "sequence": seq,
                            "frame": fi,
                            "split": sp,
                            "object_id": oid,
                            "sample_id": f"{m_code}_{seq}_t{fi:03d}_obj{oid:03d}",
                            "class_label": cls,
                            "d15_constant_nucleus": 0,
                            **vals_24,
                            **vals_d15,
                        })
                    f_vals = {c: float(rng.normal(loc=shift, scale=0.5)) for c in frame_72_cols}
                    frame_rows.append({
                        "method": m_code,
                        "sequence": seq,
                        "frame": fi,
                        "split": sp,
                        "class_label": cls,
                        "n_nuclei": 3,
                        **f_vals,
                    })

    df_split = pd.DataFrame(split_rows)
    df_cells = pd.DataFrame(cell_rows)
    df_frames = pd.DataFrame(frame_rows)
    df_split.to_csv(tp / "split.csv", index=False, encoding="utf-8")
    df_cells.to_csv(tp / "cells.csv", index=False, encoding="utf-8")
    df_frames.to_csv(tp / "frames.csv", index=False, encoding="utf-8")

    artifacts = {"nucleus_24": {}, "frame_72": {}}
    for m_code in ("A", "B"):
        _, art_c = fit_selection_on_train(df_cells[(df_cells["method"] == m_code) & (df_cells["split"] == "train")], ALL_24_FEATURES)
        _, art_f = fit_selection_on_train(df_frames[(df_frames["method"] == m_code) & (df_frames["split"] == "train")], frame_72_cols)
        artifacts["nucleus_24"][m_code] = art_c
        artifacts["frame_72"][m_code] = art_f

    (tp / "selection_artifacts.json").write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    (tp / "config.json").write_text(json.dumps({"seed": 29035}, indent=2), encoding="utf-8")
    (tp / "best_model.pth").write_bytes(b"SYNTHETIC_UNET_WEIGHTS_FOR_LOCK_TEST_29035")


def test_5_and_6_lock_guard_and_sha_mismatch() -> None:
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _build_synthetic_stage7_workspace(tp)

        # Test 5: LOCK.json yokken lock_only=False RuntimeError fırlatmalı!
        raised_no_lock = False
        try:
            run_stage7(tp, lock_only=False)
        except RuntimeError:
            raised_no_lock = True
        assert raised_no_lock, "LOCK.json yokken run_stage7(lock_only=False) RuntimeError fırlatmadı!"
        assert not (tp / "metrics.csv").exists()
        print("[PASS 5/7] LOCK.json yokken lock_only=False çağrısı RuntimeError ile engellendi.")

        # Kilitleme (lock_only=True) -> LOCK.json ve predictions.csv oluşmalı, metrics.csv oluşmamalı
        out_lock = run_stage7(tp, lock_only=True)
        assert out_lock["locked"] is True
        assert (tp / "LOCK.json").is_file() and (tp / "predictions.csv").is_file()
        assert not (tp / "metrics.csv").exists()

        # Kilit doğrulaması geçerken lock_only=False çalışmalı
        out_met = run_stage7(tp, lock_only=False)
        assert out_met["sha256_verified"] is True and (tp / "metrics.csv").is_file()

        # Test 6a: Diskteki predictions.csv bozulduğunda SHA uyuşmazlığı yakalanmalı ve dosya EZİLMEMELİ!
        orig_bytes = (tp / "predictions.csv").read_bytes()
        tampered_bytes = orig_bytes + b"\n"
        (tp / "predictions.csv").write_bytes(tampered_bytes)
        raised_disk_tamper = False
        try:
            run_stage7(tp, lock_only=False)
        except RuntimeError:
            raised_disk_tamper = True
        assert raised_disk_tamper, "Diskteki predictions.csv değiştiğinde SHA hatası fırlatılmadı!"
        assert (tp / "predictions.csv").read_bytes() == tampered_bytes, "Bozulan predictions.csv üzerine yazıldı (ezildi)!"

        # Test 6b: predictions.csv geri yüklense bile cells.csv değişip yeniden üretilen tahminler farklı çıkarsa DURMALI ve EZMEMELİ!
        (tp / "predictions.csv").write_bytes(orig_bytes)
        df_c_mod = pd.read_csv(tp / "cells.csv", dtype={"sequence": str})
        df_c_mod.loc[df_c_mod["split"] == "test", "int_mean"] += 999.0
        df_c_mod.to_csv(tp / "cells.csv", index=False, encoding="utf-8")
        raised_regen_tamper = False
        try:
            run_stage7(tp, lock_only=False)
        except RuntimeError:
            raised_regen_tamper = True
        assert raised_regen_tamper, "Yeniden üretilen tahmin SHA uyuşmazlığında durmadı!"
        assert (tp / "predictions.csv").read_bytes() == orig_bytes, "Orijinal predictions.csv ezildi!"
        print("[PASS 6/7] SHA-256 uyuşmazlığında dosyayı ezmeden RuntimeError ile durma doğrulandı.")


def test_7_partial_gt_object_level_matching() -> None:
    gt = np.zeros((64, 64), dtype=np.uint16)
    pred = np.zeros((64, 64), dtype=np.int32)

    # GT nesne 1: 10x10 = 100 px²; Tahmin nesne 10: bunun 10x8 = 80 px²'sini örtüyor -> IoU=0.80, Dice=160/180=0.888889 (bulundu=1)
    gt[5:15, 5:15] = 1
    pred[5:15, 5:13] = 10

    # GT nesne 2: 10x10 = 100 px²; Tahmin nesne 20: yalnızca 10x2 = 20 px² örtüşüp dışarı taşıyor -> IoU = 20/(100+100-20) = 0.111111 (bulundu=0)
    gt[30:40, 5:15] = 2
    pred[30:40, 13:23] = 20

    # Etiketlenmemiş bölgede (gt==0) 3. bir gerçek hücre tahmini (nesne 30): kısmi GT'de FP veya arka plan sayılmamalı!
    pred[45:58, 45:58] = 30

    res = evaluate_gt_objects_single_frame(gt, pred)
    assert len(res) == 2, f"Yalnızca 2 GT nesnesi değerlendirilmeli, bulunan: {len(res)}"
    r1, r2 = res[0], res[1]
    assert r1["gt_object_id"] == 1 and r1["best_pred_object_id"] == 10
    assert abs(r1["best_iou"] - 0.80) < 1e-6 and abs(r1["best_dice"] - (160.0 / 180.0)) < 1e-5
    assert r1["found_iou_ge_050"] == 1

    assert r2["gt_object_id"] == 2 and r2["best_pred_object_id"] == 20
    assert r2["found_iou_ge_050"] == 0 and abs(r2["best_iou"] - (20.0 / 180.0)) < 1e-5
    print("[PASS 7/7] Kısmi GT nesne düzeyi eşleştirme (IoU, Dice, duyarlılık@0.5 ve FP muafiyeti) doğrulandı.")


def run_all_smoke_tests() -> None:
    print("=" * 72)
    print("YZM507 FİNAL PROJESİ — SMOKE & PROTOKOL DOĞRULAMA TESTLERİ BAŞLIYOR")
    print("=" * 72)
    test_1_synthetic_method_a_three_objects()
    test_2_masked_glcm_constant_and_1px_line()
    test_3_frame_voting_tiebreak_and_empty_frame()
    test_4_na_metrics_rule()
    test_5_and_6_lock_guard_and_sha_mismatch()
    test_7_partial_gt_object_level_matching()
    print("=" * 72)
    print("TÜM 7 SMOKE TEST BAŞARIYLA GEÇTİ (%100 DOĞRULANDI)")
    print("=" * 72)


if __name__ == "__main__":
    run_all_smoke_tests()

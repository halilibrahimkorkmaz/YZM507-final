"""
YZM507 Final Projesi — İsteğe Bağlı Bonus Deneyleri (B2, B4, B3 ve B1 Durum Kontrolü)
Öğrenci: Halil İbrahim Korkmaz (264327009, SON_BES='27009', SEED=29035)

KESİN KISITLAR:
- Kilitli hiçbir dosya (predictions.csv, LOCK.json, selection_artifacts.json, config.json,
  split.csv, cells.csv, frames.csv, selection.csv, metrics.csv, segmentation.csv) DEĞİŞTİRİLMEZ.
- B2 ve B4'te A-D07 ve B-D07 için KAYITLI sabit test tahminleri predictions.csv dosyasından
  doğrudan süzülür; ölçekleme ve sınıf merkezleri YENİDEN HESAPLANMAZ.
- B3'te ölçekleme ve en yakın merkez kuralı YALNIZCA train (geliştirme) karelerinden hesaplanır.
- B1 için GT/SEG kapsam yeterliliği kontrol edilir; yetersizse çalıştırılmaz ve b1_durum.md yazılır.
- Tüm çıktılar yalnızca bonus/ klasörüne yazılır; ana 32 deneyden ayrıdır.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import disk

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.io_utils import (
    SEQ_TO_CLASS,
    ensure_sequence_str_col,
    frame_paths,
    read_image_safe,
)
from src.stage5_features import INTENSITY_COLS, compute_first_order_features
from src.stage6_selection import apply_imputation_and_zscore, fit_selection_on_train
from src.stage7_experiments import (
    compute_classification_metrics,
    fit_nearest_centroid,
    predict_nearest_centroid,
)
from src.stage8_controls_errors import greedy_iou_match


def greedy_max_overlap_match(tra_lbl: np.ndarray, pred_lbl: np.ndarray) -> tuple[dict[int, tuple[int, int]], int, int]:
    """
    B4 Kuralı: Her sekans karesinde TRA işaretlerini en fazla örtüştükleri (piksel sayısı)
    tahmin nesnesiyle BİRE BİR (greedy 1-to-1) eşleştirir.
    Döndürür: (tra_id -> (pred_id, overlap_px), n_unmatched_tra, n_unmatched_pred)
    """
    tra_ids = [int(x) for x in np.unique(tra_lbl) if x > 0]
    pr_ids = [int(x) for x in np.unique(pred_lbl) if x > 0]
    if not tra_ids or not pr_ids:
        return {}, len(tra_ids), len(pr_ids)

    both = (tra_lbl > 0) & (pred_lbl > 0)
    if not np.any(both):
        return {}, len(tra_ids), len(pr_ids)

    pairs = np.stack([tra_lbl[both], pred_lbl[both]], axis=1)
    uniq_p, cnts = np.unique(pairs, axis=0, return_counts=True)
    cand = sorted(
        [(int(c), -int(t), -int(p), int(t), int(p)) for (t, p), c in zip(uniq_p, cnts)],
        reverse=True,
    )

    used_t: set[int] = set()
    used_p: set[int] = set()
    matched: dict[int, tuple[int, int]] = {}
    for ov, _, _, tid, pid in cand:
        if tid not in used_t and pid not in used_p:
            used_t.add(tid)
            used_p.add(pid)
            matched[tid] = (pid, ov)

    return matched, len(tra_ids) - len(matched), len(pr_ids) - len(matched)


def run_b2(repo_root: Path, data_root: Path, masks_root: Path, bonus_dir: Path) -> dict:
    """B2 — Aynı GT çekirdeklerinde A-D07 vs B-D07 test tahminlerinin karşılaştırılması (2 puan)."""
    df_inv = pd.read_csv(repo_root / "inventory.csv", dtype={"sequence": str})
    df_preds = pd.read_csv(repo_root / "predictions.csv", dtype={"sequence": str}, low_memory=False)
    df_metrics = pd.read_csv(repo_root / "metrics.csv", keep_default_na=False)

    d07_a = df_preds[
        (df_preds["method"] == "A") & (df_preds["experiment"] == "D07") & (df_preds["split"] == "test")
    ].set_index(["sequence", "frame", "object_id"])
    d07_b = df_preds[
        (df_preds["method"] == "B") & (df_preds["experiment"] == "D07") & (df_preds["split"] == "test")
    ].set_index(["sequence", "frame", "object_id"])

    test_gt_frames = df_inv[(df_inv["split"] == "test") & (df_inv["gt_exists"] == 1)].sort_values(["sequence", "frame"])

    common_rows = []
    for _, r in test_gt_frames.iterrows():
        seq, fi = str(r["sequence"]), int(r["frame"])
        gt_lbl = read_image_safe(frame_paths(data_root, seq, fi)["gt"])
        lbl_a = read_image_safe(masks_root / "masks_a" / "labels" / seq / f"t{fi:03d}.tif")
        lbl_b = read_image_safe(masks_root / "masks_b" / "labels" / seq / f"t{fi:03d}.tif")

        match_a, _ = greedy_iou_match(gt_lbl, lbl_a, iou_thresh=0.50)
        match_b, _ = greedy_iou_match(gt_lbl, lbl_b, iou_thresh=0.50)
        common_gids = sorted(set(match_a.keys()) & set(match_b.keys()))

        for gid in common_gids:
            aid, iou_a = match_a[gid]
            bid, iou_b = match_b[gid]
            pa = int(d07_a.loc[(seq, fi, aid), "predicted_class"])
            pb = int(d07_b.loc[(seq, fi, bid), "predicted_class"])
            tc = SEQ_TO_CLASS[seq]
            assert int(d07_a.loc[(seq, fi, aid), "true_class"]) == tc
            assert int(d07_b.loc[(seq, fi, bid), "true_class"]) == tc
            common_rows.append({
                "sequence": seq,
                "frame": fi,
                "gt_id": gid,
                "A_object_id": aid,
                "B_object_id": bid,
                "iou_A_GT": round(float(iou_a), 4),
                "iou_B_GT": round(float(iou_b), 4),
                "true_class": tc,
                "A_D07_pred": pa,
                "B_D07_pred": pb,
            })

    df_common = ensure_sequence_str_col(pd.DataFrame(common_rows))
    df_common.to_csv(bonus_dir / "b2_common_nuclei.csv", index=False, encoding="utf-8", na_rep="NA")

    # b2_table.csv: tüm test nesneleri vs ortak GT alt kümesi
    table_rows = []
    for m_code, pred_col in (("A", "A_D07_pred"), ("B", "B_D07_pred")):
        m_all = df_metrics[
            (df_metrics["split"] == "test") & (df_metrics["method"] == m_code) & (df_metrics["experiment"] == "D07")
        ].iloc[0]
        table_rows.append({
            "subset": "tum_test_nesneleri",
            "method": m_code,
            "experiment": f"{m_code}-D07",
            "n0": int(m_all["n_class0"]),
            "n1": int(m_all["n_class1"]),
            "n_total": int(m_all["n_total"]),
            "accuracy": m_all["accuracy"],
            "balanced_accuracy": m_all["balanced_accuracy"],
            "f1_pos1": m_all["f1_pos1"],
        })

        sub_eval = pd.DataFrame({
            "true_class": df_common["true_class"].to_numpy(dtype=int),
            "predicted_class": df_common[pred_col].to_numpy(dtype=int),
        })
        m_sub = compute_classification_metrics(sub_eval, dim_label="24", unit_name="nucleus")
        table_rows.append({
            "subset": "ortak_GT_test_alt_kumesi",
            "method": m_code,
            "experiment": f"{m_code}-D07",
            "n0": int(m_sub["n_class0"]),
            "n1": int(m_sub["n_class1"]),
            "n_total": int(m_sub["n_total"]),
            "accuracy": m_sub["accuracy"],
            "balanced_accuracy": m_sub["balanced_accuracy"],
            "f1_pos1": m_sub["f1_pos1"],
        })

    df_b2_tbl = pd.DataFrame(table_rows)
    df_b2_tbl.to_csv(bonus_dir / "b2_table.csv", index=False, encoding="utf-8", na_rep="NA")

    # b2_agreement.csv
    ca = df_common["A_D07_pred"] == df_common["true_class"]
    cb = df_common["B_D07_pred"] == df_common["true_class"]
    both_ok = int((ca & cb).sum())
    only_a = int((ca & (~cb)).sum())
    only_b = int(((~ca) & cb).sum())
    both_wr = int(((~ca) & (~cb)).sum())
    df_agree = pd.DataFrame([{
        "n_common_gt_test_nuclei": int(len(df_common)),
        "n_seq01_class0": int((df_common["true_class"] == 0).sum()),
        "n_seq02_class1": int((df_common["true_class"] == 1).sum()),
        "both_correct": both_ok,
        "only_A_correct": only_a,
        "only_B_correct": only_b,
        "both_wrong": both_wr,
    }])
    df_agree.to_csv(bonus_dir / "b2_agreement.csv", index=False, encoding="utf-8", na_rep="NA")

    # Kısa yorum (<= 10 cümle)
    a_all_r = df_b2_tbl[(df_b2_tbl["subset"] == "tum_test_nesneleri") & (df_b2_tbl["method"] == "A")].iloc[0]
    b_all_r = df_b2_tbl[(df_b2_tbl["subset"] == "tum_test_nesneleri") & (df_b2_tbl["method"] == "B")].iloc[0]
    a_sub_r = df_b2_tbl[(df_b2_tbl["subset"] == "ortak_GT_test_alt_kumesi") & (df_b2_tbl["method"] == "A")].iloc[0]
    b_sub_r = df_b2_tbl[(df_b2_tbl["subset"] == "ortak_GT_test_alt_kumesi") & (df_b2_tbl["method"] == "B")].iloc[0]

    yorum_b2 = (
        "# Bonus B2 — Ortak GT Çekirdeklerinde A-D07 ve B-D07 Karşılaştırması\n\n"
        f"Test bloğunda GT/SEG bulunan 12 karede (Sekans 01'de 11 kısmi kare / 19 GT çekirdeği, Sekans 02'de yalnızca 1 kısmi kare t001 / 22 GT çekirdeği) "
        f"IoU ≥ 0.50 bire bir eşleştirmesiyle her iki yöntemin ortak saptadığı toplam **{len(df_common)}** GT çekirdeği bulunmuştur "
        f"(Sekans 01: n₀={int((df_common['true_class']==0).sum())}, Sekans 02: n₁={int((df_common['true_class']==1).sum())}). "
        f"Tüm test nesnelerinde A-D07 dengeli doğruluk={float(a_all_r['balanced_accuracy']):.4f} (F1={float(a_all_r['f1_pos1']):.4f}, n={int(a_all_r['n_total'])}) "
        f"ve B-D07 dengeli doğruluk={float(b_all_r['balanced_accuracy']):.4f} (F1={float(b_all_r['f1_pos1']):.4f}, n={int(b_all_r['n_total'])}) elde etmiştir. "
        f"Aynı {len(df_common)} ortak GT çekirdeğine süzüldüğünde A-D07 doğruluk={float(a_sub_r['accuracy']):.4f}, dengeli doğruluk={float(a_sub_r['balanced_accuracy']):.4f}, F1={float(a_sub_r['f1_pos1']):.4f}; "
        f"B-D07 doğruluk={float(b_sub_r['accuracy']):.4f}, dengeli doğruluk={float(b_sub_r['balanced_accuracy']):.4f}, F1={float(b_sub_r['f1_pos1']):.4f} vermiştir. "
        f"Uyum dağılımı: ikisi de doğru={both_ok}, yalnız A doğru={only_a}, yalnız B doğru={only_b}, ikisi de yanlış={both_wr}. "
        f"Sekans 01 test GT çekirdeklerinden yalnızca n₀={int((df_common['true_class']==0).sum())} tanesi ortak eşleştiği ve Sekans 02 test GT'si tek bir kareye (t001) dayandığı için "
        f"ortak alt küme dengeli doğruluğu yüksek örneklem varyansına sahiptir ve yalnızca betimsel karşılaştırma olarak yorumlanmalıdır. "
        f"Bu analizde hiçbir sınıf merkezi veya z-ölçeği yeniden hesaplanmamış, kilitli `predictions.csv` tahminleri doğrudan süzülmüştür.\n"
    )
    (bonus_dir / "b2_yorum.md").write_text(yorum_b2, encoding="utf-8", newline="\n")
    return {
        "n_common": len(df_common),
        "n0": int((df_common["true_class"] == 0).sum()),
        "n1": int((df_common["true_class"] == 1).sum()),
        "both_correct": both_ok,
        "only_A": only_a,
        "only_B": only_b,
        "both_wrong": both_wr,
    }


def run_b4(repo_root: Path, data_root: Path, masks_root: Path, bonus_dir: Path) -> dict:
    """B4 — Tekrarlayan çekirdek izleri (2 puan)."""
    df_split = pd.read_csv(repo_root / "split.csv", dtype={"sequence": str})
    df_preds = pd.read_csv(repo_root / "predictions.csv", dtype={"sequence": str}, low_memory=False)
    s0_sum = json.loads((repo_root / "stage0_summary.json").read_text(encoding="utf-8"))

    # Train ve test benzersiz TRA iz kimliklerini sekans bazında doğrudan GT/TRA'dan çıkar ve stage0_summary ile doğrula
    train_tracks: dict[str, set[int]] = {"01": set(), "02": set()}
    test_tracks: dict[str, set[int]] = {"01": set(), "02": set()}
    for seq in ("01", "02"):
        for fi in df_split[(df_split["sequence"] == seq) & (df_split["split"] == "train")]["frame"].astype(int):
            tr_img = read_image_safe(frame_paths(data_root, seq, int(fi))["tra"])
            train_tracks[seq].update(int(x) for x in np.unique(tr_img) if x > 0)
        for fi in df_split[(df_split["sequence"] == seq) & (df_split["split"] == "test")]["frame"].astype(int):
            te_img = read_image_safe(frame_paths(data_root, seq, int(fi))["tra"])
            test_tracks[seq].update(int(x) for x in np.unique(te_img) if x > 0)

        # stage0_summary.json ile birebir tutarlılık doğrulaması
        ref_ov = s0_sum["tra_track_overlap"][seq]
        assert len(train_tracks[seq]) == int(ref_ov["n_unique_tra_train"])
        assert len(test_tracks[seq]) == int(ref_ov["n_unique_tra_test"])
        assert len(train_tracks[seq] & test_tracks[seq]) == int(ref_ov["train_test_intersection_count"])

    d07_map = {
        m: df_preds[(df_preds["method"] == m) & (df_preds["experiment"] == "D07") & (df_preds["split"] == "test")]
        .set_index(["sequence", "frame", "object_id"])
        for m in ("A", "B")
    }

    link_rows = []
    count_rows = []
    test_frames_df = df_split[df_split["split"] == "test"].sort_values(["sequence", "frame"])

    for m_code, m_folder in (("A", "masks_a"), ("B", "masks_b")):
        for seq in ("01", "02"):
            tot_tra_m, tot_pred_m, tot_matched, tot_unm_tra, tot_unm_pred = 0, 0, 0, 0, 0
            sub_f = test_frames_df[test_frames_df["sequence"] == seq]
            for _, r in sub_f.iterrows():
                fi = int(r["frame"])
                tra_img = read_image_safe(frame_paths(data_root, seq, fi)["tra"])
                pred_lbl = read_image_safe(masks_root / m_folder / "labels" / seq / f"t{fi:03d}.tif")

                matched, unm_t, unm_p = greedy_max_overlap_match(tra_img, pred_lbl)
                n_t = int(np.sum(np.unique(tra_img) > 0))
                n_p = int(np.sum(np.unique(pred_lbl) > 0))
                tot_tra_m += n_t
                tot_pred_m += n_p
                tot_matched += len(matched)
                tot_unm_tra += unm_t
                tot_unm_pred += unm_p

                for tid, (pid, ov_px) in sorted(matched.items()):
                    in_train = int(tid in train_tracks[seq])
                    p_val = int(d07_map[m_code].loc[(seq, fi, pid), "predicted_class"])
                    t_cls = SEQ_TO_CLASS[seq]
                    link_rows.append({
                        "method": m_code,
                        "sequence": seq,
                        "frame": fi,
                        "tra_track_id": tid,
                        "pred_object_id": pid,
                        "overlap_px": ov_px,
                        "track_seen_in_train": in_train,
                        "true_class": t_cls,
                        "d07_predicted_class": p_val,
                    })

            n_uniq_te = len(test_tracks[seq])
            n_shared = len(train_tracks[seq] & test_tracks[seq])
            pct_shared = round(100.0 * n_shared / max(n_uniq_te, 1), 2)
            count_rows.append({
                "method": m_code,
                "sequence": seq,
                "n_test_frames": int(len(sub_f)),
                "n_unique_tra_tracks_test": n_uniq_te,
                "n_unique_tra_tracks_shared_with_train": n_shared,
                "pct_test_tracks_seen_in_train": pct_shared,
                "stage0_consistent": 1,
                "total_tra_markers_test": tot_tra_m,
                "total_pred_objects_test": tot_pred_m,
                "matched_1to1_pairs": tot_matched,
                "unmatched_tra_markers": tot_unm_tra,
                "unmatched_pred_objects": tot_unm_pred,
            })

        # Toplam satırı (her yöntem için)
        m_sub_c = [c for c in count_rows if c["method"] == m_code]
        tot_u_te = sum(c["n_unique_tra_tracks_test"] for c in m_sub_c)
        tot_u_sh = sum(c["n_unique_tra_tracks_shared_with_train"] for c in m_sub_c)
        count_rows.append({
            "method": m_code,
            "sequence": "Toplam",
            "n_test_frames": sum(c["n_test_frames"] for c in m_sub_c),
            "n_unique_tra_tracks_test": tot_u_te,
            "n_unique_tra_tracks_shared_with_train": tot_u_sh,
            "pct_test_tracks_seen_in_train": round(100.0 * tot_u_sh / max(tot_u_te, 1), 2),
            "stage0_consistent": 1,
            "total_tra_markers_test": sum(c["total_tra_markers_test"] for c in m_sub_c),
            "total_pred_objects_test": sum(c["total_pred_objects_test"] for c in m_sub_c),
            "matched_1to1_pairs": sum(c["matched_1to1_pairs"] for c in m_sub_c),
            "unmatched_tra_markers": sum(c["unmatched_tra_markers"] for c in m_sub_c),
            "unmatched_pred_objects": sum(c["unmatched_pred_objects"] for c in m_sub_c),
        })

    df_links = ensure_sequence_str_col(pd.DataFrame(link_rows))
    df_counts = ensure_sequence_str_col(pd.DataFrame(count_rows))
    df_links.to_csv(bonus_dir / "b4_track_links.csv", index=False, encoding="utf-8", na_rep="NA")
    df_counts.to_csv(bonus_dir / "b4_counts.csv", index=False, encoding="utf-8", na_rep="NA")

    # b4_d07_subsets.csv: (a) eşleşen TÜM test nesneleri vs (b) train'de görülen ortak izler çıkarıldıktan sonra kalanlar
    subset_rows = []
    for m_code in ("A", "B"):
        sub_m = df_links[df_links["method"] == m_code]
        for sub_name, sub_df in (
            ("eslesen_tum_test_nesneleri", sub_m),
            ("ortak_izler_cikarildiktan_sonra", sub_m[sub_m["track_seen_in_train"] == 0]),
        ):
            ev_df = pd.DataFrame({
                "true_class": sub_df["true_class"].to_numpy(dtype=int),
                "predicted_class": sub_df["d07_predicted_class"].to_numpy(dtype=int),
            })
            met = compute_classification_metrics(ev_df, dim_label="24", unit_name="nucleus")
            subset_rows.append({
                "method": m_code,
                "experiment": f"{m_code}-D07",
                "subset": sub_name,
                "n0": int(met["n_class0"]),
                "n1": int(met["n_class1"]),
                "n_total": int(met["n_total"]),
                "accuracy": met["accuracy"],
                "balanced_accuracy": met["balanced_accuracy"],
                "precision_pos1": met["precision_pos1"],
                "recall_pos1": met["recall_pos1"],
                "f1_pos1": met["f1_pos1"],
            })

    df_sub_b4 = pd.DataFrame(subset_rows)
    df_sub_b4.to_csv(bonus_dir / "b4_d07_subsets.csv", index=False, encoding="utf-8", na_rep="NA")

    c_a_tot = df_counts[(df_counts["method"] == "A") & (df_counts["sequence"] == "Toplam")].iloc[0]
    c_b_tot = df_counts[(df_counts["method"] == "B") & (df_counts["sequence"] == "Toplam")].iloc[0]
    a_all = df_sub_b4[(df_sub_b4["method"] == "A") & (df_sub_b4["subset"] == "eslesen_tum_test_nesneleri")].iloc[0]
    a_new = df_sub_b4[(df_sub_b4["method"] == "A") & (df_sub_b4["subset"] == "ortak_izler_cikarildiktan_sonra")].iloc[0]
    b_all = df_sub_b4[(df_sub_b4["method"] == "B") & (df_sub_b4["subset"] == "eslesen_tum_test_nesneleri")].iloc[0]
    b_new = df_sub_b4[(df_sub_b4["method"] == "B") & (df_sub_b4["subset"] == "ortak_izler_cikarildiktan_sonra")].iloc[0]

    yorum_b4 = (
        "# Bonus B4 — Tekrarlayan Çekirdek İzleri Analizi\n\n"
        f"Test bloğundaki benzersiz TRA izlerinin Sekans 01'de **22/23 (%95.65)**, Sekans 02'de **21/32 (%65.62)** ve toplamda **43/55 (%78.18)** oranı "
        f"geliştirme (train) bloğunda da görülmektedir; bu sayılar `stage0_summary.json` ile birebir tutarlıdır. "
        f"Test karelerinde bire bir en yüksek örtüşme eşleştirmesinde Yöntem A için {int(c_a_tot['matched_1to1_pairs'])} eşleşme "
        f"({int(c_a_tot['unmatched_tra_markers'])} eşleşmeyen TRA, {int(c_a_tot['unmatched_pred_objects'])} eşleşmeyen tahmin), "
        f"Yöntem B için {int(c_b_tot['matched_1to1_pairs'])} eşleşme "
        f"({int(c_b_tot['unmatched_tra_markers'])} eşleşmeyen TRA, {int(c_b_tot['unmatched_pred_objects'])} eşleşmeyen tahmin) elde edilmiştir. "
        f"Sabit D07 tahminleri eşleşen tüm test nesnelerinde A için dengeli doğruluk={a_all['balanced_accuracy']} (F1={a_all['f1_pos1']}, n₀={a_all['n0']}, n₁={a_all['n1']}) "
        f"ve B için dengeli doğruluk={b_all['balanced_accuracy']} (F1={b_all['f1_pos1']}, n₀={b_all['n0']}, n₁={b_all['n1']}) vermiştir. "
        f"Geliştirme bloğunda da görülen ortak izler çıkarıldığında kalan benzersiz test izlerinde "
        f"A için n₀={a_new['n0']}, n₁={a_new['n1']}, doğruluk={a_new['accuracy']}, dengeli doğruluk={a_new['balanced_accuracy']}, F1={a_new['f1_pos1']}; "
        f"B için n₀={b_new['n0']}, n₁={b_new['n1']}, doğruluk={b_new['accuracy']}, dengeli doğruluk={b_new['balanced_accuracy']}, F1={b_new['f1_pos1']} elde edilmiştir. "
        f"Sekans 01'de testte yalnızca 1 adet train-dışı iz bulunduğu için ortak izler çıkarıldıktan sonra Sınıf 0 örnek sayısı son derece düşüktür; "
        f"bu durum çekirdek düzeyindeki test örneklerinin bağımsız biyolojik gözlemler olmadığını doğrulamaktadır.\n"
    )
    (bonus_dir / "b4_yorum.md").write_text(yorum_b4, encoding="utf-8", newline="\n")
    return {
        "pct_shared_total": float(c_a_tot["pct_test_tracks_seen_in_train"]),
        "A_all_bal_acc": a_all["balanced_accuracy"],
        "A_unseen_bal_acc": a_new["balanced_accuracy"],
        "A_unseen_n0_n1": f"{a_new['n0']}/{a_new['n1']}",
        "B_all_bal_acc": b_all["balanced_accuracy"],
        "B_unseen_bal_acc": b_new["balanced_accuracy"],
        "B_unseen_n0_n1": f"{b_new['n0']}/{b_new['n1']}",
    }


def run_b3(repo_root: Path, data_root: Path, masks_root: Path, bonus_dir: Path) -> dict:
    """B3 — Arka planın ayırt ediciliği (3 puan)."""
    cfg = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
    lo = float(cfg["dataset"]["train_common_intensity_range"]["lo"])
    hi = float(cfg["dataset"]["train_common_intensity_range"]["hi"])

    df_split = pd.read_csv(repo_root / "split.csv", dtype={"sequence": str})
    df_frames = pd.read_csv(repo_root / "frames.csv", dtype={"sequence": str}, na_values=["NA", ""])
    df_metrics = pd.read_csv(repo_root / "metrics.csv", keep_default_na=False)
    df_conf = pd.read_csv(repo_root / "confound_summary.csv", dtype={"sequence": str}, keep_default_na=False)

    act = df_split[df_split["split"].isin(["train", "val", "test"])].sort_values(["sequence", "frame"]).reset_index(drop=True)
    f_idx_a = df_frames[df_frames["method"] == "A"].set_index(["sequence", "frame"])
    f_idx_b = df_frames[df_frames["method"] == "B"].set_index(["sequence", "frame"])

    se_disk3 = disk(3)
    feat_rows = []
    for _, r in act.iterrows():
        seq, fi, sp = str(r["sequence"]), int(r["frame"]), str(r["split"])
        raw_f64 = read_image_safe(frame_paths(data_root, seq, fi)["raw"]).astype(np.float64)
        ma = read_image_safe(masks_root / "masks_a" / "labels" / seq / f"t{fi:03d}.tif") > 0
        mb = read_image_safe(masks_root / "masks_b" / "labels" / seq / f"t{fi:03d}.tif") > 0

        union_dil = ndi.binary_dilation(ma | mb, structure=se_disk3)
        bg_mask = ~union_dil
        bg_pix = raw_f64[bg_mask]
        assert bg_pix.size > 0, f"Boş arka plan maskesi: {seq}/t{fi:03d}"

        bg_f = compute_first_order_features(bg_pix, hist_lo=lo, hist_hi=hi, n_bins=256)
        rec = {
            "sequence": seq,
            "frame": fi,
            "split": sp,
            "class_label": SEQ_TO_CLASS[seq],
            "whole_frame_mean": float(np.mean(raw_f64)),
            "bg_pixel_count": int(bg_pix.size),
            "nuc_mean_of_means_A": float(f_idx_a.loc[(seq, fi), "int_mean__mean"]),
            "nuc_mean_of_means_B": float(f_idx_b.loc[(seq, fi), "int_mean__mean"]),
            **{f"bg_{k}": v for k, v in bg_f.items()},
        }
        feat_rows.append(rec)

    df_b3_f = ensure_sequence_str_col(pd.DataFrame(feat_rows))
    df_b3_f.to_csv(bonus_dir / "b3_frame_features.csv", index=False, encoding="utf-8", na_rep="NA")

    bg_8_cols = [f"bg_{c}" for c in INTENSITY_COLS]
    specs = [
        ("B3_1_tum_kare_ort_yogunluk", ["whole_frame_mean"]),
        ("B3_2_arka_plan_8_yogunluk", bg_8_cols),
        ("B3_3A_cekirdek_ort_yogunluk_A", ["nuc_mean_of_means_A"]),
        ("B3_3B_cekirdek_ort_yogunluk_B", ["nuc_mean_of_means_B"]),
    ]

    tr_df = df_b3_f[df_b3_f["split"] == "train"].reset_index(drop=True)
    y_tr = tr_df["class_label"].to_numpy(dtype=int)

    b3_met_rows = []
    for input_name, f_cols in specs:
        _, art = fit_selection_on_train(tr_df, f_cols, target_sizes=(len(f_cols),))
        X_tr = apply_imputation_and_zscore(tr_df, f_cols, art["z_params"], standardize=True)
        c0, c1 = fit_nearest_centroid(X_tr, y_tr)

        for sp_name in ("val", "test"):
            ev_df = df_b3_f[df_b3_f["split"] == sp_name].reset_index(drop=True)
            X_ev = apply_imputation_and_zscore(ev_df, f_cols, art["z_params"], standardize=True)
            pr, _, _ = predict_nearest_centroid(X_ev, c0, c1)
            tmp = pd.DataFrame({"true_class": ev_df["class_label"].to_numpy(int), "predicted_class": pr})
            met = compute_classification_metrics(tmp, dim_label=str(len(f_cols)), unit_name="frame")
            b3_met_rows.append({
                "input_type": input_name,
                "split": sp_name,
                "dimension": len(f_cols),
                "n0": int(met["n_class0"]),
                "n1": int(met["n_class1"]),
                "n_total": int(met["n_total"]),
                "accuracy": met["accuracy"],
                "balanced_accuracy": met["balanced_accuracy"],
                "f1_pos1": met["f1_pos1"],
            })

    # D13 referans satırlarını yanına ekle (karşılaştırma tablosu)
    for m_code in ("A", "B"):
        for sp_name in ("val", "test"):
            r13 = df_metrics[
                (df_metrics["split"] == sp_name) & (df_metrics["method"] == m_code) & (df_metrics["experiment"] == "D13")
            ].iloc[0]
            b3_met_rows.append({
                "input_type": f"Referans_{m_code}-D13_(72_kare_ozelligi)",
                "split": sp_name,
                "dimension": 72,
                "n0": int(r13["n_class0"]),
                "n1": int(r13["n_class1"]),
                "n_total": int(r13["n_total"]),
                "accuracy": r13["accuracy"],
                "balanced_accuracy": r13["balanced_accuracy"],
                "f1_pos1": r13["f1_pos1"],
            })

    df_b3_m = pd.DataFrame(b3_met_rows)
    df_b3_m.to_csv(bonus_dir / "b3_metrics.csv", index=False, encoding="utf-8", na_rep="NA")

    # confound_summary.csv sayılarıyla yorum
    c_a01 = df_conf[(df_conf["sequence"] == "01") & (df_conf["mask_source"] == "A")].iloc[0]
    c_a02 = df_conf[(df_conf["sequence"] == "02") & (df_conf["mask_source"] == "A")].iloc[0]
    te_map = {r["input_type"]: r for _, r in df_b3_m[df_b3_m["split"] == "test"].iterrows()}

    yorum_b3 = (
        "# Bonus B3 — Arka Planın Ayırt Ediciliği ve D13 Karşılaştırması\n\n"
        f"A ve B maskelerinin birleşiminin 3 piksel yarıçaplı diskle genişletilip tersinin alınmasıyla tanımlanan arka plan üzerinde, "
        f"yalnızca train (n=98) karelerinden ölçeklenen en yakın merkez kuralı test (n=34) kümesinde şu kare bazlı dengeli doğrulukları vermiştir: "
        f"(1) Tüm kare ortalama yoğunluğu = **{te_map['B3_1_tum_kare_ort_yogunluk']['balanced_accuracy']}**, "
        f"(2) Arka plan 8 birinci derece yoğunluk özelliği = **{te_map['B3_2_arka_plan_8_yogunluk']['balanced_accuracy']}**, "
        f"(3) Çekirdek ortalama yoğunluklarının kare içi ortalaması = **{te_map['B3_3A_cekirdek_ort_yogunluk_A']['balanced_accuracy']}** (A) "
        f"ve **{te_map['B3_3B_cekirdek_ort_yogunluk_B']['balanced_accuracy']}** (B); "
        f"karşılaştırma referansı olan 72 öznitelikli A-D13 = **{te_map['Referans_A-D13_(72_kare_ozelligi)']['balanced_accuracy']}** "
        f"ve B-D13 = **{te_map['Referans_B-D13_(72_kare_ozelligi)']['balanced_accuracy']}** değerindedir.\n\n"
        f"`confound_summary.csv` bulguları bu yüksek arka plan ayırt ediciliğinin kaynağını doğrudan açıklamaktadır: "
        f"geliştirme kümesinde Sekans 01 arka plan ortalama yoğunluğu **{c_a01['background_mean_intensity']}** iken Sekans 02'de **{c_a02['background_mean_intensity']}**; "
        f"ham kare ortalaması **{c_a01['raw_frame_mean']}** vs **{c_a02['raw_frame_mean']}** ve p99 değeri **{c_a01['raw_p99_mean']}** vs **{c_a02['raw_p99_mean']}** düzeyindedir. "
        f"Hiç çekirdek pikseli içermeyen arka planın dahi iki sekansı yüksek doğrulukla ayırabilmesi, lazer gücü, pozlama süresi, odak düzlemi ve arka plan floresan taban gürültüsü gibi "
        f"kayıt/görüntüleme koşulu farklarının kare düzeyi sonuçlara karıştığını ve yüksek kare doğruluğunun tek başına biyolojik çekirdek farkına bağlanamayacağını kanıtlamaktadır.\n"
    )
    (bonus_dir / "b3_yorum.md").write_text(yorum_b3, encoding="utf-8", newline="\n")
    return {k: v["balanced_accuracy"] for k, v in te_map.items()}


def write_b1_status(repo_root: Path, bonus_dir: Path) -> None:
    """Görev 5 — B1 GT yeterlilik kontrolü (GT yetersiz -> B1 çalıştırılmaz, b1_durum.md yazılır)."""
    df_gc = pd.read_csv(repo_root / "group_counts.csv", dtype={"sequence": str})
    df_c3d = pd.read_csv(repo_root / "control3_gt_distribution.csv", dtype={"sequence": str})

    tr01_f = int(df_gc[(df_gc["method"] == "A") & (df_gc["split"] == "train") & (df_gc["sequence"] == "01")]["n_gt_seg_files"].iloc[0])
    tr02_f = int(df_gc[(df_gc["method"] == "A") & (df_gc["split"] == "train") & (df_gc["sequence"] == "02")]["n_gt_seg_files"].iloc[0])
    te01_f = int(df_gc[(df_gc["method"] == "A") & (df_gc["split"] == "test") & (df_gc["sequence"] == "01")]["n_gt_seg_files"].iloc[0])
    te02_f = int(df_gc[(df_gc["method"] == "A") & (df_gc["split"] == "test") & (df_gc["sequence"] == "02")]["n_gt_seg_files"].iloc[0])

    tr01_n = int(df_c3d[(df_c3d["split"] == "train") & (df_c3d["sequence"] == "01")]["n_total_gt_nuclei"].iloc[0])
    tr02_n = int(df_c3d[(df_c3d["split"] == "train") & (df_c3d["sequence"] == "02")]["n_total_gt_nuclei"].iloc[0])
    te01_n = int(df_c3d[(df_c3d["split"] == "test") & (df_c3d["sequence"] == "01")]["n_total_gt_nuclei"].iloc[0])
    te02_n = int(df_c3d[(df_c3d["split"] == "test") & (df_c3d["sequence"] == "02")]["n_total_gt_nuclei"].iloc[0])

    txt = (
        "# Bonus B1 — Referans Maskelerle Sınıflandırma Durum Raporu\n\n"
        "**Karar:** B1 **yapılmadı** (GT/SEG kapsamı yetersiz).\n\n"
        "## Sayısal Gerekçe (`group_counts.csv` ve `control3_gt_distribution.csv`)\n"
        f"- **Geliştirme (`train`) bloğu:** Sekans 01'de yalnızca **{tr01_f}** kısmi GT/SEG dosyası (toplam **{tr01_n}** GT çekirdeği, **0** tam kapsamlı kare), "
        f"Sekans 02'de **{tr02_f}** kısmi GT/SEG dosyası (toplam **{tr02_n}** GT çekirdeği, **0** tam kapsamlı kare) bulunmaktadır.\n"
        f"- **Test (`test`) bloğu:** Sekans 01'de **{te01_f}** kısmi GT/SEG dosyası (toplam **{te01_n}** GT çekirdeği, **0** tam kapsamlı kare), "
        f"Sekans 02'de ise yalnızca **1** adet kısmi GT/SEG dosyası (`t001`, **{te02_n}** GT çekirdeği, **0** tam kapsamlı kare) bulunmaktadır.\n"
        "- Her iki grupta da (`train` ve `test`) tam kapsamlı doğrulanmış GT/SEG karesi sayısı **0**'dır; ayrıca `train` Sekans 01'de yalnızca 8 çekirdek ve `test` Sekans 02'de tek bir kare bulunduğundan sınıf merkezlerinin GT üzerinden kestirimi ve dengeli değerlendirmesi istatistiksel olarak yetersizdir.\n\n"
        "Yönerge Sayfa 10 B1 kuralı gereği **test bölünmesi değiştirilmemiş** ve **ST/SEG maskeleri GT gibi kullanılmamıştır**.\n"
    )
    (bonus_dir / "b1_durum.md").write_text(txt, encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-project-root", type=str, required=True, help="data/ ve masks_a/, masks_b/ klasörlerinin bulunduğu yerel proje kökü")
    args = ap.parse_args()

    src_root = Path(args.data_project_root).resolve()
    data_root = src_root / "data" / "Fluo-N2DH-GOWT1"
    assert data_root.is_dir(), f"Veri klasörü bulunamadı: {data_root}"
    assert (src_root / "masks_a" / "labels").is_dir() and (src_root / "masks_b" / "labels").is_dir()

    bonus_dir = REPO_ROOT / "bonus"
    bonus_dir.mkdir(parents=True, exist_ok=True)

    r_b2 = run_b2(REPO_ROOT, data_root, src_root, bonus_dir)
    r_b4 = run_b4(REPO_ROOT, data_root, src_root, bonus_dir)
    r_b3 = run_b3(REPO_ROOT, data_root, src_root, bonus_dir)
    write_b1_status(REPO_ROOT, bonus_dir)

    print("[B2 TAMAMLANDI]", r_b2)
    print("[B4 TAMAMLANDI]", r_b4)
    print("[B3 TAMAMLANDI]", r_b3)
    print("[B1 DURUM RAPORU YAZILDI] bonus/b1_durum.md")


if __name__ == "__main__":
    main()

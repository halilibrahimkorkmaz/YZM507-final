"""
AŞAMA 1 — Yöntem A (Vizedeki Klasik Yöntem: Pipeline_D)
https://github.com/halilibrahimkorkmaz/YZM507 deposundaki final_pipeline.json ve src/operators.py
kodundan BİREBİR yeniden üretilmiştir.

Adımlar (Eliptik yapısal elemanlar):
1. Gaussian 5x5 (sigma = 1.2)
2. Logaritmik dönüşüm s = c * ln(1 + r), r_max = max(p99.9, max, 1.0)
3. Küresel Otsu eşikleme -> Son işlem ÖNCESİ ikili maske (raw_binary)
4. Son işlem: Open(3x3) -> Close(5x5) -> Delik doldurma -> min_area=250 ön eleme ->
   Öklid uzaklık dönüşümü + Gaussian(sigma=3.0) -> peak_local_max(d_min=14, h=4.0) ->
   İşaretçi kontrollü Watershed + tepe altı bağımsız nesne koruma (area>=250) -> min_area=250 etiketleme.

ÖNEMLİ: Aşama 2 kör görsel tahmin denemesi tamamlanmadan önce val/test sayısal segmentasyon
veya sayım sonuçlarına BAKILMAZ (bu betikte GT/ST/TRA değerlendirmesi yapılmaz; yalnızca 164 karenin
maskeleri ve işlem süreleri üretilir, Aşama 1 görseli yalnızca TRAIN örnekleri üzerinde çizilir).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import skimage
import tifffile
from scipy import ndimage as ndi
from skimage import feature, segmentation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import (
    DATASET_URL,
    SEED,
    SEQ_TO_CLASS,
    SON_BES,
    STUDENT_NAME,
    STUDENT_NO,
    ensure_dataset,
    frame_paths,
    read_image_safe,
    save_label_tiff,
    save_mask_png,
    update_config_json,
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# Vize final_pipeline.json ile birebir aynı başlangıç parametreleri
METHOD_A_INITIAL_CONFIG = {
    "source_repo": "https://github.com/halilibrahimkorkmaz/YZM507",
    "pipeline_name": "Pipeline_D",
    "filter": "gaussian_5x5",
    "gaussian_ksize": [5, 5],
    "gaussian_sigma": 1.2,
    "filter_first": True,
    "intensity": "log_p99.9",
    "log_percentile": 99.9,
    "segmentation": "global_otsu",
    "structuring_element_shape": "ellipse",
    "morph_ops": [["open", 3], ["close", 5]],
    "fill_holes": True,
    "watershed": True,
    "dist_sigma": 3.0,
    "min_distance": 14,
    "h_prominence": 4.0,
    "min_area": 250,
    "connectivity": 8,
    "modified_from_midterm": False,
}


def ellipse_se(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))


def method_a_pre_and_otsu(img_u8: np.ndarray, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Yöntem A ön işleme + Otsu eşikleme (vize operators.py ile birebir aynı):
    Gaussian 5x5 (sigma=1.2) -> Log (p99.9) -> Küresel Otsu.
    Döndürür: (binary_raw_bool, log_img_u8, otsu_threshold)
    """
    c = cfg or METHOD_A_INITIAL_CONFIG
    assert img_u8.dtype == np.uint8, f"uint8 bekleniyordu, bulunan: {img_u8.dtype}"
    kx, ky = c["gaussian_ksize"]
    sig = float(c["gaussian_sigma"])
    im_blur = cv2.GaussianBlur(img_u8, (int(kx), int(ky)), sigmaX=sig, sigmaY=sig)

    img_f = im_blur.astype(np.float32)
    r_max = max(float(np.percentile(img_f, float(c["log_percentile"]))), float(img_f.max()), 1.0)
    scale_c = 255.0 / np.log1p(r_max)
    im_log = np.clip(np.round(scale_c * np.log1p(np.clip(img_f, 0.0, r_max))), 0, 255).astype(np.uint8)

    t_val, bw = cv2.threshold(im_log, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (bw > 0), im_log, float(t_val)


def postprocess_and_separate(
    raw_binary_bool: np.ndarray,
    morph_ops: list[list[str | int]] | None = None,
    fill_holes: bool = True,
    use_watershed: bool = True,
    min_area: int = 250,
    min_distance: int = 14,
    h_prominence: float = 4.0,
    dist_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Birleşmiş tam karede (1024x1024) ortak maske temizleme ve temas eden çekirdek ayırma çerçevesi.
    Vizedeki operators.py -> apply_morphology + count_objects ile birebir aynı mantıktadır.
    Döndürür: (post_binary_bool, label_map_int32 [0=arka plan, 1..K=çekirdek kimlikleri])
    """
    ops = morph_ops if morph_ops is not None else [["open", 3], ["close", 5]]
    cur = (raw_binary_bool.astype(np.uint8)) * 255
    for op_name, ksize in ops:
        se = ellipse_se(int(ksize))
        if op_name == "open":
            cur = cv2.morphologyEx(cur, cv2.MORPH_OPEN, se)
        elif op_name == "close":
            cur = cv2.morphologyEx(cur, cv2.MORPH_CLOSE, se)
        elif op_name == "erode":
            cur = cv2.erode(cur, se, iterations=1)
        elif op_name == "dilate":
            cur = cv2.dilate(cur, se, iterations=1)
        else:
            raise ValueError(f"Bilinmeyen morfolojik işlem: {op_name}")

    bw = cur > 0
    if fill_holes:
        bw = ndi.binary_fill_holes(bw)

    n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), connectivity=8)
    valid_cc = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= int(min_area)) + 1
    clean_bool = np.isin(cc_labels, valid_cc)

    if not np.any(clean_bool):
        empty = np.zeros(raw_binary_bool.shape, dtype=np.int32)
        return np.zeros(raw_binary_bool.shape, dtype=bool), empty

    if not use_watershed:
        relabeled = np.zeros_like(cc_labels, dtype=np.int32)
        for new_id, old_id in enumerate(valid_cc, start=1):
            relabeled[cc_labels == old_id] = new_id
        return (relabeled > 0), relabeled

    fg_filled = ndi.binary_fill_holes(clean_bool)
    dist = ndi.distance_transform_edt(fg_filled).astype(np.float32)
    dist_s = cv2.GaussianBlur(dist, (0, 0), float(dist_sigma)) if dist_sigma > 0 else dist

    coords = feature.peak_local_max(
        dist_s,
        min_distance=int(min_distance),
        threshold_abs=float(h_prominence),
        labels=fg_filled,
    )
    marker_mask = np.zeros(fg_filled.shape, dtype=bool)
    if len(coords) > 0:
        marker_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(marker_mask)

    ws = segmentation.watershed(-dist_s, markers=markers, mask=fg_filled)
    missed = fg_filled & (ws == 0)
    if np.any(missed):
        m_lbl, n_m = ndi.label(missed)
        cur_max = int(ws.max())
        for mid in range(1, n_m + 1):
            m_reg = m_lbl == mid
            if int(np.sum(m_reg)) >= int(min_area):
                cur_max += 1
                ws[m_reg] = cur_max

    u_ids, u_counts = np.unique(ws[ws > 0], return_counts=True)
    keep_ids = u_ids[u_counts >= int(min_area)]
    lut = np.zeros(int(ws.max()) + 1, dtype=np.int32)
    lut[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
    out_labels = lut[ws]
    return (out_labels > 0), out_labels


def run_method_a_single(img_u8: np.ndarray, cfg: dict | None = None) -> dict:
    c = cfg or METHOD_A_INITIAL_CONFIG
    t0 = time.perf_counter()
    raw_bw, im_log, otsu_t = method_a_pre_and_otsu(img_u8, c)
    t1 = time.perf_counter()
    post_bw, labels = postprocess_and_separate(
        raw_bw,
        morph_ops=c["morph_ops"],
        fill_holes=bool(c["fill_holes"]),
        use_watershed=bool(c["watershed"]),
        min_area=int(c["min_area"]),
        min_distance=int(c["min_distance"]),
        h_prominence=float(c["h_prominence"]),
        dist_sigma=float(c["dist_sigma"]),
    )
    t2 = time.perf_counter()
    return {
        "raw_binary": raw_bw,
        "post_binary": post_bw,
        "labels": labels,
        "log_image": im_log,
        "otsu_threshold": otsu_t,
        "n_objects": int(labels.max()),
        "pre_seg_ms": (t1 - t0) * 1000.0,
        "post_ms": (t2 - t1) * 1000.0,
        "total_ms": (t2 - t0) * 1000.0,
    }


def build_initial_config(root: Path, stage0_summary: dict) -> dict:
    cfg = {
        "student": {
            "name": STUDENT_NAME,
            "student_no": STUDENT_NO,
            "son_bes": SON_BES,
            "seed": SEED,
            "midterm_repo": "https://github.com/halilibrahimkorkmaz/YZM507",
        },
        "dataset": {
            "name": "Fluo-N2DH-GOWT1 (training archive only)",
            "official_url": DATASET_URL,
            "class_mapping": SEQ_TO_CLASS,
            "positive_class": 1,
            "splits": {
                "test": [0, 16],
                "buffer_1": [17, 21],
                "val": [22, 37],
                "buffer_2": [38, 42],
                "train": [43, 91],
            },
            "frame_counts": stage0_summary["split_counts"],
            "train_common_intensity_range": stage0_summary["train_common_intensity_range"],
        },
        "method_a": METHOD_A_INITIAL_CONFIG,
        "method_b_unet_spec": {
            "architecture": "2D U-Net, 1-channel input, 4 encoder/decoder levels [16, 32, 64, 128], bottleneck 256",
            "patch_size": 256,
            "stride": 256,
            "patches_per_frame": 16,
            "target_reference": "ST/SEG > 0",
            "optimizer": "Adam",
            "lr": 0.001,
            "batch_size": 8,
            "loss": "BCEWithLogitsLoss + SoftDiceLoss",
            "max_epochs": 30,
            "early_stopping_patience": 5,
            "foreground_prob_threshold": 0.50,
            "pretrained_weights": False,
        },
        "object_and_border_rule": {
            "description": (
                "Birleşmiş tam karede (1024x1024) 8-komşuluklu bağlı bileşen ve son işlem sonrası "
                "alanı >= min_area olan tüm nesneler (görüntü kenarına değen çekirdekler dahil, çünkü "
                "TRA ve ST/GT referansları kenara değen çekirdekleri de içerir) korunur; touches_border "
                "bayrağı nesne kaydına eklenir. Küçük ekseni (axis_minor_length) 0 olan dejenere nesnelerde "
                "eksen oranı 'NA' olarak kaydedilir ve Aşama 6'da yalnızca train medyanı ile doldurulur. "
                "Bu tek kural A ve B yöntemlerinin her ikisine de özdeş uygulanır."
            ),
            "keep_border_touching_objects": True,
            "connectivity": 8,
            "zero_division_policy": "record_NA_then_impute_with_train_median",
        },
        "feature_measurement_rules": {
            "first_order_pixel_source": "raw float64 pixels strictly inside nucleus mask",
            "std_ddof_features_and_zscore": 0,
            "std_ddof_fisher_and_cohen_d": 1,
            "skew_bias": False,
            "kurtosis_fisher": True,
            "kurtosis_bias": False,
            "entropy_bins": 256,
            "entropy_range": [
                stage0_summary["train_common_intensity_range"]["lo"],
                stage0_summary["train_common_intensity_range"]["hi"],
            ],
            "entropy_log_base": 2,
            "shape_perimeter": "skimage.measure.regionprops.perimeter",
            "glcm_levels_main": 32,
            "glcm_distance_main": 1,
            "glcm_angles_deg": [0, 45, 90, 135],
            "glcm_pair_policy": "both endpoints strictly inside nucleus mask, symmetric, sum=1",
            "glcm_grid_experiment": {"levels": [16, 32], "distances": [1, 2]},
            "spearman_redundancy_threshold": 0.90,
            "fisher_epsilon": 1e-12,
        },
        "environment": {
            "local_python": sys.version.split()[0],
            "local_platform": platform.platform(),
            "local_cpu": platform.processor() or platform.machine(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "scipy": scipy.__version__,
            "scikit_image": skimage.__version__,
            "pandas": pd.__version__,
            "tifffile": tifffile.__version__,
        },
        "dry_run_test_seen_before_lock": True,
        "dry_run_protocol_note": (
            "İlk Colab kuru denemesinde (sonuc-colab-main.ipynb) test metrikleri kilitten önce ekrana "
            "basılmıştır; bu koşudan sonra hiçbir model mimarisi, hiperparametre, aday ızgarası veya "
            "seçim kuralı değiştirilmemiş, yalnızca protokol/kilit/ölçüm ve raporlama yamaları yapılmıştır."
        ),
        "midterm_leakage_note": (
            "Vize projesinde Yöntem A (Pipeline_D) seçimi için kullanılan Sekans 01 doğrulama karelerinden "
            "t007, t010 ve t011, final projesinin ortak zaman bölünmesinde test bloğuna (000–016) düşmektedir; "
            "Yöntem A parametreleri vizeden sabit taşındığı için bu örtüşme Yöntem A açısından olası seçim "
            "sızıntısı olarak Sınırlılıklar bölümünde raporlanır."
        ),
        "confound_limitation_note": (
            "Kare düzeyi %100 sınıflandırma sonuçları yalnızca çekirdek morfolojisini değil, iki ayrı mikroskop "
            "kaydı (Sekans 01 vs Sekans 02) arasındaki küresel parlaklık, arka plan ve görüntüleme koşulu "
            "farklarını da yansıtabilir; Kontrol 2'de D07 başarısının ham görüntüden kare bazlı min-max ve "
            "CLAHE normalizasyonuna geçildiğinde belirgin biçimde düşmesi bunun doğrudan kanıtıdır."
        ),
    }
    return update_config_json(root, cfg)


def render_stage1_train_figure(root: Path, dataset_root: Path) -> Path:
    """
    Aşama 1 görseli: Yalnızca TRAIN karelerinden (01/t043 ve 02/t043) örnek alarak
    ham görüntü, son işlem öncesi Otsu ikili maskesi ve son işlem sonrası ayrıştırılmış maskeyi çizer.
    (Val/test karelerine bakılmaz!)
    """
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8), dpi=170)
    rng_color = np.random.default_rng(SEED)
    palette = rng_color.integers(70, 255, size=(512, 3), dtype=np.uint8)
    palette[0] = [0, 0, 0]

    for row_i, seq in enumerate(("01", "02")):
        f_idx = 43  # train bloğu başlangıç karesi
        im_u8 = read_image_safe(frame_paths(dataset_root, seq, f_idx)["raw"])
        out = run_method_a_single(im_u8)
        raw_cc = cv2.connectedComponents(out["raw_binary"].astype(np.uint8), connectivity=8)[0] - 1
        lbl_rgb = palette[np.clip(out["labels"], 0, len(palette) - 1)]

        # Görsel önizleme için sabit gama (ölçümlerde kesinlikle kullanılmaz)
        vis_raw = np.power(im_u8.astype(np.float32) / 255.0, 0.5)

        axes[row_i, 0].imshow(vis_raw, cmap="gray", vmin=0, vmax=1)
        axes[row_i, 0].set_title(f"Sekans {seq} / t{f_idx:03d} (train)\nHam Görüntü (γ=0.5 görünüm)", fontsize=9, fontweight="bold")

        axes[row_i, 1].imshow(out["log_image"], cmap="gray", vmin=0, vmax=255)
        axes[row_i, 1].set_title(f"Gauss 5×5 (σ=1.2) + Log(p99.9)\nOtsu Eşiği T = {out['otsu_threshold']:.0f}", fontsize=9, fontweight="bold")

        axes[row_i, 2].imshow(out["raw_binary"], cmap="gray")
        axes[row_i, 2].set_title(f"Son İşlem Öncesi Otsu Maskesi\n(Ham 8-komşuluk bileşen = {raw_cc})", fontsize=9, fontweight="bold")

        axes[row_i, 3].imshow(lbl_rgb)
        axes[row_i, 3].set_title(f"Son İşlem + Watershed Sonrası\n(Ayrıştırılan çekirdek = {out['n_objects']})", fontsize=9, fontweight="bold")

        for col_j in range(4):
            axes[row_i, col_j].axis("off")

    fig.suptitle("Aşama 1 — Yöntem A (Klasik Pipeline_D): Son İşlem Öncesi ve Sonrası Maskeler (Train Örnekleri)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_fig = root / "figures" / "stage1_method_a_pre_post_train.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_fig), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_fig


def run_stage1(project_root: str | Path | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    dataset_root = ensure_dataset(root)

    stage0_path = root / "stage0_summary.json"
    assert stage0_path.is_file(), "Önce stage0_inventory_split.py çalıştırılmalı!"
    stage0_summary = json.loads(stage0_path.read_text(encoding="utf-8"))

    build_initial_config(root, stage0_summary)

    # C3 Kuralı: LOCK.json alındıktan sonra maskeler yeniden üretilmez!
    if (root / "LOCK.json").is_file() and (root / "method_a_timings.csv").is_file():
        lbl_tifs_existing = list((root / "masks_a" / "labels").rglob("t*.tif"))
        if len(lbl_tifs_existing) == 164:
            df_t_old = pd.read_csv(root / "method_a_timings.csv", dtype={"sequence": str})
            print("[AŞAMA 1 — KİLİT AKTİF] LOCK.json mevcut olduğu için Yöntem A maskeleri yeniden üretilmedi.")
            return {
                "processed_frames_total": 164,
                "buffer_frames_processed": 0,
                "mean_ms_per_frame_all_164": round(float(df_t_old["total_ms"].mean()), 3),
                "locked_masks_reused": True,
            }

    df_split = pd.read_csv(root / "split.csv", dtype={"sequence": str})
    df_active = df_split[df_split["split"].isin(["train", "val", "test"])].copy().reset_index(drop=True)
    assert len(df_active) == 164, f"164 aktif kare bekleniyordu, bulunan: {len(df_active)}"
    assert "buffer" not in set(df_active["split"]), "Tampon kareler aktif listeye sızdı!"

    timing_rows = []
    for _, row in df_active.iterrows():
        seq = str(row["sequence"])
        f_idx = int(row["frame"])
        sp = str(row["split"])
        im_u8 = read_image_safe(frame_paths(dataset_root, seq, f_idx)["raw"])

        # Bellek içi 3 tekrarın ortalaması ile deterministik süre ölçümü
        pre_times, post_times, tot_times = [], [], []
        res = None
        for _ in range(3):
            res = run_method_a_single(im_u8)
            pre_times.append(res["pre_seg_ms"])
            post_times.append(res["post_ms"])
            tot_times.append(res["total_ms"])

        assert res is not None
        save_mask_png(root / "masks_a" / "raw_binary" / seq / f"t{f_idx:03d}.png", res["raw_binary"])
        save_mask_png(root / "masks_a" / "post_binary" / seq / f"t{f_idx:03d}.png", res["post_binary"])
        save_label_tiff(root / "masks_a" / "labels" / seq / f"t{f_idx:03d}.tif", res["labels"])

        timing_rows.append({
            "sequence": seq,
            "frame": f_idx,
            "split": sp,
            "otsu_threshold": res["otsu_threshold"],
            "n_objects_post": res["n_objects"],
            "pre_seg_ms": round(float(np.mean(pre_times)), 4),
            "post_ms": round(float(np.mean(post_times)), 4),
            "total_ms": round(float(np.mean(tot_times)), 4),
        })

    df_timings = pd.DataFrame(timing_rows)
    assert len(df_timings) == 164
    df_timings.to_csv(root / "method_a_timings.csv", index=False, encoding="utf-8")

    cpu_name = platform.processor() or platform.machine() or platform.platform()
    update_config_json(root, {
        "timing_and_hardware": {
            "method_a": {
                "hardware": cpu_name,
                "platform": platform.platform(),
                "ms_source": f"measured_3rep_mean_cpu({cpu_name})",
                "mean_pre_seg_ms": round(float(df_timings["pre_seg_ms"].mean()), 4),
                "mean_post_initial_ms": round(float(df_timings["post_ms"].mean()), 4),
                "mean_total_initial_ms": round(float(df_timings["total_ms"].mean()), 4),
            }
        }
    })

    # Doğrulama: üretilen maske dosya sayıları tam 164 olmalı ve hiçbir tampon kare olmamalı
    raw_pngs = list((root / "masks_a" / "raw_binary").rglob("t*.png"))
    post_pngs = list((root / "masks_a" / "post_binary").rglob("t*.png"))
    lbl_tifs = list((root / "masks_a" / "labels").rglob("t*.tif"))
    assert len(raw_pngs) == 164 and len(post_pngs) == 164 and len(lbl_tifs) == 164
    for p in lbl_tifs:
        f_num = int(p.stem[1:])
        assert not ((17 <= f_num <= 21) or (38 <= f_num <= 42)), f"Tampon kare maskesi üretildi: {p}"

    fig_path = render_stage1_train_figure(root, dataset_root)

    # DİKKAT: Aşama 2 kör görsel tahmin öncesinde val/test sayısal özetlerini ekrana YAZDIRMIYORUZ!
    df_tr_only = df_timings[df_timings["split"] == "train"]
    summary = {
        "processed_frames_total": 164,
        "buffer_frames_processed": 0,
        "mean_ms_per_frame_all_164": round(float(df_timings["total_ms"].mean()), 3),
        "train_mean_objects_seq01": round(float(df_tr_only[df_tr_only["sequence"] == "01"]["n_objects_post"].mean()), 2),
        "train_mean_objects_seq02": round(float(df_tr_only[df_tr_only["sequence"] == "02"]["n_objects_post"].mean()), 2),
        "stage1_figure": str(fig_path.relative_to(root).as_posix()),
        "val_and_test_metrics_inspected": False,
    }
    print("[AŞAMA 1 TAMAMLANDI]")
    print("  İşlenen toplam kare:", summary["processed_frames_total"], "| Tampon kare:", summary["buffer_frames_processed"])
    print(f"  Ortalama süre (164 kare): {summary['mean_ms_per_frame_all_164']:.2f} ms/kare")
    print(f"  Aşama 1 görseli (yalnızca train örnekleri): {summary['stage1_figure']}")
    print("  Not: Aşama 2 kör tahmin kuralı gereği val/test segmentasyon ve sayım sonuçları HİÇ HESAPLANMADI/GÖRÜLMEDİ.")
    return summary


if __name__ == "__main__":
    run_stage1()

"""
AŞAMA 2 — Kör Görsel Tahmin Denemesi Hazırlığı (Kontrol 1)
KURAL: Sayısal val/test sonuçlarına bakılmadan ÖNCE çalıştırılır.
- Seed = 29035 ile doğrulama (val: 022..037) bloğundan sekans başına 5'er kare (toplam 10 kare) seçer.
- Dosya adlarını, kare numaralarını ve sekans bilgilerini gizleyerek sırayı karıştırır (B01..B10).
- Gizli anahtarı visual_key.csv dosyasına yazar (ekrana KESİNLİKLE yazdırmaz!).
- Geliştirme (train: 043..091) bloğundan her sekans için 1 etiketli referans kare seçer.
- Tüm görüntülerde (2 referans + 10 kör kare) YALNIZCA train kümesinden belirlenen SABİT bir yoğunluk
  ölçeği kullanır (kare bazlı ayrı normalizasyon yapılmaz; böylece gerçek parlaklık ve doku adil görünür).
- Doldurulacak visual_predictions_TEMPLATE.csv şablonunu üretir.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import (
    SEED,
    SEQ_TO_CLASS,
    ensure_dataset,
    frame_paths,
    read_image_safe,
    sha256_file,
    update_config_json,
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def make_dual_panel(img_u8: np.ndarray, hi_linear: float, hi_gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Aynı sabit ölçekle iki görünüm döndürür:
    1) Doğrusal sabit ölçek [0, hi_linear] -> gerçek parlaklık farkını korur.
    2) Sabit gama ölçeği ([0, hi_gamma], gamma=0.5) -> soluk çekirdeklerin şekil ve iç dokusunu görünür kılar.
    Hiçbir kare kendi min/max değerine göre ayrı ölçeklenmez!
    """
    f = img_u8.astype(np.float32)
    lin = np.clip(f / max(hi_linear, 1.0), 0.0, 1.0)
    gam = np.power(np.clip(f / max(hi_gamma, 1.0), 0.0, 1.0), 0.5)
    return lin, gam


def run_stage2_prep(project_root: str | Path | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    dataset_root = ensure_dataset(root)

    df_split = pd.read_csv(root / "split.csv", dtype={"sequence": str})
    val_01 = sorted(df_split[(df_split["sequence"] == "01") & (df_split["split"] == "val")]["frame"].astype(int).tolist())
    val_02 = sorted(df_split[(df_split["sequence"] == "02") & (df_split["split"] == "val")]["frame"].astype(int).tolist())
    train_01 = sorted(df_split[(df_split["sequence"] == "01") & (df_split["split"] == "train")]["frame"].astype(int).tolist())
    train_02 = sorted(df_split[(df_split["sequence"] == "02") & (df_split["split"] == "train")]["frame"].astype(int).tolist())
    assert len(val_01) == 16 and len(val_02) == 16

    # Sabit gösterim üst sınırlarını YALNIZCA train karelerinden hesapla
    train_max_vals = []
    train_p995_vals = []
    for seq, flist in (("01", train_01), ("02", train_02)):
        for fi in flist:
            im = read_image_safe(frame_paths(dataset_root, seq, fi)["raw"])
            train_max_vals.append(float(im.max()))
            train_p995_vals.append(float(np.percentile(im, 99.5)))
    hi_linear = float(max(train_max_vals))  # 255.0
    hi_gamma = float(np.percentile(train_p995_vals, 90))

    rng = np.random.default_rng(SEED)
    pick_01 = sorted(int(x) for x in rng.choice(val_01, size=5, replace=False))
    pick_02 = sorted(int(x) for x in rng.choice(val_02, size=5, replace=False))

    # Her sekanstan 1'er etiketli TRAIN referans karesi seç
    ref_01_frame = int(rng.choice(train_01))
    ref_02_frame = int(rng.choice(train_02))

    combined = [("01", f) for f in pick_01] + [("02", f) for f in pick_02]
    perm = rng.permutation(len(combined))
    shuffled = [combined[int(i)] for i in perm]
    assert len(shuffled) == 10

    gallery_dir = root / "blind_gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)

    # 1) Etiketli TRAIN referans görseli (her sekanstan 1 örnek)
    fig_ref, axes_ref = plt.subplots(2, 2, figsize=(10.5, 9.8), dpi=170)
    for row_i, (seq, ref_f) in enumerate((("01", ref_01_frame), ("02", ref_02_frame))):
        im_r = read_image_safe(frame_paths(dataset_root, seq, ref_f)["raw"])
        lin, gam = make_dual_panel(im_r, hi_linear, hi_gamma)
        cls = SEQ_TO_CLASS[seq]
        axes_ref[row_i, 0].imshow(lin, cmap="gray", vmin=0, vmax=1)
        axes_ref[row_i, 0].set_title(
            f"REFERANS — Sekans {seq} (Sınıf {cls}) | train t{ref_f:03d}\n[Sol: Sabit Doğrusal Ölçek 0–{hi_linear:.0f}]",
            fontsize=9.5, fontweight="bold",
        )
        axes_ref[row_i, 1].imshow(gam, cmap="gray", vmin=0, vmax=1)
        axes_ref[row_i, 1].set_title(
            f"REFERANS — Sekans {seq} (Sınıf {cls}) | train t{ref_f:03d}\n[Sağ: Sabit Görünürlük Ölçeği γ=0.5]",
            fontsize=9.5, fontweight="bold",
        )
        axes_ref[row_i, 0].axis("off")
        axes_ref[row_i, 1].axis("off")
    fig_ref.suptitle(
        "AŞAMA 2 REFERANS ÖRNEKLERİ (Geliştirme Kümesinden Etiketli)\n"
        "Sekans 01 -> Sınıf 0   |   Sekans 02 -> Sınıf 1",
        fontsize=11.5, fontweight="bold",
    )
    fig_ref.tight_layout()
    ref_png = gallery_dir / "00_TRAIN_REFERANS_ORNEKLER.png"
    fig_ref.savefig(str(ref_png), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig_ref)

    # 2) Gizli anahtar (visual_key.csv), şablon (visual_predictions_TEMPLATE.csv) ve B01..B10 kör PNG'ler
    key_rows = []
    tpl_rows = []
    blind_imgs_cache = []

    for idx_b, (seq, f_idx) in enumerate(shuffled, start=1):
        bid = f"B{idx_b:02d}"
        key_rows.append({
            "blind_id": bid,
            "sequence": seq,
            "true_class": SEQ_TO_CLASS[seq],
            "frame": f_idx,
            "split": "val",
            "seed": SEED,
        })
        tpl_rows.append({
            "blind_id": bid,
            "predicted_class": "",
            "note": "",
        })

        im_b = read_image_safe(frame_paths(dataset_root, seq, f_idx)["raw"])
        lin, gam = make_dual_panel(im_b, hi_linear, hi_gamma)
        blind_imgs_cache.append((bid, lin, gam))

        fig_b, axes_b = plt.subplots(1, 2, figsize=(10.2, 5.0), dpi=160)
        axes_b[0].imshow(lin, cmap="gray", vmin=0, vmax=1)
        axes_b[0].set_title(f"{bid} — Sabit Doğrusal Ölçek [0–{hi_linear:.0f}]", fontsize=10, fontweight="bold")
        axes_b[1].imshow(gam, cmap="gray", vmin=0, vmax=1)
        axes_b[1].set_title(f"{bid} — Sabit Görünürlük Ölçeği (γ=0.5)", fontsize=10, fontweight="bold")
        axes_b[0].axis("off")
        axes_b[1].axis("off")
        fig_b.suptitle(f"Kör Görsel Tahmin Karesi: {bid}   (Tahmininiz: 0 = Sekans 01  veya  1 = Sekans 02)", fontsize=11, fontweight="bold")
        fig_b.tight_layout()
        fig_b.savefig(str(gallery_dir / f"{bid}.png"), dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig_b)

    # Toplu 10 kare özet paftası (kullanıcının tek ekranda rahatça karşılaştırabilmesi için)
    fig_all, axes_all = plt.subplots(5, 4, figsize=(14.0, 17.5), dpi=155)
    for idx_zero, (bid, lin, gam) in enumerate(blind_imgs_cache):
        r = idx_zero // 2
        c_base = (idx_zero % 2) * 2
        axes_all[r, c_base].imshow(lin, cmap="gray", vmin=0, vmax=1)
        axes_all[r, c_base].set_title(f"{bid} (Doğrusal)", fontsize=9.5, fontweight="bold")
        axes_all[r, c_base].axis("off")
        axes_all[r, c_base + 1].imshow(gam, cmap="gray", vmin=0, vmax=1)
        axes_all[r, c_base + 1].set_title(f"{bid} (γ=0.5)", fontsize=9.5, fontweight="bold")
        axes_all[r, c_base + 1].axis("off")
    fig_all.suptitle(
        "AŞAMA 2 — KÖR GÖRSEL TAHMİN GALERİSİ (B01–B10, Doğrulama Kümesinden Karışık 5+5 Kare)\n"
        "0 = Sekans 01   |   1 = Sekans 02   (Referans için 00_TRAIN_REFERANS_ORNEKLER.png dosyasına bakınız)",
        fontsize=11.5, fontweight="bold",
    )
    fig_all.tight_layout()
    overview_png = gallery_dir / "01_TUM_10_KOR_KARE_TOPLU.png"
    fig_all.savefig(str(overview_png), dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig_all)

    df_key = pd.DataFrame(key_rows)
    assert len(df_key) == 10
    assert df_key["true_class"].value_counts().to_dict() == {0: 5, 1: 5}
    df_key.to_csv(root / "visual_key.csv", index=False, encoding="utf-8")

    df_tpl = pd.DataFrame(tpl_rows)
    df_tpl.to_csv(root / "visual_predictions_TEMPLATE.csv", index=False, encoding="utf-8")

    # config.json içine yalnızca sızıntısız Aşama 2 meta bilgisini ekle (gizli eşleşmeyi ekleme!)
    update_config_json(root, {
        "stage2_blind_visual_test": {
            "seed": SEED,
            "n_val_per_sequence": 5,
            "total_blind_frames": 10,
            "train_reference_frames": {"01": ref_01_frame, "02": ref_02_frame},
            "fixed_display_hi_linear": hi_linear,
            "fixed_display_hi_gamma": round(hi_gamma, 3),
            "display_gamma": 0.5,
        }
    })

    print("[AŞAMA 2 HAZIRLIĞI TAMAMLANDI — GİZLİ ANAHTAR EKRANA YAZDIRILMADI]")
    print(f"  Train referans kareleri: Sekans 01 -> t{ref_01_frame:03d}, Sekans 02 -> t{ref_02_frame:03d}")
    print(f"  Referans görsel : {ref_png.relative_to(root).as_posix()}")
    print(f"  Toplu kör galeri: {overview_png.relative_to(root).as_posix()}")
    print("  Tekil kör PNG'ler: blind_gallery/B01.png .. blind_gallery/B10.png")
    print("  Doldurulacak şablon: visual_predictions_TEMPLATE.csv -> doldurup visual_predictions.csv olarak kaydediniz.")
    return {
        "train_ref_01": ref_01_frame,
        "train_ref_02": ref_02_frame,
        "hi_linear": hi_linear,
        "hi_gamma": hi_gamma,
    }


def verify_visual_predictions_gate(project_root: str | Path) -> dict:
    """
    A3 Kuralı — Kör Görsel Tahmin Kapısı:
    - YALNIZCA 'visual_predictions.csv' kabul edilir (TEMPLATE'e düşme YOKTUR!).
    - B01..B10 için tam 10 satır ve yalnızca {0, 1} tahminleri dolu olmalıdır; aksi halde Aşama 4 ve Aşama 8 başlamaz.
    - Doğrulanan dosyanın SHA-256 özeti config.json'a yazılır.
    """
    root = Path(project_root).resolve()
    pred_path = root / "visual_predictions.csv"
    if not pred_path.is_file():
        raise FileNotFoundError(
            f"KÖR GÖRSEL TAHMİN KAPISI (A3): '{pred_path}' bulunamadı! "
            "TEMPLATE dosyasına geri düşülmez. Aşama 4 metriklerine geçmeden önce blind_gallery/ "
            "altındaki B01..B10 karelerini inceleyip 10 adet 0/1 tahmininizi 'visual_predictions.csv' "
            "olarak kaydetmelisiniz."
        )

    df_usr = pd.read_csv(pred_path, keep_default_na=False)
    expected_ids = [f"B{i:02d}" for i in range(1, 11)]
    if "blind_id" not in df_usr.columns or "predicted_class" not in df_usr.columns:
        raise ValueError("visual_predictions.csv içinde 'blind_id' ve 'predicted_class' sütunları zorunludur!")
    if len(df_usr) != 10 or sorted(df_usr["blind_id"].astype(str).str.strip().tolist()) != expected_ids:
        raise ValueError(
            f"visual_predictions.csv tam olarak B01..B10 kimlikli 10 satır içermelidir (bulunan satır={len(df_usr)})."
        )

    raw_vals = df_usr["predicted_class"].astype(str).str.strip().tolist()
    if any(v not in ("0", "1", "0.0", "1.0") for v in raw_vals):
        raise ValueError(
            f"visual_predictions.csv içindeki 10 satırın tamamı 0 veya 1 olarak doldurulmalıdır! Bulunan: {raw_vals}"
        )

    vis_sha = sha256_file(pred_path)
    update_config_json(root, {
        "visual_predictions_sha256": vis_sha,
        "visual_predictions_verified_rows": 10,
    })
    return {"path": str(pred_path), "sha256": vis_sha, "n_rows": 10}


if __name__ == "__main__":
    run_stage2_prep()

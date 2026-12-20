"""
Ortak G/Ç, Sabitler, Deterministik Rastgelelik ve Türkçe Karakter Güvenli TIFF/PNG Okuyucular.
Öğrenci: Halil İbrahim Korkmaz (264327009)
SON_BES = '27009' -> SEED = 27009 + 2026 = 29035
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

STUDENT_NAME = "Halil İbrahim Korkmaz"
STUDENT_NO = "264327009"
SON_BES = "27009"
SEED = int(SON_BES) + 2026  # 29035
assert SON_BES == STUDENT_NO[-5:] and SEED == 29035

SEQ_TO_CLASS = {"01": 0, "02": 1}
DATASET_URL = "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip"

# Vize projesinde kullanılan kareler (örtüşme ve sızıntı denetimi için)
MIDTERM_FRAMES = {
    "01": {
        "midterm_dev": [34, 40, 48, 49, 69, 75, 76, 77, 90, 91],
        "midterm_val": [7, 10, 11, 24, 60],
    },
    "02": {
        "midterm_test": [44, 45, 46, 47, 48, 69, 70, 71, 72, 73, 85, 86, 87, 88, 89],
    },
}


def set_all_seeds(seed: int = SEED) -> np.random.Generator:
    """Tüm rastgelelik kaynaklarını (random, numpy ve varsa torch) aynı seed ile sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def assign_split(frame_idx: int) -> str:
    """Her iki sekansta ortak zaman blokları: test 0..16, val 22..37, train 43..91, kalanlar buffer."""
    if 0 <= frame_idx <= 16:
        return "test"
    if 22 <= frame_idx <= 37:
        return "val"
    if 43 <= frame_idx <= 91:
        return "train"
    if (17 <= frame_idx <= 21) or (38 <= frame_idx <= 42):
        return "buffer"
    raise ValueError(f"Geçersiz kare indeksi: {frame_idx}")


def ensure_dataset(project_root: str | Path) -> Path:
    """
    Fluo-N2DH-GOWT1 eğitim arşivini project_root/data/Fluo-N2DH-GOWT1 altında hazırlar.
    Yerelde üst klasördeki vize/data arşivini bulursa ağ indirmesi yapmadan oradan açar;
    hiçbir yerde yoksa resmî Cell Tracking Challenge adresinden indirir.
    Resmî yarışma test arşivi KESİNLİKLE kullanılmaz.
    """
    root = Path(project_root).resolve()
    target = root / "data" / "Fluo-N2DH-GOWT1"
    if (target / "01").is_dir() and (target / "02").is_dir():
        return target

    env_override = os.environ.get("FLUO_DATASET_ROOT")
    if env_override:
        ep = Path(env_override)
        if (ep / "01").is_dir() and (ep / "02").is_dir():
            return ep

    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Yerel ZIP adaylarını kontrol et
    zip_candidates = [
        data_dir / "Fluo-N2DH-GOWT1.zip",
        root.parent / "data" / "Fluo-N2DH-GOWT1.zip",
        root.parent / "vize" / "data" / "Fluo-N2DH-GOWT1.zip",
    ]
    zip_path = next((zp for zp in zip_candidates if zp.is_file()), None)
    if zip_path is None:
        zip_path = data_dir / "Fluo-N2DH-GOWT1.zip"
        print(f"[VERİ] Eğitim arşivi indiriliyor: {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, str(zip_path))

    print(f"[VERİ] Eğitim arşivi açılıyor: {zip_path} -> {data_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.startswith("Fluo-N2DH-GOWT1/") and ".." not in Path(member).parts:
                zf.extract(member, data_dir)

    assert (target / "01").is_dir() and (target / "02").is_dir(), f"Veri klasörü doğrulanamadı: {target}"
    return target


def frame_paths(dataset_root: Path, sequence: str, frame: int) -> dict[str, Path]:
    """Verilen sekans ('01'/'02') ve kare indeksi için ham, ST/SEG, GT/SEG ve GT/TRA yollarını döndürür."""
    assert sequence in ("01", "02"), f"Sekans metin olarak '01' veya '02' olmalı: {sequence!r}"
    i = int(frame)
    return {
        "raw": dataset_root / sequence / f"t{i:03d}.tif",
        "st": dataset_root / f"{sequence}_ST" / "SEG" / f"man_seg{i:03d}.tif",
        "gt": dataset_root / f"{sequence}_GT" / "SEG" / f"man_seg{i:03d}.tif",
        "tra": dataset_root / f"{sequence}_GT" / "TRA" / f"man_track{i:03d}.tif",
    }


# Kilit öncesi test referansı (GT/SEG, ST/SEG, GT/TRA; test kareleri 000..016) okuma koruması ve sayacı
_TEST_REF_READ_GUARD: dict[str, object] = {
    "active": False,
    "count": 0,
    "paths": [],
}


def enable_prelock_test_ref_guard(active: bool = True, reset: bool = True) -> None:
    """Kilit öncesi aşamalarda (Aşama 4 maske, Aşama 5, 6 ve 7-lock) test GT/ST/TRA okunmasını engeller."""
    _TEST_REF_READ_GUARD["active"] = bool(active)
    if reset:
        _TEST_REF_READ_GUARD["count"] = 0
        _TEST_REF_READ_GUARD["paths"] = []


def get_test_ref_read_count() -> int:
    return int(_TEST_REF_READ_GUARD["count"])  # type: ignore[arg-type]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_sequence_str_col(df: "object") -> "object":
    """CSV yazımı öncesinde varsa 'sequence' kolonunun metin ('01'/'02'/'Toplam') kalmasını zorunlu kılar (Görev 2)."""
    import pandas as _pd
    if isinstance(df, _pd.DataFrame) and "sequence" in df.columns:
        df["sequence"] = df["sequence"].map(
            lambda s: f"{int(s):02d}" if str(s).strip().isdigit() else str(s).strip()
        )
    return df


def read_csv_seq_str(path: str | Path, **kwargs):
    """Tüm CSV okumalarında sequence kolonunu metin ('01'/'02') ve 'NA' değerlerini metin olarak okur (Görev 2)."""
    import pandas as _pd
    p = Path(path)
    dt = dict(kwargs.pop("dtype", {}) or {})
    dt.setdefault("sequence", str)
    kwargs.setdefault("keep_default_na", False)
    return _pd.read_csv(p, dtype=dt, **kwargs)


def update_config_json(project_root: str | Path, updates: dict) -> dict:
    """
    config.json dosyasını sıfırdan ezmek yerine mevcut anahtarları koruyarak (deep-merge) günceller (A1).
    """
    cfg_path = Path(project_root).resolve() / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = {}

    def _merge(dst: dict, src: dict) -> dict:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                _merge(dst[k], v)
            else:
                dst[k] = v
        return dst

    _merge(cfg, updates)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


def _check_test_ref_guard_on_read(p: Path) -> None:
    name_low = p.stem.lower()
    if name_low.startswith("man_seg") or name_low.startswith("man_track"):
        digits = "".join(ch for ch in name_low if ch.isdigit())
        if digits:
            f_idx = int(digits[-3:])
            if assign_split(f_idx) == "test":
                _TEST_REF_READ_GUARD["count"] = int(_TEST_REF_READ_GUARD["count"]) + 1  # type: ignore[arg-type]
                paths_list = _TEST_REF_READ_GUARD["paths"]
                if isinstance(paths_list, list):
                    paths_list.append(str(p))
                if bool(_TEST_REF_READ_GUARD["active"]):
                    raise RuntimeError(
                        f"KİLİT ÖNCESİ TEST REFERANSI OKUMA İHLALİ: '{p}' kilit (LOCK.json) "
                        f"oluşturulmadan önce okunamaz!"
                    )


def read_image_safe(path: str | Path) -> np.ndarray:
    """Türkçe karakterli Windows yollarında güvenli 2B TIFF/PNG okuma (OpenCV cv2.imread kullanılmaz)."""
    p = Path(path)
    _check_test_ref_guard_on_read(p)
    if not p.is_file():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {p}")
    if p.suffix.lower() in (".tif", ".tiff"):
        try:
            arr = tifffile.imread(str(p))
        except Exception:
            with Image.open(p) as im:
                arr = np.asarray(im)
    else:
        with Image.open(p) as im:
            arr = np.asarray(im)
    assert arr.ndim == 2, f"2B gri/etiket görüntüsü bekleniyordu, bulunan: {arr.shape} ({p})"
    return np.ascontiguousarray(arr)


def save_mask_png(path: str | Path, binary_mask: np.ndarray) -> None:
    """İkili maskeyi (0 arka plan, 255 ön plan) uint8 PNG olarak kaydeder."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    u8 = (binary_mask > 0).astype(np.uint8) * 255
    Image.fromarray(u8).save(str(p))


def save_label_tiff(path: str | Path, label_map: np.ndarray) -> None:
    """Nesne etiket haritasını (0 arka plan, 1..K çekirdek kimlikleri) uint16 TIFF olarak kaydeder."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(p), np.asarray(label_map, dtype=np.uint16))

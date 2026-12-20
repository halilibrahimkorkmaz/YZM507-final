"""
Colab / Yerel U-Net Çıktı Doğrulayıcı (A5 Protokol Kuralı):
U-Net eğitimi YALNIZCA uyarlanmış UNet_Starter.ipynb ile çalıştırılır ve üretilen
UNet_final_29035.zip arşivi (veya açılmış içeriği) unet_output/ altından okunur.
Kopya eğitim döngüsü A5 kuralı uyarınca kaldırılmıştır; unet_output/ altında
UNet_Starter.ipynb çıktısı yoksa net hata mesajıyla durur.
"""

from __future__ import annotations

from pathlib import Path

from src.io_utils import SEED


def ensure_unet_outputs_or_train_on_colab(
    project_root: str | Path,
    allow_train_if_missing: bool = False,
) -> Path:
    if allow_train_if_missing:
        raise RuntimeError(
            "A5 PROTOKOL KURALI: AUTO_TRAIN_UNET_ON_COLAB_IF_MISSING=False olmalıdır. "
            "Kopya U-Net eğitim kodu devre dışı bırakılmıştır; lütfen eğitimi uyarlanmış "
            "UNet_Starter.ipynb defteri ile çalıştırıp UNet_final_29035.zip çıktısını "
            "unet_output/ klasörüne koyunuz."
        )

    root = Path(project_root).resolve()
    from src.stage4_segmentation_eval import locate_and_extract_unet_bundle

    try:
        return locate_and_extract_unet_bundle(root)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"U-Net çıktısı bulunamadı ({root / 'unet_output'}). "
            f"Lütfen önce uyarlanmış UNet_Starter.ipynb (SON_BES='27009', PILOT=False) defterini "
            f"Colab GPU'da çalıştırıp indirilen 'UNet_final_{SEED}.zip' dosyasını "
            f"'{root / 'unet_output'}' klasörüne yerleştiriniz."
        ) from exc

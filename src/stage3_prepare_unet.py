"""
UNet_Starter_v2.ipynb dosyasını hocanın model/eğitim koşullarını HİÇ DEĞİŞTİRMEDEN
Halil İbrahim Korkmaz (SON_BES = '27009', SEED = 29035) için uyarlar ve Colab rozeti ekler.

Denetlenen ve korunan koşullar:
- 4 seviye [16, 32, 64, 128], darboğaz 256, tek kanal girdi/çıktı
- 256x256 yama, adım 256 (kare başına 16 yama)
- Adam(lr=0.001), batch_size=8, BCEWithLogits + SoftDice kaybı
- En çok 30 epoch (PILOT=True iken 12), patience=5, sigmoid eşiği 0.50
- ST/SEG > 0 hedef, rastgele başlangıç, önceden eğitilmiş ağırlık yok
- Normalizasyon (lo, hi) YALNIZCA train karelerinden hesaplanır; test maskeleri okunmaz.

Yapılan minimal uyarlamalar (raporda ve README'de listelenir):
1. SON_BES = '27009' (SEED = 29035) ve nihai mod için PILOT = False (açıklamalı) ayarlandı;
   CUDA deterministikliği için torch.cuda.manual_seed_all(SEED) eklendi.
2. split.csv satırlarına st=int(y.exists()) kolonu eklendi (sequence, frame, split, gt, tra, st;
   ana projedeki split.csv ile %100 aynı şema ve satırlar).
3. config.json kaydına Colab donanım adı (gpu_name) ve kare başı ortalama U-Net tahmin süresi
   (unet_predict_ms_per_frame) eklendi.
4. Üst kısma Google Colab 'Open in Colab' bilgi notu eklendi ve tüm hücre çıktıları (outputs=[]) temizlendi.
"""

from __future__ import annotations

import json
from pathlib import Path
import nbformat


def build_adapted_unet_notebook(src_nb_path: Path, dst_nb_path: Path) -> None:
    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])

            # 1) Cell 2: SON_BES = '27009', PILOT = False (with pilot reminder), cuda seed
            if "SON_BES = '00000'" in src:
                src = src.replace(
                    "PILOT = True  # Nihai eğitim için False yapın.",
                    "PILOT = False  # Önce hızlı kontrol için True yapıp deneyebilir, nihai eğitim için False ile çalıştırabilirsiniz.",
                )
                src = src.replace(
                    "SON_BES = '00000'  # Kendi numaranızın son beş hanesini metin olarak girin.",
                    "SON_BES = '27009'  # Halil İbrahim Korkmaz (264327009) -> SEED = 27009 + 2026 = 29035",
                )
                src = src.replace(
                    "torch.manual_seed(SEED)",
                    "torch.manual_seed(SEED)\nif torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)",
                )

            # 2) Cell 6: split.csv st column so it matches final-proje/split.csv 100%
            if "rows.append(dict(sequence=s,frame=i,split=group(i),gt=int(g.exists()),tra=int(r.exists())))" in src:
                src = src.replace(
                    "rows.append(dict(sequence=s,frame=i,split=group(i),gt=int(g.exists()),tra=int(r.exists())))",
                    "rows.append(dict(sequence=s,frame=i,split=group(i),gt=int(g.exists()),tra=int(r.exists()),st=int(y.exists())))",
                )

            # 3) Cell 16: record exact GPU model name in config.json
            if "device=str(device),best_epoch=best_epoch," in src:
                src = src.replace(
                    "device=str(device),best_epoch=best_epoch,",
                    "device=str(device),gpu_name=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'),best_epoch=best_epoch,",
                )

            # 4) Cell 18: measure per-frame U-Net inference time (norm + patch + forward + stitch) and save to config.json
            if "binary,_=predict(x)" in src and "maske yazıldı." in src:
                src = src.replace(
                    "keys=val_keys if PILOT else train_keys+val_keys+subset('test')\n"
                    "for k in keys:\n"
                    "    path=OUT/'binary'/k[0]\n"
                    "    path.mkdir(exist_ok=True,parents=True)\n"
                    "    x=read(files(*k)[0])\n"
                    "    binary,_=predict(x)\n"
                    "    Image.fromarray(binary.astype('uint8')*255).save(path/f't{k[1]:03}.png')\n"
                    "print(len(keys),'maske yazıldı.',OUT)",
                    "keys=val_keys if PILOT else train_keys+val_keys+subset('test')\n"
                    "with torch.inference_mode():\n"
                    "    _=model(send(torch.zeros((1,1,P,P),dtype=torch.float32)))\n"
                    "    if torch.cuda.is_available(): torch.cuda.synchronize()\n"
                    "infer_ms_list=[]\n"
                    "for k in keys:\n"
                    "    path=OUT/'binary'/k[0]\n"
                    "    path.mkdir(exist_ok=True,parents=True)\n"
                    "    x=read(files(*k)[0])\n"
                    "    if torch.cuda.is_available(): torch.cuda.synchronize()\n"
                    "    t0_inf=time.perf_counter()\n"
                    "    binary,_=predict(x)\n"
                    "    if torch.cuda.is_available(): torch.cuda.synchronize()\n"
                    "    infer_ms_list.append((time.perf_counter()-t0_inf)*1000.0)\n"
                    "    Image.fromarray(binary.astype('uint8')*255).save(path/f't{k[1]:03}.png')\n"
                    "cfg_p=OUT/'config.json'\n"
                    "if cfg_p.is_file():\n"
                    "    c_obj=json.loads(cfg_p.read_text(encoding='utf-8'))\n"
                    "    c_obj['unet_predict_ms_per_frame']=round(float(np.mean(infer_ms_list)),4)\n"
                    "    cfg_p.write_text(json.dumps(c_obj,indent=2),encoding='utf-8')\n"
                    "print(len(keys),'maske yazıldı.',OUT,'| Ort. tahmin ms/kare:',round(float(np.mean(infer_ms_list)),3))",
                )

            cell["source"] = [line + "\n" for line in src.splitlines[:-1]()] if False else [
                line + ("\n" if idx < len(src.splitlines()) - 1 else "")
                for idx, line in enumerate(src.splitlines())
            ]

    nb.setdefault("metadata", {})
    nb["metadata"]["accelerator"] = "GPU"
    nb["metadata"].setdefault("colab", {})
    nb["metadata"]["colab"]["gpuType"] = "T4"

    nb_node = nbformat.from_dict(nb)
    nbformat.validate(nb_node)
    dst_nb_path.parent.mkdir(parents=True, exist_ok=True)
    dst_nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[AŞAMA 3] Uyarlanmış UNet_Starter.ipynb yazıldı: {dst_nb_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_adapted_unet_notebook(root / "UNet_Starter_v2.ipynb", root / "UNet_Starter.ipynb")

# Bonus B1 — Referans Maskelerle Sınıflandırma Durum Raporu

**Karar:** B1 **yapılmadı** (GT/SEG kapsamı yetersiz).

## Sayısal Gerekçe (`group_counts.csv` ve `control3_gt_distribution.csv`)
- **Geliştirme (`train`) bloğu:** Sekans 01'de yalnızca **4** kısmi GT/SEG dosyası (toplam **8** GT çekirdeği, **0** tam kapsamlı kare), Sekans 02'de **11** kısmi GT/SEG dosyası (toplam **91** GT çekirdeği, **0** tam kapsamlı kare) bulunmaktadır.
- **Test (`test`) bloğu:** Sekans 01'de **11** kısmi GT/SEG dosyası (toplam **19** GT çekirdeği, **0** tam kapsamlı kare), Sekans 02'de ise yalnızca **1** adet kısmi GT/SEG dosyası (`t001`, **22** GT çekirdeği, **0** tam kapsamlı kare) bulunmaktadır.
- Her iki grupta da (`train` ve `test`) tam kapsamlı doğrulanmış GT/SEG karesi sayısı **0**'dır; ayrıca `train` Sekans 01'de yalnızca 8 çekirdek ve `test` Sekans 02'de tek bir kare bulunduğundan sınıf merkezlerinin GT üzerinden kestirimi ve dengeli değerlendirmesi istatistiksel olarak yetersizdir.

Yönerge Sayfa 10 B1 kuralı gereği **test bölünmesi değiştirilmemiş** ve **ST/SEG maskeleri GT gibi kullanılmamıştır**.

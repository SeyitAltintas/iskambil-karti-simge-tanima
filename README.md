# İskambil Kartı Simge Tanıma (Klasik Görüntü İşleme)

Üniversite **Görüntü İşleme** dersi projesi. İskambil kartı görüntülerinden simgeyi (`hearts`, `diamonds`, `spades`, `clubs`) yalnızca **klasik görüntü işleme yöntemleriyle** tanır.

**Kullanılan yöntemler:** HSV renk uzayı, uyarlamalı/Otsu eşikleme, morfolojik açma-kapama, kontur analizi (`RETR_CCOMP`), dışbükey zarf (`convexHull`), dışbükeylik kusurları (`convexityDefects`), `approxPolyDP`, `minAreaRect`, Hu momentleri, radyal mesafe profili ve yerel tepe sayısı.  
**Kullanılmayanlar:** Derin öğrenme, `sklearn`, YOLO veya hazır sınıflandırıcı yoktur; tüm karar kuralları ve eşikler elle belirlenmiştir.

---

## Yöntem Özeti

1. **Vazgeçilen yöntem (sabit köşe ROI):** İlk incelemede kartların eğik, elde tutulan veya arka planlı olabildiği görüldü (`ciktilar/a2_roi_20kart.png`). Sabit köşe ROI'si 20 rastgele kartın ~9'unda simgeyi ıskaladığı için bırakıldı.
2. **Aday blob + grup seçimi:** Tüm kartta kırmızı (`H ≤ 10` veya `H ≥ 170`, `S ≥ 110`, `V ≥ 60`) ve koyu (`V ≤ clip(0.6 * medyan(V), 80, 140)`) maskeleri birleştirilir. Kenara değen büyük zemin konturlarının iç delikleri de aday olarak alınır (`RETR_CCOMP`). Alan, en/boy oranı ve `solidity ≥ 0.70` filtresinden sonra benzer alanlı (`±%35`) en güçlü tekrar eden grup (`n² × ortalama alan`) seçilir.
3. **Dönmeye dayanıklı özellikler ve karar:** Seçilen grubun medyan özellikleri hesaplanır.
   - **Güven kontrolü:** Grup en az 2 blob içerip alan CV ≤ 0.225 ve solidity std ≤ 0.06 ise karar verilir; tek bloblu gruplarda (as kartları) sıkı alan/solidity şartı aranır. Aksi hâlde `"emin degil"` döner.
   - **Renk:** Blob içi kırmızı piksel oranı ≥ 0.5 → kırmızı grup (`hearts`/`diamonds`), değilse siyah grup (`spades`/`clubs`).
   - **Şekil (kırmızı):** `hu3 > 3.33`, `tepe_say > 3.0`, `dikdortgen > 0.759` ölçütlerinden ≥1 tanesi sağlanırsa `diamonds`, değilse `hearts`.
   - **Şekil (siyah):** `kusur_say > 3.5`, `cevre_oran > 1.131`, `kose > 11` ölçütlerinden ≥2 tanesi sağlanırsa `clubs`, değilse `spades`.
4. **Bağımsız telefon fotoğrafı önişlemesi (`playing-cards-master`):** `V - 2*S` beyazlık skoru üzerinde Otsu + morfoloji + `approxPolyDP`/`minAreaRect` + `cv2.warpPerspective` ile kart 224×224'e gerdirilir.

---

## Kaggle TEST Sonuçları (donuk eşikler, tek çalıştırma)

| Grup | Kart | Karar | Doğru | Kapsama | Karar verilenlerde doğruluk | Uçtan uca |
|---|---:|---:|---:|---:|---:|---:|
| **GENEL** | 260 | 191 | 164 | %73,46 | **%85,86** | %63,08 |
| **Sayılı (2–10)** *(ana ölçüt)* | 180 | 141 | 127 | %78,33 | **%90,07** | %70,56 |
| As *(güvenilmez, n<30)* | 20 | 15 | 12 | %75,00 | %80,00 | %60,00 |
| Resim kartları (J, Q, K) | 60 | 35 | 25 | %58,33 | %71,43 | %41,67 |

Tüm grafikler ve ham JSON/CSV çıktıları [`ciktilar/`](ciktilar/) klasöründedir.

---

## Kurulum ve Çalıştırma

1. Bağımlılıkları kurun:
   ```bash
   pip install -r requirements.txt
   ```
2. Veri setlerini proje köküne indirin (büyük oldukları için repoya dahil edilmemiştir):
   - **Kaggle Cards Image Dataset Classification** → `archive/` (`train/`, `valid/`, `test/` klasörleri)
   - **dip-course/playing-cards** → `playing-cards-master/img/`
3. Kodu çalıştırın (VS Code / Jupyter'de `# %%` hücreleri hâlinde veya doğrudan):
   ```bash
   python kart_simge_tanima.py
   ```
   *(TEST kümesini ilk kez çalıştırmak için `TEST_CALISTIR=1` ortam değişkeni gerekir.)*

# İskambil Kartı Simge Tanıma (Klasik Görüntü İşleme)

Üniversite **Görüntü İşleme** dersi projesi. İskambil kartı görüntülerinden simgeyi (`hearts`, `diamonds`, `spades`, `clubs`) yalnızca **klasik görüntü işleme yöntemleriyle** tanır.

**Kullanılan yöntemler:** HSV renk uzayı, uyarlamalı/Otsu eşikleme, morfolojik açma-kapama, kontur analizi (`RETR_CCOMP`), dışbükey zarf (`convexHull`), dışbükeylik kusurları (`convexityDefects`), `approxPolyDP`, `minAreaRect`, Hu momentleri, radyal mesafe profili ve yerel tepe sayısı, perspektif dönüşümü (`cv2.warpPerspective`).  
**Kullanılmayanlar:** Derin öğrenme, `sklearn`, YOLO veya hazır sınıflandırıcı yoktur; tüm karar kuralları ve eşikler elle belirlenmiştir.

Proje sade bir **beş modül** yapısındadır:
- **[`cekirdek.py`](cekirdek.py)** (~330 satır): Donmuş takım tanıma algoritması (`ESIKLER`, `KART_BULMA`, aday bulma, özellikler, `takim_oyla`, kart kesme).
- **[`rutbe.py`](rutbe.py)** (~150 satır): Donmuş rütbe tanıma algoritması (`ESIKLER_RUTBE`: `A`, `2..10`, `RESIM`) ve `tam_kart_tahmin`.
- **[`arayuz.py`](arayuz.py)** (~115 satır): Dosya seçme butonlu sade masaüstü arayüzü (`tkinter`: tek tıkla kart yükleme, kesme aç/kapa ve 4 panelli Debug).
- **[`demo.py`](demo.py)** (~155 satır): Komut satırından tek kart görsel deneme ve `--debug` 4 panelli sunum CLI'si.
- **[`deneyler.ipynb`](deneyler.ipynb)** / **[`deneyler.py`](deneyler.py)** (~110 satır, 7 hücre): `cekirdek.py` ve `rutbe.py` modüllerini içe aktararak Kaggle VALID/TEST, bağımsız `playing-cards-master` ve `kendi_kartlarim` değerlendirmelerini çalıştırır.

---

## Yöntem Özeti

1. **Vazgeçilen yöntem (sabit köşe ROI):** İlk incelemede kartların eğik, elde tutulan veya arka planlı olabildiği görüldü (`ciktilar/grafikler/takim/a2_roi_20kart.png`). Sabit köşe ROI'si, 20 rastgele kartın görsel incelemesinde yaklaşık yarısında simgeyi ıskaladığı için bırakıldı (sayısal ölçüm yoktur).
2. **Aday blob + grup seçimi:** Tüm kartta kırmızı (`H ≤ 10` veya `H ≥ 170`, `S ≥ 110`, `V ≥ 60`) ve koyu (`V ≤ clip(0.6 * medyan(V), 80, 140)`) maskeleri birleştirilir. Kenara değen büyük zemin konturlarının iç delikleri de aday olarak alınır (`RETR_CCOMP`). Alan (`40–12000 px²`), en/boy oranı (`≤ 2.2`) ve `solidity ≥ 0.70` filtresinden sonra benzer alanlı (`±%35`) en güçlü tekrar eden grup (`n² × ortalama alan`) seçilir.
3. **Dönmeye dayanıklı özellikler ve karar (`ESIKLER` dondurulmuş):**
   - **Güven kontrolü:** Grup `≥ 2` blob içerip alan CV ≤ 0.225 ve solidity std ≤ 0.06 ise karar verilir; tek bloblu gruplarda sıkı şartlar (`2500 ≤ alan ≤ 12000`, `solidity ≥ 0.80`, resmin en büyük adayı) aranır. Aksi hâlde `"emin degil"` döner.
   - **Renk:** Blob içi kırmızı piksel oranı ≥ 0.5 → kırmızı grup (`hearts`/`diamonds`), değilse siyah grup (`spades`/`clubs`).
   - **Şekil (kırmızı):** `hu3 > 3.33`, `tepe_say > 3.0`, `dikdortgen > 0.759` ölçütlerinden ≥1 tanesi → `diamonds`, değilse `hearts`.
   - **Şekil (siyah):** `kusur_say > 3.5`, `cevre_oran > 1.131`, `kose > 11` ölçütlerinden ≥2 tanesi → `clubs`, değilse `spades`.
4. **Bağımsız telefon fotoğrafı önişlemesi (`playing-cards-master`, `KART_BULMA` dondurulmuş):** `V - 2*S` beyazlık skoru üzerinde Otsu + morfoloji + kademeli `approxPolyDP` (`0.02..0.06`) → `convexHull` → `minAreaRect` + gerekirse 2. geçiş + `cv2.warpPerspective` ile kart 224×224'e gerdirilir.

---

## Değerlendirme Sonuçları (donuk eşikler, tek çalıştırma)

### Kaggle TEST (260 kart) vs Bağımsız DEĞERLENDİRME (`playing-cards-master`, 156 kart)

| Ölçüt | Kaggle TEST (260) | Bağımsız DEĞERLENDİRME (156) |
|---|---:|---:|
| Kart bulunma oranı | — *(hazır 224×224)* | **%100,00** (156/156) |
| Genel kapsama | %73,46 (191/260) | %65,38 (102/156) |
| Genel doğruluk *(karar verilenlerde)* | %85,86 (164/191) | **%94,12** (96/102) |
| Genel uçtan uca doğruluk | %63,08 (164/260) | %61,54 (96/156) |
| **Sayılı kartlar doğruluk** *(ana ölçüt)* | **%90,07** (127/141) | **%100,00** (79/79) |
| Sayılı kartlar kapsama / uçtan uca | %78,33 / %70,56 | %73,15 / %73,15 |
| As kartları doğruluk *(n<30, GÜVENİLMEZ)* | %80,00 (12/15) | %85,71 (6/7) |
| Resim kartları (J, Q, K) doğruluk | %71,43 (25/35) | %68,75 (11/16, *n<30*) |
| `>=2 blob` kararı doğruluk | %85,31 (151/177) | %95,92 (94/98) |
| `tek blob` kararı doğruluk *(n<30)* | %92,86 (13/14) | %50,00 (2/4) |

### Kendi Kartlarım (`n=5`, gözlem amaçlı — istatistiksel olarak güvenilmez)
İki önişleme ayrı ayrı gösterilir; hangisinin seçileceğine sonuca bakarak karar verilmemiştir.

| Önişleme | Karar | Karar verilenlerde doğru | Uçtan uca |
|---|---:|---:|---:|
| (1) Dolgulu küçültme (oran korunur) | 5/5 | 3/5 | 3/5 |
| (2) Kart bul + kareye gerdir (`karti_kes_224`) | 2/5 | 2/2 | 2/5 |

(2) yönteminde 3 fotoğrafta kart bulunamadı: beyazlık skoru + Otsu bu fotoğraflarda (açık renkli arka plan) tüm resmi tek kontur yaptı (en büyük kontur alan oranı 0,994–0,998; kabul aralığı 0,05–0,75).
Görsel: [`ciktilar/grafikler/takim/g_kendi_kartlarim_uc_onisleme.png`](ciktilar/grafikler/takim/g_kendi_kartlarim_uc_onisleme.png), ham sonuç: [`ciktilar/veriler/sonuc_kendi_kartlarim_uc_onisleme.json`](ciktilar/veriler/sonuc_kendi_kartlarim_uc_onisleme.json).

---

## Sınırlar ve Bilinen Hatalar

- **Resim kartları (J, Q, K):** Figür içindeki elbise/yüz/süs desenleri pip grubunun önüne geçtiği için en zayıf gruptur (%68–%71).
- **Tek blob (as) kuralı:** Mutlak alan sınırları (`2500–12000 px²`) desteye göre değişir; ayrıca süslü maça aslarında iç desen konturu girintili yapabilir.
- **Kapsama–doğruluk ödünleşimi:** Güven filtresi doğruluğu yükseltir ama kartların %27–%35'inde `"emin degil"` döner (bağımsız testte `spades` kapsaması %39,02).
- **Standart dışı renk/dokular:** Siyah zeminde beyaz/mavi/altın pip'li veya aşırı dokulu/yıpranmış parşömen kartlar renk ve şekil hatası üretir.
- **Düşük çözünürlükte maça–sinek:** Küçük köşe sineklerinde yaprak girintileri bulanıklaşabilir.

---

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
# En pratik kullanım — dosya seçme butonlu masaüstü penceresi:
python arayuz.py

# Tüm değerlendirmeleri çalıştırmak için:
python deneyler.py

# Tek bir kart fotoğrafını hemen denemek için:
python demo.py "C:\Users\seyit\Desktop\kendi_kartlarim\clubs\clubs_1.jpg"

# Masa üstü telefon fotoğrafı için (--kes önce kartı bulup 224x224'e keser):
python demo.py "playing-cards-master\img\cards-[H7]-002.jpg" --kes

# Sunum / hata ayıklama için 4 panelli görsel özet (--debug):
python demo.py "playing-cards-master\img\cards-[S7]-002.jpg" --kes --debug
```

*(Önbelleksiz ilk çalıştırma için `TEST_CALISTIR=1` ve `F_DEG_CALISTIR=1` ortam değişkenleri gerekir.)*

---

## Veri Setleri ve Atıflar

Veri dosyaları **repoya dahil değildir** (`.gitignore`: `archive/`, `playing-cards-master/`, `*.pkl`); kendiniz indirip proje köküne koyun.

- **Kaggle — Cards Image Dataset Classification** (hesap/yazar: `gpiosenka`): https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification — lisans: **CC0: Public Domain** (Kaggle veri seti sayfasında doğrulandı). → `archive/` (`train/`, `valid/`, `test/`)
- **dip-course/playing-cards**: https://github.com/dip-course/playing-cards — bu depo **lordloh/playing-cards** deposunun fork'udur (https://github.com/lordloh/playing-cards). Her iki depoda da GitHub'da tanımlı bir lisans yoktur; yazar README'de veri setini kullananların depoyu anmasını ister, bu yüzden burada atıf yapılmıştır. → `playing-cards-master/img/`
- **Görsellerle ilgili not:** `ciktilar/` içindeki grafiklerde bu veri setlerinden küçük kesitler vardır. Kaggle görselleri CC0 olduğu için sorun yoktur. `playing-cards-master` fotoğraflarının lisansı belirtilmemiştir; bu nedenle onlardan alınan küçük önizlemeler (`f1_*`, `f2_*`, `f4_*`, `f_deg_yanlis_*`) yalnızca akademik değerlendirme amacıyla, atıfla ve veri dosyalarının kendisi paylaşılmadan eklenmiştir. Yazar talep ederse bu görseller kaldırılacaktır.

---

## Rütbe Tanıma (`rutbe.py` — A, 2..10, RESIM)

Takım pipeline'ına (`cekirdek.py`, `ESIKLER`, `KART_BULMA`) dokunmadan ayrı bir **`rutbe.py`** modülü eklendi (`ESIKLER_RUTBE` v2 dondurulmuş, yerel tag `v2-rutbe-dondurulmus`).
- **Yöntem:** Kapamasız `3×3` morfolojik açma (köşe pip'inin ana pip'e yapışmasını önler), grup medyanına göre köşe ayıklama, merkez Canny kenar yoğunluğu ile `RESIM` (`>= 0,21`) / `rutbe emin degil` (`[0,06, 0,21)`) / sayılı-As (`< 0,06`) ayrımı. J/Q/K ayrımı yoktur.
- **Revizyon notu:** v1 DOĞRULAMA-B (%68,42) ve `valid` (%68,03) kapısında kaldı; yalnızca DOĞRULAMA-B yanlışlarına bakılarak v2 donduruldu (`valid` v1 sonuçlarını önceden görmüştü). v2 kapıyı geçti: DOĞRULAMA-B sayılı %77,01 (kap %64,93), `valid` sayılı %79,49 (kap %65,00).
- **Final (Faz 1'de görülmemiş kartlar, `ciktilar/veriler/g2_f2_final_sonuc.json`):**
  - **Kaggle TEST (`N=245`):** Rütbe kapsama %74,29, karar verilenlerde **%79,12** (sayılı %71,19, RESİM %98,18), uçtan uca %58,78. Tam kart (takım+rütbe): ikisi kararlıda **%69,59** (103/148), kısmi %20,41, uçtan uca **%42,04**.
  - **Bağımsız `f_deg` (`N=133`):** Rütbe kapsama %79,70, karar verilenlerde **%73,58** (sayılı %66,67, RESİM %100,00), uçtan uca %58,65. Tam kart: ikisi kararlıda **%63,41** (52/82), kısmi %27,82, uçtan uca **%39,10**. Kart düzeyi (52 kart): rütbe %88,89 (32/36, uçtan uca %61,54), tam kart uçtan uca %38,46.
- **Tek kart demo:** `python demo.py "<resim>" [--kes] [--debug]` artık `"Karo 7"`, `"Sinek As"`, `"Maça (resim kartı)"`, `"Karo emin değil"` şeklinde Türkçe tam kart çıktısı verir (`--debug` ile maske, Canny ve özellik özeti 4 panelde gösterilir).
- **v3 Geliştirmeleri:** Resim kartı köşe iş birliği + dar yan şerit yedeği (`tam_kart_tahmin`, `yan_serit_filtre`), `grup tutarsiz` kapamasız yedeği, merkez-yakınlık As kuralı (`tek_merkez_as_bul`), açık zemin Canny kart bulma yedeği ve Canny öncesi `bilateralFilter` eklendi. Kümülatif tam kart uçtan uca doğruluğu: **Kaggle VALID %55,4** (kararlıda %80,0), **Kaggle TEST %49,2** (kararlıda %70,3; takım uçtan uca **%70,4**), **bağımsız `f_deg` %55,8** (kararlıda %75,0; takım doğruluk **%97,8**, uçtan uca **%86,5**).

---

## Dosya Haritası

```
.
├── cekirdek.py                 # Donmuş takım tanıma + kart kesme (saf algoritma)
├── rutbe.py                    # Donmuş rütbe tanıma (A, 2..10, RESIM) + tam_kart_tahmin
├── arayuz.py                   # Dosya seçme butonlu sade masaüstü arayüzü (tkinter)
├── demo.py                     # Tek kart CLI + --debug 4 panelli sunum görselleştirmesi
├── deneyler.py / .ipynb        # VALID, TEST, bağımsız f_deg ve kendi_kartlarim değerlendirmesi
├── README.md / requirements.txt
└── ciktilar/
    ├── grafikler/takim/        # 14 temel takım grafiği (ROI, aday, özellik, eğri, TEST, bağımsız, kendi)
    ├── grafikler/rutbe/        # 8 temel rütbe grafiği (spades mekanizma, RESİM, matris/bar, 20 kart demo, 6 yanlış)
    └── veriler/                # Tüm ham JSON ve CSV sonuç dosyaları (yerel *.pkl önbellekleri .gitignore'da)
```

- **`v1` çıktıları (`*_v1.*`):** Kapıda kalan ilk rütbe sürümünün sonuçları, `v1 → v2` revizyon farkını şeffaf biçimde belgelemek için saklanmıştır.

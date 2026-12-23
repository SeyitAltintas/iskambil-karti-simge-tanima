# İskambil Kartı Simge ve Rütbe Tanıma — Proje Raporu

## Sonuç Özeti

Bu projede derin öğrenme veya hazır sınıflandırıcı kullanmadan, yalnızca klasik görüntü işleme yöntemleriyle (`cekirdek.py` + `rutbe.py`) iskambil kartından **takım** (4 sınıf) ve **rütbe** (11 sınıf: `A`, `2..10`, `RESIM`) tahmin edilmiştir. Sistem emin olmadığı kartlarda `"emin degil"` / `"rutbe emin degil"` diyerek karar vermekten kaçınır; bu nedenle sonuçlar her zaman kapsama, karar verilenlerde doğruluk ve uçtan uca doğruluk olarak birlikte verilmiştir. **Tam kart (takım ve rütbe birlikte)** düzeyinde sistem **karar verdiği kartların yaklaşık %65–%70'inde doğru** (Kaggle TEST görülmemiş `%69,59`, bağımsız `%63,41`), **tüm kartlar paydada alındığında (uçtan uca) ise yaklaşık %40'ında doğru** (Kaggle TEST `%42,04`, bağımsız `%39,10`) sonuç verir. Takım tek başına karar verilenlerde `%85,86–%94,12` (uçtan uca `%61,54–%63,08`), rütbe tek başına karar verilenlerde `%73,58–%79,12` (uçtan uca `%58,65–%58,78`) bandındadır.

### Ana Tablo (Görülmemiş Kartlar, %95 Wilson Güven Aralıklı)

| Görev / Küme | Grup | Kapsama [%95 Wilson] | Karar Verilenlerde Doğruluk [%95 Wilson] | Uçtan Uca Doğruluk [%95 Wilson] | Kaynak |
|---|---|---:|---:|---:|---|
| **Takım** — Kaggle TEST (N=260) | GENEL | %73,46 [67,8–78,5] (191/260) | %85,86 [80,2–90,1] (164/191) | %63,08 [57,1–68,7] (164/260) | `sonuc_test.json` |
| **Takım** — Kaggle TEST (N=180) | Sayılı (2–10) | %78,33 [71,8–83,7] (141/180) | %90,07 [84,0–94,0] (127/141) | %70,56 [63,5–76,7] (127/180) | `sonuc_test.json` |
| **Takım** — Bağımsız `f_deg` (N=156) | GENEL | %65,38 [57,6–72,4] (102/156) | %94,12 [87,8–97,3] (96/102) | %61,54 [53,7–68,8] (96/156) | `sonuc_f_deg.json` |
| **Takım** — Bağımsız `f_deg` (N=108) | Sayılı (2–10) | %73,15 [64,1–80,6] (79/108) | %100,00 [95,4–100,0] (79/79) | %73,15 [64,1–80,6] (79/108) | `sonuc_f_deg.json` |
| **Rütbe** — TEST görülmemiş (N=245) | GENEL | %74,29 [68,5–79,4] (182/245) | %79,12 [72,6–84,4] (144/182) | %58,78 [52,5–64,8] (144/245) | `g2_f2_final_sonuc.json` |
| **Rütbe** — TEST görülmemiş (N=165) | Sayılı (2–10) | %71,52 [64,2–77,9] (118/165) | %71,19 [62,4–78,6] (84/118) | %50,91 [43,3–58,4] (84/165) | `g2_f2_final_sonuc.json` |
| **Rütbe** — `f_deg` görülmemiş (N=133) | GENEL | %79,70 [72,1–85,7] (106/133) | %73,58 [64,5–81,0] (78/106) | %58,65 [50,1–66,7] (78/133) | `g2_f2_final_sonuc.json` |
| **Rütbe** — `f_deg` görülmemiş (N=85) | Sayılı (2–10) | %81,18 [71,6–88,1] (69/85) | %66,67 [54,9–76,6] (46/69) | %54,12 [43,6–64,3] (46/85) | `g2_f2_final_sonuc.json` |
| **Tam Kart** — TEST görülmemiş (N=245) | GENEL | %60,41 [54,2–66,3] (148/245) | %69,59 [61,8–76,4] (103/148) | **%42,04 [36,0–48,3] (103/245)** | `g2_f2_final_sonuc.json` |
| **Tam Kart** — `f_deg` görülmemiş (N=133) | GENEL | %61,65 [53,2–69,5] (82/133) | %63,41 [52,6–73,0] (52/82) | **%39,10 [31,2–47,6] (52/133)** | `g2_f2_final_sonuc.json` |

*(Not: Rütbe ve Tam Kart satırlarında Faz 1 galerilerinde görülen 15 TEST ve 23 `f_deg` kartı hariç tutulmuştur. Kısmi doğru oranı TEST görülmemişte %20,41 [50/245], `f_deg` görülmemişte %27,82 [37/133]'tür.)*

---

> Kaynak göstergesi: her sayının yanında veya tablonun "Kaynak" sütununda ilgili dosya (`ciktilar/…`) yazılıdır.
> Tüm sayılar bu dosyalardan okunmuştur. ⚠ = ilgili payda n<30, istatistiksel olarak **güvenilmez**.
> Güven aralığı: %95 Wilson (hesaplayan kod: `analiz.py`, `ayar_b_sonuclari.py`).

## 1. Amaç

Bir iskambil kartı görüntüsünden **simgeyi (takım)** (`hearts`, `diamonds`, `spades`, `clubs`) ve **rütbeyi** (`A`, `2..10`, `RESIM`) yalnızca **klasik görüntü işleme** yöntemleriyle (HSV, eşikleme, morfoloji, kontur, momentler, `approxPolyDP`, `convexHull`, `convexityDefects`, Canny) tanımak. Derin öğrenme, sklearn, YOLO ve hazır sınıflandırıcı kullanılmamıştır; karar kuralları ve eşikler elle yazılmıştır. (Bölüm 2–13 ilk takım aşamasını, Bölüm 14 bağımsız rütbe aşamasını, Bölüm 15 ise sonraki iyileştirmeleri belgeler.)

Ölçüler (üç sayı birlikte verilir):
- **Kapsama** = karar verilen kart / tüm kart. Sistem emin olmadığında `"emin degil"` der.
- **Karar verilenlerde doğruluk** = doğru karar / karar verilen kart.
- **Uçtan uca doğruluk** = doğru karar / tüm kart (karar vermeyenler yanlış sayılır). **Farklı kapsamdaki sistemleri veya veri setlerini karşılaştırmak için adil olan ölçü budur.**

## 2. Veri setleri ve bölümleme

| Küme | Kart/resim | Kullanım | Kaynak |
|---|---:|---|---|
| Kaggle `train` (joker hariç) | 7509 | AYAR ve DOĞRULAMA-B bunun alt kümeleri | `deneyler.py` çıktısı |
| **AYAR** | 480 (takım başına 120, seed=11) | Özellik ve eşik seçimi | `sonuc_ayar_dogrulama_b.json` |
| **DOĞRULAMA-B** | 400 (takım başına 100, seed=21, AYAR ile çakışmaz) | Güven ölçeğinin (çalışma noktasının) seçimi + dürüst iç doğrulama | `sonuc_ayar_dogrulama_b.json` |
| Kaggle `valid` | 260 | Yalnızca ikinci kontrol (tam tarafsız değil, bkz. §3) | `sonuc_valid.json` |
| Kaggle `test` | 260 | Eşikler dondurulduktan sonra nihai test | `sonuc_test.json` |
| Bağımsız GELİŞTİRME (`-001`) | 52 telefon fotoğrafı | Yalnızca kart bulma/kesme yönteminin geliştirilmesi | `sonuc_f_gel.json` |
| Bağımsız DEĞERLENDİRME (`-002…-005`) | 156 telefon fotoğrafı (= 52 kart × 2–4 fotoğraf; dağılım {2 foto: 2 kart, 3 foto: 48 kart, 4 foto: 2 kart}) | Bağımsız test | `sonuc_f_deg.json`, `analiz_sonuclari.json` |
| Kendi kartlarım | 5 fotoğraf | Gözlem (n<30) | `sonuc_kendi_kartlarim_iki_onisleme.json` |

- Kaggle seti: *Cards Image Dataset Classification* (`gpiosenka`, lisans CC0). Resimler 224×224'tür. Joker atlanmıştır; etiket klasör adının son kelimesidir.
- Bağımsız set: `dip-course/playing-cards` (fork; kaynağı `lordloh/playing-cards`, lisans tanımlı değil). Etiket dosya adından: `cards-[<takım><rütbe>]-nnn.jpg`, `C/D/H/S` = clubs/diamonds/hearts/spades, `0` = 10, `W1/W2` joker (atlandı). 208 kart fotoğrafı = 52 kart kodu; `nnn` dağılımı: 001:52, 002:52, 003:50, 004:47, 005:7. Her kodda tam 4 fotoğraf yoktur (CK, CQ: 3; SJ, SQ: 5 fotoğraf).
- Kaggle klasöründeki `.h5` model dosyaları **hiç yüklenmemiştir**; kodda keras/tensorflow içe aktarılmaz.

## 3. Sızıntı önlemleri ve açıklıklar

Önlemler:
1. Eşiklerin tamamı AYAR kümesinden (ve güven ölçeği DOĞRULAMA-B eğrisinden) seçildi; AYAR ile DOĞRULAMA-B arasında ortak resim yoktur (`ayar_b_sonuclari.py` içindeki `assert`).
2. `ESIKLER` ve `KART_BULMA` sözlükleri dondurulmuştur; her değerlendirme başında `esik_kontrol()` / `kart_bulma_kontrol()` ile doğrulanır (`cekirdek.py`).
3. Kaggle TEST ve bağımsız DEĞERLENDİRME, eşikler dondurulduktan sonra çalıştırıldı; sonuçlara bakılarak eşik, kural veya özellik **değiştirilmedi**. Sonradan yalnızca tekrar üretilebilirlik için aynı dondurulmuş kodla bir kez daha çalıştırıldı (sonuçlar birebir aynı, bkz. §10).
4. Kart bulma yöntemi yalnızca `-001` fotoğraflarına bakılarak kuruldu; DEĞERLENDİRME'de önce yalnızca kart bulma çalıştırıldı.

Açıklıklar (sonuçların iyimser olabileceği yerler):
- **valid tam tarafsız değil:** ilk karar-kuralı denemesinde valid sonuçları görüldü; ardından aday bulma düzeltmeleri ve bir kod hatası (numpy `bool + bool` toplamının VEYA gibi davranması) düzeltildi. Bu yüzden valid yalnızca ikinci kontroldür.
- **DOĞRULAMA-B bir miktar iyimser:** güven ölçeği (çalışma noktası) bu kümenin eğrisinden seçildi.
- **Aday bulma filtreleri** (alan üst sınırı, solidity alt sınırı vb.) geliştirme sırasında train görsellerine (20 kartlık (b) örneği ve 24 kartlık adaysız inceleme) bakılarak ayarlandı.
- **Özellik seçimi iyimserliği:** her çift için 14 aday özellikten, AYAR'daki yaklaşık 180 kartta en iyi dengeli doğruluğu veren özellikler seçildi (`sonuc_ayar_dogrulama_b.json`).
- **Hata etiketleri elle:** TEST hatalarının "yanlış blob grubu" etiketi görsele bakılarak elle verildi (`hata_etiket_test.json`); bu yalnızca raporlama içindir.
- **Bağımsız setteki fotoğraflar bağımsız değildir:** aynı kartın 2–4 fotoğrafı vardır; 156 fotoğrafın etkin örnek sayısı 52 karta yakındır (bkz. §7). Fotoğraf düzeyindeki güven aralıkları bu yüzden olduğundan dar çıkar.
- Kaggle train/test arasında yinelenen/çok benzer görüntü olup olmadığı **kontrol edilmedi**.

## 4. Yöntem

```
Kart görüntüsü
 ├─ (telefon fotoğrafı ise) uzun kenar ≤1000 px → beyazlık skoru V−2S → Otsu → kapama(15×15)/açma(7×7)
 │      → en büyük kontur (alan %5–%75) → 4 köşe (approxPolyDP kademeli → convexHull → minAreaRect)
 │      → warpPerspective ile 224×224 (gerekirse 2. geçiş)
 ▼
224×224 kart
 ▼
HSV maskeleri: kırmızı (H≤10 veya ≥170, S≥110, V≥60)  ∪  koyu (V ≤ clip(0.6·medyan(V), 80, 140))
 ▼  kapama(5×5) → açma(3×3) → findContours(RETR_CCOMP)  (kenara değen büyük zeminin delikleri de aday)
Aday filtreleri: alan 40–12000, kenara değmeme, en/boy ≤2,2, solidity ≥0,70
 ▼
Grup seçimi: alanı ±%35 benzeyen en güçlü tekrar eden grup (skor = n² × ortalama alan)
 ▼
Kart başına grup MEDYANI özellikler: solidity, approxPolyDP köşe sayısı, convexityDefects sayısı/derinliği,
 Hu momentleri, radyal mesafe profili tepe sayısı, çevre/hull çevresi, alan/minAreaRect, blob içi kırmızı oranı
 ▼
Güven: ≥2 blob ve alan CV ≤0,225 ve solidity std ≤0,06  (tek blob: 2500≤alan≤12000, solidity≥0,80, resmin en büyük adayı)
 ▼ geçmezse "emin degil"
Renk: blob içi kırmızı oranı ≥0,5 → kırmızı grup, değilse siyah grup
 ├─ kırmızı: hu3>3,33, tepe sayısı>3, dikdörtgensellik>0,759 oylarından ≥1 → diamonds, aksi halde hearts
 └─ siyah:   çentik sayısı>3,5, çevre/hull çevresi>1,131, köşe sayısı>11 oylarından ≥2 → clubs, aksi halde spades
```

Eşiklerin tamamı `cekirdek.py` içindeki `ESIKLER` ve `KART_BULMA` sözlüklerindedir. AYAR'da özelliklerin tek eşikle dengeli doğruluğu (`sonuc_ayar_dogrulama_b.json`, `ayirma_tablosu_AYAR`):
- spades–clubs (181 kart): `kusur_say` 86,274, `kose` 85,064, `cevre_oran` 84,061, `solidity` 82,166
- hearts–diamonds (183 kart): `hu3` 96,326, `tepe_say` 88,912, `dikdortgen` 82,924, `hu1` 81,114

Kapsama–doğruluk eğrisinden (DOĞRULAMA-B, `sonuc_ayar_dogrulama_b.json`) güven ölçeği 1,5 seçildi (taban 0,15/0,04 × 1,5 = 0,225/0,06); ölçüt: "karar verilenlerde doğruluk ≥ %85 koşuluyla uçtan uca en yüksek".

## 5. Vazgeçilen yöntem: sabit köşe ROI

İlk yaklaşım sol üst köşedeki rütbe altındaki küçük simgeyi sabit bir pencereyle kesmekti. 20 rastgele kartta **görsel inceleme** ile bu pencerenin kartların yaklaşık yarısında simgeyi yakalamadığı görüldü (kartlar eğik, elde tutuluyor, arka plan var, köşe konumu değişiyor). Bu bir **sayısal ölçüm değil, görsel sayımdır**; kanıt: `ciktilar/grafikler/takim/a2_roi_20kart.png`. Bu nedenle tüm karttan aday simge bulup grup seçen yönteme geçildi.

## 6. Sonuçlar (Kaggle)

### 6.1 AYAR (eşiklerin seçildiği küme — iyimser)
| Grup | Kapsama (karar/kart) [%95 Wilson] | Karar verilenlerde doğruluk [%95 Wilson] | Uçtan uca doğruluk [%95 Wilson] | Not | Kaynak |
|---|---|---|---|---|---|
| GENEL | %76,04 [72,0–79,6] (365/480) | %87,12 [83,3–90,2] (318/365) | %66,25 [61,9–70,3] (318/480) |  | `sonuc_ayar_dogrulama_b.json` |
| Sayılı (2–10) | %84,49 [80,1–88,1] (267/316) | %89,51 [85,3–92,6] (239/267) | %75,63 [70,6–80,0] (239/316) |  | `sonuc_ayar_dogrulama_b.json` |
| As | %62,50 [49,4–74,0] (35/56) | %82,86 [67,3–91,9] (29/35) | %51,79 [39,0–64,3] (29/56) |  | `sonuc_ayar_dogrulama_b.json` |
| Resim (J, Q, K) | %58,33 [48,9–67,2] (63/108) | %79,37 [67,8–87,5] (50/63) | %46,30 [37,2–55,7] (50/108) |  | `sonuc_ayar_dogrulama_b.json` |

AYAR'da adaysız kart: 26/480.

### 6.2 DOĞRULAMA-B (400 kart; çalışma noktası bu kümeden seçildi)
| Grup | Kapsama (karar/kart) [%95 Wilson] | Karar verilenlerde doğruluk [%95 Wilson] | Uçtan uca doğruluk [%95 Wilson] | Not | Kaynak |
|---|---|---|---|---|---|
| GENEL | %74,00 [69,5–78,1] (296/400) | %85,47 [81,0–89,0] (253/296) | %63,25 [58,4–67,8] (253/400) |  | `sonuc_ayar_dogrulama_b.json` |
| Sayılı (2–10) | %82,09 [77,1–86,2] (220/268) | %90,45 [85,8–93,7] (199/220) | %74,25 [68,7–79,1] (199/268) |  | `sonuc_ayar_dogrulama_b.json` |
| As | %54,55 [38,0–70,2] (18/33) | %77,78 [54,8–91,0] (14/18) | %42,42 [27,2–59,2] (14/33) | GÜVENİLMEZ (n<30) | `sonuc_ayar_dogrulama_b.json` |
| Resim (J, Q, K) | %58,59 [48,7–67,8] (58/99) | %68,97 [56,2–79,4] (40/58) | %40,40 [31,3–50,3] (40/99) |  | `sonuc_ayar_dogrulama_b.json` |

DOĞRULAMA-B'de adaysız kart: 19/400 (%4,75).

### 6.3 Kaggle VALID (ikinci kontrol)
| Grup | Kapsama (karar/kart) [%95 Wilson] | Karar verilenlerde doğruluk [%95 Wilson] | Uçtan uca doğruluk [%95 Wilson] | Not | Kaynak |
|---|---|---|---|---|---|
| GENEL | %81,54 [76,4–85,8] (212/260) | %83,96 [78,4–88,3] (178/212) | %68,46 [62,6–73,8] (178/260) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Sayılı (2–10) | %90,56 [85,4–94,0] (163/180) | %90,80 [85,4–94,3] (148/163) | %82,22 [76,0–87,1] (148/180) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| As | %70,00 [48,1–85,5] (14/20) ⚠ | %57,14 [32,6–78,6] (8/14) ⚠ | %40,00 [21,9–61,3] (8/20) ⚠ | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Resim (J, Q, K) | %58,33 [45,7–69,9] (35/60) | %62,86 [46,3–76,8] (22/35) | %36,67 [25,6–49,3] (22/60) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Kaynak: ≥2 blob kararı | %76,54 [71,0–81,3] (199/260) | %85,43 [79,9–89,7] (170/199) | %65,38 [59,4–70,9] (170/260) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Kaynak: tek blob kararı | %5,00 [2,9–8,4] (13/260) | %61,54 [35,5–82,3] (8/13) ⚠ | %3,08 [1,6–6,0] (8/260) | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Takım: hearts | %78,46 [67,0–86,7] (51/65) | %76,47 [63,2–86,0] (39/51) | %60,00 [47,9–71,0] (39/65) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Takım: diamonds | %81,54 [70,4–89,1] (53/65) | %81,13 [68,6–89,4] (43/53) | %66,15 [54,0–76,5] (43/65) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Takım: spades | %86,15 [75,7–92,5] (56/65) | %98,21 [90,6–99,7] (55/56) | %84,62 [73,9–91,4] (55/65) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |
| Takım: clubs | %80,00 [68,7–87,9] (52/65) | %78,85 [66,0–87,8] (41/52) | %63,08 [50,9–73,8] (41/65) |  | `analiz_guven_araliklari.csv`, `sonuc_valid.json` |

### 6.4 Kaggle TEST (nihai; eşikler dondurulduktan sonra)
| Grup | Kapsama (karar/kart) [%95 Wilson] | Karar verilenlerde doğruluk [%95 Wilson] | Uçtan uca doğruluk [%95 Wilson] | Not | Kaynak |
|---|---|---|---|---|---|
| GENEL | %73,46 [67,8–78,5] (191/260) | %85,86 [80,2–90,1] (164/191) | %63,08 [57,1–68,7] (164/260) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Sayılı (2–10) | %78,33 [71,8–83,7] (141/180) | %90,07 [84,0–94,0] (127/141) | %70,56 [63,5–76,7] (127/180) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| As | %75,00 [53,1–88,8] (15/20) ⚠ | %80,00 [54,8–93,0] (12/15) ⚠ | %60,00 [38,7–78,1] (12/20) ⚠ | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Resim (J, Q, K) | %58,33 [45,7–69,9] (35/60) | %71,43 [54,9–83,7] (25/35) | %41,67 [30,1–54,3] (25/60) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Kaynak: ≥2 blob kararı | %68,08 [62,2–73,4] (177/260) | %85,31 [79,3–89,8] (151/177) | %58,08 [52,0–63,9] (151/260) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Kaynak: tek blob kararı | %5,38 [3,2–8,8] (14/260) | %92,86 [68,5–98,7] (13/14) ⚠ | %5,00 [2,9–8,4] (13/260) | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Takım: hearts | %66,15 [54,0–76,5] (43/65) | %79,07 [64,8–88,6] (34/43) | %52,31 [40,4–64,0] (34/65) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Takım: diamonds | %76,92 [65,4–85,5] (50/65) | %90,00 [78,6–95,7] (45/50) | %69,23 [57,2–79,1] (45/65) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Takım: spades | %75,38 [63,7–84,2] (49/65) | %89,80 [78,2–95,6] (44/49) | %67,69 [55,6–77,8] (44/65) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |
| Takım: clubs | %75,38 [63,7–84,2] (49/65) | %83,67 [71,0–91,5] (41/49) | %63,08 [50,9–73,8] (41/65) |  | `analiz_guven_araliklari.csv`, `sonuc_test.json` |

Karar verilmeyen kartların nedeni (TEST): aday yok 22, grup tutarsız 23, tek blob şartı sağlanmadı 24 (`sonuc_test.json`). Adaysız kart: 22/260.

## 7. Bağımsız test (`playing-cards-master`, telefon fotoğrafları)

Kart bulma: **156/156** DEĞERLENDİRME fotoğrafında kart bulundu, 0 başarısız (4 köşe: `approxPolyDP` 156, `convexHull` 0, `minAreaRect` 0; 2. geçiş 42 fotoğrafta tetiklendi). Kaynak: `f4_deg_24kart.png` ve konsol çıktısı (dosyaya yazılmadı). GELİŞTİRME (`-001`) 52 fotoğraf: karar 32/52, doğru 32/32 (bilgi amaçlı, `sonuc_f_gel.json`).

### 7.1 Fotoğraf düzeyi (156 fotoğraf)
| Grup | Kapsama (karar/kart) [%95 Wilson] | Karar verilenlerde doğruluk [%95 Wilson] | Uçtan uca doğruluk [%95 Wilson] | Not | Kaynak |
|---|---|---|---|---|---|
| GENEL | %65,38 [57,6–72,4] (102/156) | %94,12 [87,8–97,3] (96/102) | %61,54 [53,7–68,8] (96/156) |  | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Sayılı (2–10) | %73,15 [64,1–80,6] (79/108) | %100,00 [95,4–100,0] (79/79) | %73,15 [64,1–80,6] (79/108) |  | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| As | %58,33 [32,0–80,7] (7/12) ⚠ | %85,71 [48,7–97,4] (6/7) ⚠ | %50,00 [25,4–74,6] (6/12) ⚠ | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Resim (J, Q, K) | %44,44 [29,5–60,4] (16/36) | %68,75 [44,4–85,8] (11/16) ⚠ | %30,56 [18,0–46,9] (11/36) | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Kaynak: ≥2 blob kararı | %62,82 [55,0–70,0] (98/156) | %95,92 [90,0–98,4] (94/98) | %60,26 [52,4–67,6] (94/156) |  | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Kaynak: tek blob kararı | %2,56 [1,0–6,4] (4/156) | %50,00 [15,0–85,0] (2/4) ⚠ | %1,28 [0,4–4,6] (2/156) | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Takım: hearts | %61,54 [45,9–75,1] (24/39) | %91,67 [74,2–97,7] (22/24) ⚠ | %56,41 [41,0–70,7] (22/39) | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Takım: diamonds | %82,05 [67,3–91,0] (32/39) | %100,00 [89,3–100,0] (32/32) | %82,05 [67,3–91,0] (32/39) |  | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Takım: spades | %39,02 [25,7–54,3] (16/41) | %87,50 [64,0–96,5] (14/16) ⚠ | %34,15 [21,6–49,5] (14/41) | GÜVENİLMEZ (n<30) | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |
| Takım: clubs | %81,08 [65,8–90,5] (30/37) | %93,33 [78,7–98,2] (28/30) | %75,68 [59,9–86,6] (28/37) |  | `analiz_guven_araliklari.csv`, `sonuc_f_deg.json` |

### 7.2 Kart düzeyi (52 kart; aynı kartın fotoğrafları arasında çoğunluk oyu)
Çoğunluk oyu yalnızca raporlama amaçlı bir toplulaştırmadır (sistemin parçası değildir); beraberlik olursa karar yok sayılır (bu veride beraberlik: 0).

| Ölçü | Değer | Kaynak |
|---|---|---|
| Kart sayısı | 52 (etkin örnek sayısı bu sayıya yakındır) | `analiz_kart_duzeyi_f_deg.csv` |
| Kapsama | %80,77 [68,1–89,2] (42/52) | `analiz_sonuclari.json` |
| Karar verilen kartlarda doğruluk | %90,48 [77,9–96,2] (38/42) | `analiz_sonuclari.json` |
| Uçtan uca | %73,08 [59,7–83,2] (38/52) | `analiz_sonuclari.json` |
| ≥2 fotoğrafında karar çıkan kartlarda tutarlılık (kararlar aynı) | 33/35 | `analiz_sonuclari.json` |
| Kart düzeyinde yanlış kartlar | CK (clubs→spades), CQ (clubs→spades), HJ (hearts→diamonds), HQ (hearts→diamonds) | `analiz_kart_duzeyi_f_deg.csv` |

Not: kart düzeyindeki kapsama, fotoğraf düzeyindekinden yüksektir çünkü bir kart için üç fotoğraftan birinde karar çıkması yeterlidir; bu nedenle kart düzeyi sayıları Kaggle TEST ile doğrudan karşılaştırılmamalıdır.

### 7.3 Kaggle TEST ile karşılaştırma (uçtan uca karşılaştırma adildir)

| Ölçü | Kaggle TEST (260 kart) | Bağımsız (156 fotoğraf) |
|---|---|---|
| Kapsama | %73,46 [67,8–78,5] | %65,38 [57,6–72,4] |
| Karar verilenlerde doğruluk | %85,86 [80,2–90,1] | %94,12 [87,8–97,3] |
| **Uçtan uca** | **%63,08 [57,1–68,7]** | **%61,54 [53,7–68,8]** |
| Sayılı kartlar, karar verilenlerde doğruluk | %90,07 [84,0–94,0] | %100,00 [95,4–100,0] |

Yorum:
- **Uçtan uca** değerler (%63,08 ve %61,54) birbirine yakındır ve güven aralıkları örtüşmektedir. Bağımsız sette sistem, Kaggle'a göre **uçtan uca belirgin biçimde daha iyi veya daha kötü değildir**; fark bu veriyle ayırt edilemez.
- Bağımsız sette karar verilenlerde doğruluk daha yüksektir (%94,12 ve %85,86), ancak aynı anda kapsama düşmüştür (%65,38 ve %73,46). Bu yükselişin bir kısmı **seçicilik etkisi** olabilir (daha az ve daha kolay kartta karar verildiği için); bu veriyle seçicilik etkisi ile gerçek iyileşme ayrılamaz.
- Bağımsız set tek bir standart desteden temiz fotoğraflardan oluşur; Kaggle ise çok sayıda farklı destedir. Bu fark, iki sonucun neden yakın olduğunu veya neden farklı çıkabileceğini açıklamaya yetmez; nedeni **belirsizdir**.
- Aynı karttan 2–4 fotoğraf olduğu için fotoğraf düzeyi aralıklar dardır; etkin örnek sayısı 52'ye yakındır.

## 8. Hata analizi

### 8.1 Kaggle TEST: 27 yanlış karar
Üç kategori (kaynak: `hata_ayristirma_test.json`; (c) görsele bakılarak elle etiketlendi):
- **(a) Renk hatası** (kırmızı↔siyah, grup doğru): 4
- **(b) Renk doğru, çift içinde yanlış** (hearts↔diamonds, spades↔clubs): 9
- **(c) Yanlış blob grubu seçilmiş**: 14 (bunların 7'si renk hatasına, 7'si çift içi hataya yol açmış)
- "Süslü/zor sayılı kart" olarak işaretlenen yanlışlar: 10. Yanlışların rank grubu: sayılı 14, as 3, resim 10.

### 8.2 hearts neden TEST'te en zayıf takım? (`analiz_sonuclari.json`, `sonuc_test.json`)
- hearts: karar verilenlerde doğruluk %79,07 [64,8–88,6], uçtan uca %52,31 — dört takımın en düşüğü.
- Yanlış karar sayısı: hearts 9, clubs 8, diamonds 5, spades 5. Karar verilmeyen: hearts 22 (en çok; aday yok 9, grup tutarsız 5, tek blob 8).
- hearts satırı (gerçek→tahmin): emin degil: 22, hearts: 34, spades: 5, diamonds: 3, clubs: 1.
- 9 yanlışın **6'sı renk hatasıdır** (kırmızı→siyah: spades 5, clubs 1), **3'ü** hearts→diamonds. Rank grubu: as 1, sayılı 4, resim 4.
- Elle etikete göre 9 yanlışın 5'inde yanlış blob grubu seçilmiştir, 4'ünde grup doğrudur (siyah zeminli altın/beyaz kalpli iki deste ve yıpranmış dokulu iki kart).
- Rank kompozisyonu dört takımda aynıdır (5 as / 45 sayılı / 15 resim), yani fark kompozisyondan gelmez. hearts'ın neden diğerlerinden daha çok etkilendiği bu tablolardan **çıkarılamaz (belirsiz)**.

| Kart | Rütbe (grup) | Tahmin | n blob | Etiket | Neden (elle) |
|---|---|---|---:|---|---|
| #13 | ace (as) | spades | 2 | grup doğru | siyah kartta altın köşe kalbi kırmızı eşiğine girmedi |
| #50 | five (sayili) | spades | 6 | grup doğru | siyah kartta beyaz kalpler; simge doğru ama kırmızı değil |
| #72 | four (sayili) | diamonds | 3 | grup doğru | yıpranmış dokulu zeminde kalp kenarları bozulmuş |
| #93 | jack (resim) | spades | 2 | yanlış blob grubu (c) | siyah-beyaz çizimde simge yerine desen parçası seçilmiş |
| #112 | king (resim) | clubs | 4 | yanlış blob grubu (c) | resim kartında simge yerine yüz/elbise parçaları seçilmiş |
| #133 | nine (sayili) | spades | 2 | yanlış blob grubu (c) | pembe at çizimli kartta simge yerine desen benekleri seçilmiş |
| #153 | queen (resim) | diamonds | 4 | yanlış blob grubu (c) | köşe kalpleriyle birlikte kenardaki kırmızı süsler seçilmiş |
| #154 | queen (resim) | spades | 2 | yanlış blob grubu (c) | resim kartında kalp yerine elbisedeki koyu parçalar seçilmiş |
| #232 | three (sayili) | diamonds | 2 | grup doğru | yıpranmış dokulu zeminde kalp şekli bozulmuş |

### 8.3 Bağımsız DEĞERLENDİRME: 6 yanlış karar (`hata_ayristirma_f_deg.json`)
(a) renk hatası 0, (b) çift içi 1, (c) yanlış blob grubu 5. Yanlışların rank grubu: sayılı 0, as 1, resim 5. Kart düzeyinde yanlış kartlar: CK, CQ, HJ, HQ (hepsi resim kartı).

### 8.4 Karar verilmeyen kartlar: takım × neden
Bağımsız DEĞERLENDİRME (`analiz_neden_f_deg.csv`):

| Takım | Kart | Karar verilmeyen | Kapsama | aday yok | grup tutarsız | tek blob (şart sağlanmadı) |
|---|---:|---:|---:|---:|---:|---:|
| hearts | 39 | 15 | %61,54 | 2 | 9 | 4 |
| diamonds | 39 | 7 | %82,05 | 0 | 1 | 6 |
| spades | 41 | 25 | %39,02 | 0 | 19 | 6 |
| clubs | 37 | 7 | %81,08 | 4 | 1 | 2 |

Kaggle TEST (`analiz_neden_test.csv`):

| Takım | Kart | Karar verilmeyen | Kapsama | aday yok | grup tutarsız | tek blob (şart sağlanmadı) |
|---|---:|---:|---:|---:|---:|---:|
| hearts | 65 | 22 | %66,15 | 9 | 5 | 8 |
| diamonds | 65 | 15 | %76,92 | 7 | 6 | 2 |
| spades | 65 | 16 | %75,38 | 3 | 6 | 7 |
| clubs | 65 | 16 | %75,38 | 3 | 6 | 7 |

**spades'in bağımsız testteki düşük kapsaması (%39,02, 16/41):** 25 kartın 19'unda neden "grup tutarsız"dır (diğer takımlarda 9, 1, 1). Ölçülen değerler: karar verilmeyen spades kartlarında medyan grup içi solidity std = 8,1785 (eşik 0,06) ve blob sayısı 4–10 arasındadır; karar verilen spades kartlarında medyan = 0,4124 ve blob sayısı 1–3'tür. Karar verilmeyen 25 kartın 20'si sayılı karttır. Bu, güven kuralının çok pipli spades fotoğraflarında sistematik olarak tetiklendiğini gösterir; fakat **neden** çok pipli spades fotoğraflarında diğer takımlardan daha tutarsız grup çıktığı bu tablolardan çıkarılamaz — **belirsiz**. (Kaggle valid/TEST'te spades kapsaması %86,15 ve %75,38 olup düşük değildir; sorun bağımsız sete özgüdür.)

## 9. Kendi kartlarım (n=5, gözlem amaçlı, ⚠ güvenilmez)
İki önişleme **ayrı** verilmiştir; hiçbiri sonuca bakılarak seçilmemiştir (`kendi_kartlarim_karsilastirma.py`, `sonuc_kendi_kartlarim_iki_onisleme.json`).

| Dosya | Gerçek | (1) Dolgulu küçültme | (2) Kart bul + kareye gerdir |
|---|---|---|---|
| hearts_1.jpg | hearts | diamonds (>=2 blob, n=2) | kart bulunamadi (kart konturu yok) |
| diamonds_1.jpeg | diamonds | diamonds (>=2 blob, n=7) | diamonds (>=2 blob, n=7) |
| spades_1.jpg | spades | clubs (tek blob, n=1) | kart bulunamadi (kart konturu yok) |
| clubs_1.jpg | clubs | clubs (>=2 blob, n=3) | clubs (>=2 blob, n=3) |
| clubs_2.jpg | clubs | clubs (>=2 blob, n=5) | kart bulunamadi (kart konturu yok) |

- (1) dolgulu: karar 5/5, doğru 3/5. (2) kart bul + gerdir: karar 2/5, karar verilenlerde 2/2, uçtan uca 2/5.
- (2)'de 3 fotoğrafta kart bulunamadı: bu fotoğraflarda en büyük kontur resmin %99,4–99,8'ini kaplıyor (kabul aralığı %5–75), yani açık zeminde beyaz kart Otsu ile ayrılamadı (ölçüm: bu oturumdaki kontrol çıktısı; dosyaya yazılmadı).

## 10. Tekrar üretilebilirlik (temiz çalıştırma)
Önbellek dosyaları (`*.pkl`) başka klasöre taşındı, `deneyler.ipynb` hücreleri baştan sona çalıştırıldı (bu ortamda Jupyter kurulu olmadığı için defterdeki 6 kod hücresi tek bir Python oturumunda sırayla çalıştırıldı; önbellek bulunmadığı için `TEST_CALISTIR=1` ve `F_DEG_CALISTIR=1` verildi). **Toplam süre 23,0 s** (hücre süreleri: 0,7 / 0,0 / 0,0 / 5,1 / 16,6 / 0,4 s). Sonuçlar dondurulmuş sayılarla **birebir aynı**: VALID 178/212, TEST 164/191, bağımsız 96/102, kendi kartlarım 3/5; yeniden üretilen önbellek kayıtları eskileriyle aynıdır (dizi karşılaştırması). Orijinal önbellekler geri konuldu (SHA256 aynı).

## 11. Ek gözlem (pipeline'a eklenmedi): pip sayısı ile rütbe
Sayılı kartlarda, karar verilen kartlarda seçilen grubun blob sayısı `n` ile gerçek rütbenin eşleşmesi (`analiz_sonuclari.json`): Kaggle TEST 88/141 = %62,41 [54,2–70,0]; bağımsız 33/79 = %41,77 [31,5–52,8]. Yani pip sayısı rütbeyi güvenilir biçimde vermez; sistem rütbe tanımaz.

## 12. Sınırlar ve bilinen hatalar (İlk takım aşaması — bkz. §14 ve §15)
- Bu bölüm ilk takım aşamasına aittir; rütbe tanıma §14'te, resim kartı iş birliği ve sonraki iyileştirmeler §15'te eklenmiştir.
- **Kapsama düşüktür:** Kaggle TEST'te kartların %26,54'ında, bağımsız sette %34,62'inde karar verilmez. Uçtan uca doğruluk %63,08 ve %61,54 düzeyindedir.
- **Resim kartları (J, Q, K)** en zayıf gruptur: TEST %71,43 (karar verilenlerde), uçtan uca %41,67; figür desenleri pip grubu gibi seçilebilir.
- **As kartları:** tek blob kuralı güvenilmez (TEST'te 13/14, bağımsızda 2/4; her ikisi n<30). Mutlak alan sınırları desteye bağlıdır.
- **Standart dışı desteler:** siyah zeminde beyaz/mavi/altın pip'ler ve yıpranmış dokulu kartlar renk/şekil hatası üretir (TEST'te 4 saf renk hatası).
- **Telefon fotoğrafı kart bulma** açık zeminli fotoğraflarda başarısız olabilir (§9: 5 fotoğrafın 3'ü).
- **Bağımsız set** tek bir deste ve 52 karttır; sonuçları genelleştirmek için yetersizdir.
- Güven aralıkları fotoğraf düzeyinde aynı kartın tekrarlarını bağımsız sayar ve bu nedenle dardır.

## 13. Kaynak dosyalar
`ciktilar/`: `sonuc_valid.json`, `sonuc_test.json`, `sonuc_f_deg.json`, `sonuc_f_gel.json`, `sonuc_ayar_dogrulama_b.json`, `analiz_sonuclari.json`, `analiz_guven_araliklari.csv`, `analiz_neden_*.csv`, `analiz_kart_duzeyi_f_deg.csv`, `hata_ayristirma_test.json`, `hata_ayristirma_f_deg.json`, `hata_etiket_test.json`, `kartlar_*.csv`, `sonuc_kendi_kartlarim_iki_onisleme.json`. Kod: `cekirdek.py`, `deneyler.py`/`deneyler.ipynb`, `analiz.py`, `ayar_b_sonuclari.py`, `kendi_kartlarim_karsilastirma.py`.

---

## 14. Ek Aşama (g2): Rütbe Tanıma ve Tam Kart Sonuçları (`rutbe.py`)

> Tüm sayılar `ciktilar/veriler/g2_faz1_teshis.json`, `ciktilar/veriler/g2_f2_kapi_sonuc_v1.json`, `ciktilar/veriler/g2_f2_kapi_sonuc.json` ve `ciktilar/veriler/g2_f2_final_sonuc.json` dosyalarından alınmıştır. ⚠ = `n<30` (**güvenilmez**). Takım pipeline'ı (`cekirdek.py`, `ESIKLER`, `KART_BULMA`) bu aşamada **hiç değiştirilmemiştir**.

### 14.1 Faz 1 Teşhis Özeti ve Yöntem (`rutbe.py`, SHA256: `05A80AB7...`)
- **Neden doğrudan `n_blob` yetmedi?** Faz 1 teşhisinde (`g2_faz1_teshis.json`) `d > 0` vakalarının **20/24 (%83,3)**'ünün köşe indeksi (simge/rakam) kaynaklı, `d < 0` vakalarının ise iki ana pip birleşmesi (**0/24**) değil, süslü tasarımlar (**10/24**), filtre/maske kaybı (**9/24**) ve `playing-cards-master`'da `5×5` kapamanın köşe simgesini köşedeki 2 ana pip'e yapıştırması (`d = -2`: **22/45 kart** ve `spades` 19/19 `grup tutarsiz`) olduğu görüldü.
- **Yöntem (`ESIKLER_RUTBE`, dondurulmuş; tag `v2-rutbe-dondurulmus`):**
  1. **Hafif morfoloji (yalnızca `rutbe.py`):** 3 morfoloji seçeneği GELİŞTİRME (`seed=31`, 360 sayılı kart) üzerinde karşılaştırıldı: `(a)` kapamasız `3×3` açma **%59,17** (213/360), `(b)` `3×3` açma+kapama %58,89, `(c)` eski `5×5` kapama %56,39. **(a)** seçildi. Mekanizma kontrolünde (`playing-cards-master -001`, 36 sayılı) `(a)` **33/36 (%91,67)** vs `(c)` **21/36 (%58,33)** verdi; aynı kazanç `f_deg` (108 sayılı) üzerinde de tekrarlandı: `(a)` **73/108 (%67,59)** vs `(c)` **45/108 (%41,67)**.
  2. **Köşe ayıklama:** Birincil kural grup medyanına göre göreli alan (`< 0,55`), ikincil ipucu 224×224 resim kenarına mesafe (`< 18 px` ve `alan < 0,85 × max`).
  3. **RESİM kolu (`J/Q/K`):** Merkez bölgede (`45..179`) pip'ler maskelendikten sonra Canny kenar yoğunluğu `>= 0,21` → `RESIM`, `[0,06, 0,21)` → `rutbe emin degil`, `< 0,06` → sayılı/As sayımı.
  4. **As ve Sayılı:** `n == 1` ve `alan >= 2000` → `A`; `2 ≤ n ≤ 10`, `medyan_alan >= 250` ve `alan_cv <= 0,10` → rütbe; aksi hâlde `rutbe emin degil` (takım kararından bağımsız).

### 14.2 Revizyon ve Kapı Sonuçları (v1 → v2, dürüst sızıntı notu)
- **v1** (`RESIM_KENAR 0.08/0.16`, `AS_ALAN_MIN 600`, `CV 0.20`) kapıda kaldı (`g2_f2_kapi_sonuc_v1.json`): DOĞRULAMA-B sayılı doğruluk **%68,42** (143/209, kapsama %77,99), `valid` **%68,03** (100/147, kapsama %81,67).
- **Tek revizyon (v2):** Yalnızca DOĞRULAMA-B yanlışlarına (32 süslü sayılı kartın RESİM çıkması ve kırık 2/3 kartlarının A çıkması) bakılarak eşikler güncellendi (`0.06/0.21`, `2000`, `0.10`) ve donduruldu. **Dürüst not:** `valid` kümesi v1 sonuçlarını önceden görmüştü; v2 seçimi DOĞRULAMA-B'den yapılsa da `valid` tam tarafsız değildir.
- **v2 Kapı sonucu (`sayılı doğruluk >= %75` VE `kapsama >= %50`, `g2_f2_kapi_sonuc.json`):**
  - DOĞRULAMA-B: sayılı doğruluk **%77,01 (134/174)**, kapsama **%64,93 (174/268)**, uçtan uca %50,00 → **GEÇTİ** (RESİM %93,51, genel %82,44).
  - `valid`: sayılı doğruluk **%79,49 (93/117)**, kapsama **%65,00 (117/180)**, uçtan uca %51,67 → **GEÇTİ** (RESİM %100,00, genel %83,80).

### 14.3 Final Değerlendirme: Kaggle TEST ve Bağımsız `f_deg` (`g2_f2_final_sonuc.json`)
*(Faz 1 galerilerinde görülen 15 TEST ve 23 `f_deg` kartı `g2_faz1_gorulen.json` ile ayrılmıştır; **ana sonuç görülmemiş kartlardır**.)*

| Küme / Satır | Grup | Rütbe Kapsama [%95 Wilson] | Rütbe Karar Verilenlerde Doğruluk | Rütbe Uçtan Uca | Tam Kart `(i)` Doğruluk (kapsama) | Tam Kart `(ii)` Kısmi | Tam Kart `(iii)` Uçtan Uca |
|---|---|---:|---:|---:|---:|---:|---:|
| **TEST — görülmemiş (N=245)** *(ana)* | **GENEL** | %74,29 [68,5–79,4] (182/245) | **%79,12 [72,6–84,4] (144/182)** | %58,78 [52,5–64,8] | %69,59 [61,8–76,4] (103/148; kap %60,41) | %20,41 (50/245) | **%42,04 [36,0–48,3] (103/245)** |
| TEST — görülmemiş (N=165) | Sayılı (2–10) | %71,52 [64,2–77,9] (118/165) | %71,19 [62,4–78,6] (84/118) *(±1: %75,42)* | %50,91 [43,3–58,4] | %70,64 [61,5–78,4] (77/109; kap %66,06) | %10,91 (18/165) | %46,67 [39,2–54,3] (77/165) |
| TEST — görülmemiş (N=20) | As ⚠ | %45,00 (9/20) ⚠ | %66,67 (6/9) ⚠ | %30,00 (6/20) ⚠ | %50,00 (4/8) ⚠ | %30,00 (6/20) ⚠ | %20,00 (4/20) ⚠ |
| TEST — görülmemiş (N=60) | Resim | %91,67 [81,9–96,4] (55/60) | %98,18 [90,4–99,7] (54/55) | %90,00 [79,9–95,3] | %70,97 [53,4–83,9] (22/31; kap %51,67) | %43,33 (26/60) | %36,67 [25,6–49,3] (22/60) |
| TEST — tümü (N=260) | GENEL | %73,46 [67,8–78,5] (191/260) | %76,44 [69,9–81,9] (146/191) | %56,15 [50,1–62,1] | %66,88 [59,2–73,8] (105/157; kap %60,38) | %21,15 (55/260) | %40,38 [34,6–46,4] (105/260) |
| TEST — tümü (N=180) | Sayılı (2–10) | %70,56 [63,5–76,7] (127/180) | %67,72 [59,2–75,2] (86/127) *(±1: %72,44)* | %47,78 [40,6–55,0] | %66,95 [58,0–74,8] (79/118; kap %65,56) | %12,78 (23/180) | %43,89 [36,8–51,2] (79/180) |
| **`f_deg` — görülmemiş (N=133)** *(ana)* | **GENEL** | %79,70 [72,1–85,7] (106/133) | **%73,58 [64,5–81,0] (78/106)** | %58,65 [50,1–66,7] | %63,41 [52,6–73,0] (52/82; kap %61,65) | %27,82 (37/133) | **%39,10 [31,2–47,6] (52/133)** |
| `f_deg` — görülmemiş (N=85) | Sayılı (2–10) | %81,18 [71,6–88,1] (69/85) | %66,67 [54,9–76,6] (46/69) *(±1: %72,46)* | %54,12 [43,6–64,3] | %66,67 [54,4–77,1] (42/63; kap %74,12) | %18,82 (16/85) | %49,41 [39,0–59,8] (42/85) |
| `f_deg` — görülmemiş (N=12) | As ⚠ | %41,67 (5/12) ⚠ | %0,00 (0/5) ⚠ | %0,00 (0/12) ⚠ | %0,00 (0/4) ⚠ | %25,00 (3/12) ⚠ | %0,00 (0/12) ⚠ |
| `f_deg` — görülmemiş (N=36) | Resim | %88,89 [74,7–95,6] (32/36) | %100,00 [89,3–100,0] (32/32) | %88,89 [74,7–95,6] | %66,67 (10/15) ⚠ (kap %41,67) | %50,00 (18/36) | %27,78 [15,8–44,0] (10/36) |
| `f_deg` — tümü (N=156) | GENEL | %78,85 [71,8–84,5] (123/156) | %73,17 [64,7–80,2] (90/123) | %57,69 [49,8–65,2] | %63,10 [52,4–72,6] (53/84; kap %53,85) | %32,05 (50/156) | %33,97 [27,0–41,7] (53/156) |
| `f_deg` — kart düzeyi (52 kart) | GENEL | %69,23 [55,7–80,1] (36/52) | %88,89 [74,7–95,6] (32/36) | %61,54 [48,0–73,5] | %71,43 (20/28) ⚠ (kap %53,85) | %42,31 (22/52) | %38,46 [26,5–52,0] (20/52) |

### 14.4 Hata Analizi ve Sınırlar (`g2_f2_final_sonuc.json`)
- **RESİM kolunun aşırı tetiklenmesi (TEST):** **22 sayılı kart** yanlışlıkla `RESIM` tahmin edildi (medyan merkez kenar yoğunluğu **0,322**); bunlar yıpranmış parşömen/dokulu ve süslü çizimli kartlar (`g2_f2_yanlis_6kart.png`). Buna karşılık tek standart desteli `f_deg`'de sayılı→RESİM hatası **0** çıktı.
- **A/2/3 düşük kapsaması:** TEST'te `A` (11/20 yok: belirsiz bölge 6, tek pip `<2000` 4, köşe grubu 1), `2` (5/20 yok: aday yok 3, belirsiz 2), `3` (7/20 yok: aday yok 4). `f_deg`'de `A` (0/5 doğru, 7/12 yok): bu destede `CA/DA/HA` pip alanı `<2000 px²`, `SA` ise süslü merkez çizimi nedeniyle `RESIM` (2) çıkıyor.
- **En sık karışmalar:** TEST: `8→RESIM` (4), `4/10/3/2→RESIM` (3'er), `10→9` (3). `f_deg`: `5→3` (4), `4→2` (3), `6→3` (2), `9→4` (2).
- **Rütbe ve Tam Kart Sınırları (açık liste):**
  - **(a) Standart destede rütbe doğruluğu Kaggle'dan yüksek çıkmadı:** Bağımsız görülmemiş sayılı rütbe doğruluğu **%66,67 [54,9–76,6] (46/69)** iken Kaggle TEST görülmemiş sayılı **%71,19 [62,4–78,6] (84/118)** çıktı; %95 Wilson güven aralıkları örtüşüyor.
  - **(b) Eksik sayım hatalarının kesin nedeni doğrulanmadı:** `f_deg`'deki `5→3` (4), `4→2` (3), `6→3` (2), `9→4` (2) hatalarının tamamı görsel olarak tek tek doğrulanmadı; bu nedenle nedenleri **belirsizdir**.
  - **(c) As (`A`) kartı güvenilmez:** TEST 6/9 (%66,67), bağımsız 0/5 (%0,00); hem örnek sayısı az (`n<30`) hem de mutlak alan eşiği (`2000 px²`) desteden desteye kırılıyor.
  - **(d) v2 eşik seçimi notu:** `v2` eşikleri `DOĞRULAMA-B` yanlışlarına bakılarak seçildi ve `valid` kümesi `v1` sonuçlarını önceden görmüştü.
  - **(e) Resim kartlarında tam kart düşüklüğü takım tarafından geliyor:** Bağımsızda resim rütbesi **32/32 (%100,00)** iken tam kart **10/15 (%66,67)**; TEST'te resim rütbesi **54/55 (%98,18)** iken tam kart **22/31 (%70,97)**. Yani resim kartlarında hata kaynağı rütbe değil, takım modülünün figür desenini pip sanmasıdır.
  - **(f) `n<30` hücreler:** As satırları ve bağımsız resim tam kartı dahil `n<30` olan tüm hücreler istatistiksel olarak **güvenilmezdir**.
- **Uçtan uca tavan:** İki bağımsız kararın (takım VE rütbe) ikisinin birden karar verip doğru çıkması gerektiğinden uçtan uca tam kart doğruluğu **~%40** (`%42,04` TEST, `%39,10` bağımsız), tek başına rütbe uçtan uca **~%59** bandında kalır. J/Q/K ayrımı yapılmaz.
- **Görseller:** `g2_f2_test_karisiklik.png`, `g2_f2_fdeg_karisiklik.png`, `g2_f2_test_rutbe_bar.png`, `g2_f2_fdeg_rutbe_bar.png`, `g2_f2_demo_20kart.png` (20 rastgele kart, cherry-pick yok), `g2_f2_yanlis_6kart.png`.

---

## 15. Ek Geliştirmeler (v3 — Klasik Görüntü İşleme İyileştirmeleri)

### 15.1 Resim Kartlarında (`J/Q/K`) Takım–Rütbe İş Birliği (`merkez_disi_filtre` + `tam_kart_tahmin`)
- **Sorun:** §14.4(e)'de görüldüğü gibi `rutbe.py` resim kartlarını `%98–%100` doğrulukla tespit ederken, `cekirdek.py` bağımsız çalıştığı için figür içindeki elbise/yüz desenlerini pip sanıp takım hatası üretiyordu (bağımsız `f_deg`'deki 6 hatanın 5'i, Kaggle TEST'teki 27 hatanın 10'u resim kartı).
- **Yöntem (yalnızca `train` ve `f_gel` üzerinde seçildi):** `rutbe.tam_kart_tahmin(img224)` önce rütbeyi tahmin eder; `RESIM` tespit edildiğinde `cekirdek.kart_tahmin(img224, resim_karti=True)` çağrılır. Bu kolda:
  1. `adaylari_bul(img224, kapama=False)` ile köşedeki `J/Q/K` harfinin köşe simgesine yapışması önlenir.
  2. `merkez_disi_filtre(adaylar, pay=50)` ile merkezdeki `[50..174, 50..174]` figür bölgesi elenip yalnızca dış/köşe şeridindeki simgeler değerlendirilir (`ESIKLER["RESIM_MERKEZ_PAY"] = 50`).
- **Öncesi / Sonrası Sonuçlar (tüm kartlar):**

| Küme | Grup | Takım Doğruluk (Eski → Yeni) | Takım Uçtan Uca (Eski → Yeni) | Tam Kart Doğruluk (Eski → Yeni) | Tam Kart Uçtan Uca (Eski → Yeni) |
|---|---|---:|---:|---:|---:|
| **Kaggle VALID** | GENEL (N=260) | %84,0 → **%84,7** | %68,5 → **%70,0** | %70,2 → **%74,7** | %40,8 → **%44,2** |
| **Kaggle VALID** | RESİM (N=60) | %62,9 → **%75,6** | %36,7 → **%51,7** | %58,1 → **%73,0** | %30,0 → **%45,0** |
| **Kaggle TEST** | GENEL (N=260) | %85,9 → **%86,3** | %63,1 → **%65,4** | %66,9 → **%68,7** | %40,4 → **%43,1** |
| **Kaggle TEST** | RESİM (N=60) | %71,4 → **%76,2** | %41,7 → **%53,3** | %71,0 → **%76,3** | %36,7 → **%48,3** |
| **Bağımsız `f_deg`** | GENEL (N=156) | %94,1 → **%98,1** *(101/103)* | %61,5 → **%64,7** | %63,1 → **%69,4** | %34,0 → **%37,8** |
| **Bağımsız `f_deg`** | RESİM (N=36) | %68,8 → **%89,5** | %30,6 → **%47,2** | %66,7 → **%88,9** | %27,8 → **%44,4** |

- **Yan etki kontrolü:** Sayılı kartlarda (2–10) Kaggle TEST uçtan uca `%70,6 → %70,6` ve bağımsız `f_deg` `%73,1 → %73,1` ile sıfır kayıp oluştu.

### 15.2 `grup tutarsiz` Durumunda Kapamasız Morfoloji Yedeği (`spades` Kapsama Düzeltmesi)
- **Sorun:** §8.4 ve §14.1'deki mekanizma deneyinde, `cekirdek.py`'deki `5×5` morfolojik kapamanın bağımsız `playing-cards-master` fotoğraflarında köşe simgesini ana pip'e yapıştırarak `spades` kapsamalarını `%39,0`'a düşürdüğü (`19/19 grup tutarsiz`) gösterilmişti.
- **Yöntem (yalnızca `train` ve `f_gel` üzerinde seçildi):** `cekirdek.kart_tahmin` içindeki karar akışı `_adaydan_tahmin` yardımcı fonksiyonuna ayrıldı. Normal (`kapama=True`) geçiş `"grup tutarsiz"` döndüğünde, bir kez **`kapama=False`** ile ikinci geçiş (yedek) çalıştırılır. Böylece yıpranmış Kaggle kartlarında kapamanın faydası korunurken, yapışma kaynaklı tutarsız gruplar kurtarılır.
- **Sonuçlar (§15.1 üzerine eklenen kümülatif sonuçlar):**

| Küme | Grup | Takım Kapsama | Takım Doğruluk | Takım Uçtan Uca | Tam Kart Doğruluk | Tam Kart Uçtan Uca |
|---|---|---:|---:|---:|---:|---:|
| **Kaggle VALID** | GENEL (N=260) | %84,2 | %84,5 | **%71,2** (185/260) | %75,0 | **%45,0** (117/260) |
| **Kaggle TEST** | GENEL (N=260) | %77,3 | %86,1 | **%66,5** (173/260) | %69,3 | **%44,2** (115/260) |
| **Bağımsız `f_deg`** | GENEL (N=156) | **%82,1** | **%98,4** (126/128) | **%80,8** (126/156) | %69,5 | **%46,8** (73/156) |
| **Bağımsız `f_deg`** | Sayılı (N=108) | **%96,3** | **%100,0** (104/104) | **%96,3** (104/108) | %67,1 | **%52,8** (57/108) |
| **Bağımsız `f_deg`** | `spades` (N=41) | **%80,5** *(önceki: %39,0)* | **%100,0** (33/33) | **%80,5** (33/41) | %80,8 | **%51,2** (21/41) |

### 15.3 As (`A`) Kartları İçin Merkez-Yakınlık ve Benzersizlik Kuralı (`tek_merkez_as_bul`)
- **Sorun:** Önceki sürümde As tespiti mutlak alan eşiğine (`AS_ALAN_MIN=2000`, `TEK_ALAN_MIN=2500`) bağlıydı ve `n² × alan` grup seçimi standart destelerde (`playing-cards-master`) 3–4 köşe simgesini merkezdeki tek As pip'ine (916–1264 px²) tercih ediyordu; bu nedenle `f_deg` As tam kart başarısı `0/12 (%0,0)` çıkmıştı.
- **Yöntem (yalnızca `train` ve `f_gel` üzerinde seçildi):** `train` analizinde gerçek As merkez pip'lerinin kart ortasına (`(112, 112)`) medyan **5,4 px** mesafede, kırık 2/3 kartlarındaki tek kalan pip'lerin ise medyan **48–50 px** mesafede olduğu görüldü. `rutbe.tek_merkez_as_bul(adaylar)` üç sade koşulu kontrol eder (`ESIKLER_RUTBE`: `AS_ALAN_MIN=600`, `AS_MERKEZ_DIST=18`, `AS_ES_ORAN=0.55`):
  1. En büyük adayın alanı `≥ 600 px²`,
  2. Kartta bu alanın `%55`'i veya üzerinde başka bir aday yok (3, 5, 7, 9 gibi ortada pip'i olan sayılı kartları eler),
  3. Konturun merkezi `(112, 112)` kart merkezine `≤ 18 px` mesafede.
  - `tam_kart_tahmin` içinde `A` tespit edildiğinde, takım tahmini de doğrudan bu merkez As konturu (`cekirdek.kart_tahmin(img224, as_konturu=as_c)`) üzerinden yapılır.
- **Sonuçlar (§15.1–15.2 üzerine eklenen kümülatif sonuçlar):**

| Küme | Grup | Takım Doğruluk / Uçtan Uca | Rütbe Doğruluk / Uçtan Uca | Tam Kart Doğruluk / Uçtan Uca |
|---|---|---:|---:|---:|
| **Kaggle VALID** | GENEL (N=260) | %85,6 / **%73,1** | %84,1 / **%58,8** | %75,6 / **%46,5** (121/260) |
| **Kaggle VALID** | AS (N=20) ⚠ | %84,6 / **%55,0** | %61,5 / **%40,0** | %88,9 / **%40,0** (8/20) |
| **Kaggle TEST** | GENEL (N=260) | %86,4 / **%68,5** | %77,0 / **%58,1** | %70,9 / **%46,9** (122/260) |
| **Kaggle TEST** | AS (N=20) ⚠ | %84,2 / **%80,0** | %84,6 / **%55,0** | %84,6 / **%55,0** (11/20) |
| **Bağımsız `f_deg`** | GENEL (N=156) | **%98,5** / **%83,3** (130/156) | %76,6 / **%62,8** | %73,0 / **%51,9** (81/156) |
| **Bağımsız `f_deg`** | AS (N=12) ⚠ | **%100,0** / **%75,0** | %80,0 / **%66,7** | **%100,0** / **%66,7** (8/12) |

### 15.4 Açık Zeminli Fotoğraflarda Kart Bulma Yedeği (`kart_kontur_bul_kenar`)
- **Sorun:** §9'da `kendi_kartlarim` (n=5, gözlem amaçlı) setindeki 5 fotoğrafın 3'ünde açık renkli arka plan nedeniyle beyazlık skoru (`V - 2*S`) + Otsu tüm görüntüyü tek kontur yapmış (`%99,4–99,8`) ve `karti_kes_224` kart bulamamıştı (`2/5`).
- **Yöntem (`KART_BULMA`):** `kart_kontur_bul` (Otsu) başarısız olduğunda (`c is None`) iki kademeli yedek eklendi:
  1. `kart_kontur_bul_kenar`: `GaussianBlur(5×5)` → `Canny(30, 100)` → `MORPH_CLOSE(9×9)` → `dilate(3×3)` ile açık zeminde bile kartın dış kenar konturunu bulur (`ALAN_MIN_ORAN=0.05`, `KENAR_ALAN_MAX=0.96`).
  2. Kenar konturu da bulunamazsa (fotoğraf zaten sıfırdan kırpılmış kartsa) `kucult_dolgulu_224(img)` döndürülür.
- **Sonuçlar:**
  - **`kendi_kartlarim` (`karti_kes_224`, n=5 ⚠ gözlem):** Önceki `2/5` bulma (`2/5` doğru) → **`5/5` bulma ve `5/5` doğru** (`hearts/RESIM`, `diamonds/7`, `spades/RESIM`, `clubs/3`, `clubs/5`).
  - **Bağımsız `f_deg` (156 fotoğraf):** Otsu 156/156 başarılı olduğu için yedek tetiklenmedi; sonuçlar birebir korundu (`Takım %98,5 [uc %83,3]`, `Tam Kart uc %51,9`).

### 15.5 Canny Öncesi Kenar Koruyan Yumuşatma (`cv2.bilateralFilter`)
- **Sorun:** §14.4'te Kaggle TEST'te 22 sayılı kartın parşömen/kağıt dokusu yüzünden yüksek Canny kenar yoğunluğu üretip yanlışlıkla `RESIM` tahmin edildiği görülmüştü.
- **Yöntem (yalnızca `train` üzerinde seçildi):** `rutbe.merkez_kenar_yogunlugu` içinde `cv2.Canny` öncesinde `cv2.bilateralFilter(gri, d=5, sigmaColor=50, sigmaSpace=50)` uygulanarak kağıt dokusu gürültüsü yumuşatılırken resim kartı çizgileri korundu; `ESIKLER_RUTBE` eşikleri bu filtreye göre `RESIM_KENAR_ALT=0.04`, `RESIM_KENAR_UST=0.15` olarak yeniden kalibre edildi.
- **Kümülatif Final Sonuçlar (v3 — tüm 5 geliştirme birlikte):**

| Küme | Takım Doğruluk / Uçtan Uca | Rütbe Doğruluk / Uçtan Uca | Tam Kart Doğruluk / Uçtan Uca |
|---|---:|---:|---:|
| **Kaggle VALID** (`N=260`) | %85,3 / **%73,8** | **%88,0** / **%64,6** | **%79,5** / **%52,3** (136/260) |
| **Kaggle TEST** (`N=260`) | %85,9 / **%68,1** | **%77,3** / **%58,8** *(say→RES: 22→18)* | **%71,1** / **%47,3** (123/260) |
| **Bağımsız `f_deg`** (`N=156`) | **%97,7** / **%82,7** | %76,4 / **%62,2** *(say→RES: 0)* | **%73,6** / **%51,9** (81/156) |

### 15.6 Sunum `--debug` Modu ve Kod Sadeleştirme (`demo.py`)
- Tek kart CLI ve Matplotlib görselleştirme kodları `cekirdek.py`'den ayrılıp **`demo.py`** modülüne taşındı (`python demo.py <resim> [--kes] [--debug]`; geriye dönük uyumluluk için `python cekirdek.py` de `demo.main()` çağırır). `--debug` bayrağı tek kart için 4 panelli görsel özet (seçilen simgeler + resim maskesi, HSV aday maskesi, Bilateral+Canny haritası, medyan özellik ve karar tablosu) üretir.
- `cekirdek.py` ve `rutbe.py` okunabilirlik için sadeleştirildi: tekrarlanan takım oylaması `takim_oyla()` fonksiyonunda toplandı, `tepe_bul`/`grup_sec`/`adaylari_bul` açık ara değişkenlerle yazıldı, tüm fonksiyonlara Türkçe docstring eklendi ve `tam_kart_tahmin`'deki ikinci As araması kaldırıldı (VALID 136/260, TEST 123/260, `f_deg` 81/156 sonuçları birebir aynı doğrulandı).
- `deneyler.py` içindeki `pickle` dosya okumaları `with open(...)` bağlam yöneticisine alındı.

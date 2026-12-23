# Hoca Sunumu ve Soru-Cevap Hazırlığı

Bu belge `cekirdek.py` (takım + kart kesme), `rutbe.py` (rütbe + `tam_kart_tahmin`) ve `demo.py` (tek kart CLI / `--debug`) üzerinden hocaya yapılacak 3 dakikalık sunum ve olası sorulara sayılarla destekli kısa cevaplar için hazırlanmıştır. Tüm sayılar `rapor.md` ve `ciktilar/` altındaki JSON/CSV dosyalarından alınmıştır.

---

## (i) `cekirdek.py` ve `rutbe.py`'de Kullanılan OpenCV (`cv2`) Fonksiyonları

1. **`cv2.imdecode(buf, cv2.IMREAD_COLOR)`**: Bellekten (byte dizisinden) renkli BGR görüntü okur. Windows'ta Türkçe karakterli dosya yollarında `cv2.imread` hata verebildiği için `np.fromfile` ile birlikte kullanıldı.
2. **`cv2.resize(img, dsize, interpolation=cv2.INTER_AREA)`**: Görüntüyü yeniden boyutlandırır. Küçültmede piksel alan ortalaması alan `INTER_AREA` keskinliği korur ve örtüşme (aliasing) gürültüsünü azaltır.
3. **`cv2.cvtColor(img, cv2.COLOR_BGR2HSV)` / `COLOR_BGR2RGB`**: Renk uzayı dönüşümü yapar. Renk (H), doygunluk (S) ve parlaklık (V) kanallarını ayırmak için BGR→HSV; Matplotlib ile doğru renk göstermek için BGR→RGB kullanılır.
4. **`cv2.split(hsv)`**: 3 kanallı HSV görüntüsünü ayrı `h`, `s`, `v` matrislerine böler. Böylece kırmızı ton ve koyuluk maskeleri doğrudan eşiklenebilir.
5. **`cv2.bitwise_or(kirmizi, koyu)`**: İki ikili (0/255) maskeyi piksel bazında VEYA işlemiyle birleştirir. Hem kırmızı (kupa/karo) hem siyah (maça/sinek) simgeler tek aday maskesinde toplanır.
6. **`cv2.morphologyEx(maske, cv2.MORPH_CLOSE / cv2.MORPH_OPEN, kernel)`**: `MORPH_CLOSE` (önce genişletme sonra aşındırma) simge içindeki küçük delikleri ve ince çizgi kopukluklarını kapatır; `MORPH_OPEN` (önce aşındırma sonra genişletme) arka plandaki küçük gürültü noktalarını temizler.
7. **`cv2.findContours(maske, cv2.RETR_CCOMP / cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`**: İkili maskedeki beyaz bölgelerin sınır noktalarını (konturları) çıkarır. `RETR_CCOMP` iki seviyeli hiyerarşi (dış sınır + iç delikler) verdiği için koyu/kırmızı zeminli kartlarda zeminin içindeki simge deliklerini de yakalar; `RETR_EXTERNAL` yalnızca en dış kart sınırını bulurken kullanılır.
8. **`cv2.boundingRect(c)`**: Konturu saran eksenlere paralel en küçük dikdörtgeni `(x, y, w, h)` döner. Kenara değen konturları atmak ve kaba en/boy oranını filtrelemek için kullanılır.
9. **`cv2.contourArea(c)`**: Konturun piksel² cinsinden alanını hesaplar. Gürültü/dev kontur filtrelemede, benzer alanlı pip grubu seçiminde ve `solidity` hesabında kullanılır.
10. **`cv2.convexHull(c, returnPoints=True/False)`**: Konturu saran en küçük dışbükey çokgeni (lastik bant gibi) bulur. `returnPoints=True` ile alanı/çevresi hesaplanır; `returnPoints=False` ile `convexityDefects` için köşe indeksleri alınır.
11. **`cv2.arcLength(c, True)`**: Kapalı konturun veya dışbükey zarfın çevresini (piksel uzunluğu) hesaplar. Dairesellik, `cevre_oran` ve `approxPolyDP` epsilon ölçeği için kullanılır.
12. **`cv2.approxPolyDP(c, eps, True)`**: Douglas–Peucker algoritmasıyla konturu daha az köşeli bir çokgene yaklaştırır. Simgelerde köşe sayısını (`kose`), telefon fotoğraflarında ise kartın 4 köşesini bulmak için kullanılır.
13. **`cv2.isContourConvex(yak)`**: Yaklaştırılan çokgenin dışbükey olup olmadığını kontrol eder. Telefon fotoğrafında bulunan 4 köşenin düzgün bir dörtgen olmasını doğrular.
14. **`cv2.convexityDefects(c, hull_idx)`**: Kontur ile dışbükey zarf arasındaki içe doğru çentikleri (girintileri) ve derinliklerini döner. Kalp/karo ve özellikle maça (2 çentik) vs sinek (3–4 çentik) ayrımında temel şekil özelliğidir.
15. **`cv2.minAreaRect(c)`** ve **`cv2.boxPoints(rect)`**: Konturu saran **dönmeye dayanıklı** en küçük alanlı dikdörtgeni ve bunun 4 köşesini verir. Dönük kartlarda simgenin gerçek en/boy oranını, dikdörtgenselliğini ve 4 köşe yedeğini üretir.
16. **`cv2.moments(c)`** ve **`cv2.HuMoments(m)`**: Konturun geometrik momentlerini (ağırlık merkezi `cx, cy` dahil) ve ölçek/dönme/ötelemeden bağımsız 7 Hu moment değişmezini hesaplar. `hu3` özelliği elmas vs kalp ayrımında en güçlü özelliktir (AYAR dengeli doğruluk %96,3).
17. **`cv2.drawContours(img, contours, idx, color, thickness)`**: Konturları görüntü üzerine çizer. `thickness=-1` verildiğinde konturun içini doldurarak sadece blob'un içindeki renk piksellerini ölçmek için maske üretir.
18. **`cv2.Canny(gray, alt, ust)`** ve **`cv2.dilate(mask, kernel)`** (`rutbe.py` ve `cekirdek.py`): `rutbe.py`'de `cv2.dilate` bulunan pip maskesini hafifçe genişleterek kenarlarını örter, `cv2.Canny` ise kartın merkez bölgesindeki çizgi/figür yoğunluğunu ölçerek `RESIM` (J/Q/K) kartlarını ayırır. `cekirdek.py`'de ise `kart_kontur_bul_kenar` yedeğinde açık renkli zeminlerde Otsu başarısız olduğunda kartın dış kenar sınırını bulmak için kullanılır.
19. **`cv2.GaussianBlur(img, (5, 5), 0)`** ve **`cv2.bilateralFilter(gri, 5, 50, 50)`**: `GaussianBlur` telefon fotoğraflarında Otsu/Canny öncesinde masa dokusu gürültüsünü bastırır. `bilateralFilter` (`rutbe.py`) ise **kenar koruyan yumuşatma** yapar: kağıt/parşömen dokusunu yumuşatırken resim kartlarındaki belirgin figür çizgilerini korur (Canny yanlış `RESIM` tetiklenmesini azaltır).
20. **`cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`**: Sınıf içi varyansı en aza indiren eşik değerini otomatik (Otsu) seçerek görüntüyü ikili (0/255) maskeye çevirir. Telefon fotoğrafında beyaz kartı (`V - 2*S` skoru yüksek) masadan ayırmak için kullanılır.
21. **`cv2.getPerspectiveTransform(src, dst)`** ve **`cv2.warpPerspective(img, M, (224, 224))`**: Bulunan 4 kart köşesinden 224×224 hedef karesine 3×3 homografi matrisi hesaplar ve eğik/perspektifli kartı düzleştirerek kırpar.

---

## (ii) 8 Olası Hoca Sorusu ve Sayılarla Kısa Cevaplar

### 1. "Bu eşikleri kafandan mı yazdın, nasıl seçtin?"
Hayır, tahminle yazılmadı. Kaggle `train` kümesinden takım başına 120 kartlık **AYAR (480 kart)** alt kümesi ayırdık; tüm özelliklerin histogram/scatter dağılımlarını çizdik ve tek eşikli dengeli doğruluk tablosundan seçtik (`sonuc_ayar_dogrulama_b.json`: örneğin kırmızıda `hu3` %96,3, `tepe_say` %88,9; siyahta `kusur_say` %86,3, `kose` %85,1, `cevre_oran` %84,1). Güven ölçeğini ise AYAR ile çakışmayan **DOĞRULAMA-B (400 kart)** kapsama–doğruluk eğrisinden seçip `ESIKLER` sözlüğünde dondurduk.

### 2. "Neden sabit köşe ROI yöntemini bıraktın?"
İlk denemede sol üst köşeden sabit bir pencere kesip 4 kat büyüttük; ancak 20 rastgele kartta gözle incelediğimizde kartların yaklaşık yarısında ROI simgeyi ıskaladı (`ciktilar/grafikler/takim/a2_roi_20kart.png`). Çünkü veri setindeki kartların önemli bir kısmı eğik, elde tutuluyor veya arka planlı; köşe konumu sabit değil. Bu yüzden konumdan ve dönmeden bağımsız **tüm kartta aday blob + grup seçimi** yöntemine geçtik.

### 3. "Uçtan uca başarı oranın neden %68–%83 civarında?"
Çünkü sistem emin olmadığı kartlarda yanlış tahmin yapmak yerine `"emin degil"` diyor ve uçtan uca hesapta karar verilmeyen tüm kartlar yanlış sayılıyor. İlk sürümde uçtan uca %61–%63 bandındaydı; resim kartı köşe iş birliği, `grup tutarsiz` kapamasız yedeği ve merkez-yakınlık As kuralı eklendikten sonra karar verilenlerde takım doğruluğu Kaggle TEST'te **%86,4** (uçtan uca **%68,5**), bağımsız telefon fotoğraflarında **%98,5 (130/132)** (uçtan uca **%83,3**; sayılı **%100,0**, 104/104) oldu. Tam kart uçtan uca doğruluğu ise TEST'te **%46,9**, bağımsız sette **%51,9**'a yükseldi. Kapsama–doğruluk eğrisinde güven eşiğini gevşetip kapsamayı daha da artırmak mümkün ama o zaman doğruluk düşüyor.

### 4. "Veri sızıntısı (data leakage) var mı? Test kümesine kaç kez baktın?"
Eşik ve özellik seçimi yalnızca `AYAR` (480) ve güven çalışma noktası `DOĞRULAMA-B` (400, 0 çakışma) üzerinde yapıldı; ardından `ESIKLER` ve `KART_BULMA` donduruldu (`esik_kontrol()`). **Kaggle TEST (260)** ve **bağımsız DEĞERLENDİRME (156)** yalnızca eşikler dondurulduktan sonra çalıştırıldı ve sonuçlara bakılarak hiçbir ayar değiştirilmedi. Dürüstlük açısından şunu da açıkça belirttik: ilk denemede `valid` sonuçlarını gördüğümüz için `valid` tam tarafsız sayılmadı, yalnızca ikinci kontrol olarak bırakıldı; ayrıca `playing-cards-master` kart bulma yöntemi sadece `-001` (52 kart) üzerinde geliştirilip `-002..-005` (156 kart) üzerinde test edildi.

### 5. "Neden %100 değil? Hatalar nereden geliyor?"
Kaggle TEST'teki **27 yanlış kararın** tamamını görselden ayırdık (`hata_ayristirma_test.json`):
- **14'ü yanlış blob grubu** (9'u resim kartı elbise/yüz parçası, 4'ü süslü/zor sayılı kart, 1'i as),
- **9'u çift içi şekil hatası** (4'ü yıpranmış dokulu parşömen deste, 4'ü küçük/bulanık maça–sinek karışması, 1'i çizgiye değen kupa/maça),
- **4'ü saf renk hatası** (tamamı siyah zeminde altın, beyaz veya mavi simgeli standart dışı desteler; normal kırmızı/siyah destelerde saf renk hatası **0**).

### 6. "Bağımsız testte doğruluk (%98,4) neden Kaggle'dan (%86,1) daha yüksek?"
Bağımsız set (`playing-cards-master`) tek bir standart kırmızı/siyah desteden temiz telefon fotoğraflarından oluşuyor; Kaggle ise çok sayıda farklı, süslü, siyah zeminli ve yıpranmış desteyi bir arada içeriyor. İlk sürümde bağımsız sette `5×5` kapamanın köşe pip'ini yapıştırması yüzünden `spades` kapsaması %39'da kalıyordu; `grup tutarsiz` durumunda kapamasız yedek geçiş eklenince bağımsız set kapsaması %65,4'ten **%82,1**'e, `spades` kapsaması %39,0'dan **%80,5**'e (%100 doğruluk) ve uçtan uca doğruluk %61,5'ten **%80,8**'e çıktı.

### 7. "Resim kartları (J, Q, K) ve As kartları neden daha zayıftı, nasıl çözdünüz?"
Yöntemimizin ana varsayımı "kartta aynı boyda birden çok simge tekrar eder" şeklindedir.
- **Resim kartları:** İlk sürümde figür içindeki elbise/yüz/süs desenleri `n² × alan` skorunu kazanabiliyordu. `tam_kart_tahmin` ile `rutbe.py` `RESIM` tespit ettiğinde, `cekirdek.py` kapamasız morfoloji + `merkez_disi_filtre(pay=50)` ile orta figürü maskeleyip köşe simgelerine bakıyor (resim kartı takım doğruluğu TEST %71,4 → **%76,2**, bağımsız %68,8 → **%89,5**).
- **As kartları:** İlk sürümde mutlak alan eşiği (`2000–2500 px²`) standart destelerdeki küçük As'ları eliyordu (`f_deg` 0/12). `tek_merkez_as_bul` ile kart merkezine `≤ 18 px` mesafede ve kendisiyle benzer boyutta (`≥ %55`) başka pip olmayan tek büyük simgeyi (`≥ 600 px²`) As olarak yakalayıp takımını da doğrudan bu merkez simgeden okuyoruz; böylece As tam kart uçtan uca başarısı TEST'te %20,0 → **%55,0** (11/20), bağımsız sette %0,0 → **%66,7** (8/12, karar verilenlerde %100) oldu (`n<30` uyarısı saklıdır).

### 8. "Neden derin öğrenme kullanmadın? Peki kartın rütbesini (ör. Kupa 7) de bulabilir miydin?"
Ders kısıtı gereği yalnızca klasik görüntü işleme yöntemleri kullandık; bu sayede her kararın nedenini (hangi kontur seçildi, hangi özellik eşiği geçti) tam açıklayabiliyoruz. Rütbe için sayılı kartlarda bulunan pip sayısının (`n_blob`) gerçek rütbeyle eşleşme oranını ölçtük (`analiz_sonuclari.json`): Kaggle TEST'te **%62,41 (88/141)**, bağımsız sette **%41,77 (33/79)**. Pip saymak tek başına güvenilir değil (bazı pipler kenarda veya gruptan düşebiliyor); tam rütbe tanıma için ayrı bir köşe şablon eşleme (`cv2.matchTemplate`) adımı gerekir.

---

## (iii) 3 Dakikalık Sunum Akışı (6 Madde — Takım + Rütbe)

1. **Problem ve Kısıt (0:00 – 0:25):** İskambil kartından takım (4 sınıf) ve rütbe (11 sınıf: `A, 2..10, RESIM`) tahminini derin öğrenme olmadan klasik OpenCV yöntemleriyle yapmak. İki veri seti: Kaggle (7509 train / 260 valid / 260 test) ve bağımsız telefon fotoğrafları (`playing-cards-master`, 208 fotoğraf = 52 kart).
2. **Neden Sabit ROI'den Vazgeçtik ve Çekirdek Takım Yöntemi (0:25 – 1:05):** `a2_roi_20kart.png` ile sabit köşe penceresinin eğik/arka planlı kartlarda ıskaladığını göster. `cekirdek.py` akışını anlat: HSV kırmızı + uyarlamalı koyu maske → `n² × alan` ile pip grubu → dönmeye dayanıklı medyan özellikler (`hu3`, radyal tepe, dikdörtgensellik, `convexityDefects`, çevre/hull, köşe) → güven + 3 oylu karar.
3. **Mekanizma Deneyi, Rütbe Modülü (`rutbe.py`) ve Resim Kartı İş Birliği (1:05 – 1:45):** `g2_f1_fdeg_spades_19.png` üzerinden `5×5` kapamanın köşe pip'ini ana pip'e yapıştırdığını göster; `rutbe.py`'de kapamasız `3×3` açma, grup medyanına göre köşe ayıklama ve merkez Canny kenar yoğunluğu (`RESIM` / belirsiz / sayılı-As) adımlarını anlat. Ardından `tam_kart_tahmin` iş birliğini vurgula: `RESIM` tespit edilince merkez figür (`pay=50`) maskelenip köşe simgelerinden takım okunuyor (bağımsız resim kartı takım doğruluğu %68,8 → **%89,5**).
4. **Dürüst Değerlendirme Sonuçları (1:45 – 2:15):** `ozet_test.png` ve `g2_f2_test_karisiklik.png` ile üç sayıyı birlikte ver:
   - **Takım:** TEST %85,9 (uçtan uca **%68,1**; sayılı %87,8, resim %80,5); bağımsız **%97,7** (uçtan uca **%82,7**; sayılı **%100,0** [104/104], `spades` kapsama %39,0 → **%80,5**).
   - **Rütbe:** VALID **%88,0** (uçtan uca **%64,6**); TEST **%77,3** (uçtan uca **%58,8**; RESİM %98,2); bağımsız %76,4 (uçtan uca **%62,2**; RESİM %100,0).
   - **Tam kart:** VALID karar verilenlerde **%79,5** (uçtan uca **%52,3**), TEST karar verilenlerde **%71,1** (uçtan uca **%47,3**), bağımsız karar verilenlerde **%73,6** (uçtan uca **%51,9**).
5. **Rastgele Demo, 6 Yanlış ve "Emin Değil" Örnekleri (2:15 – 2:45):** `g2_f2_demo_20kart.png` (20 rastgele kart, cherry-pick yok: doğru tam kartlar + `"emin değil"` + yanlışlar) ve `g2_f2_yanlis_6kart.png` (dokulu/süslü kartların RESİM kolunu tetiklemesi) üzerinden sistemin ne zaman bilip ne zaman çekildiğini göster.
6. **Sınırlar ve Canlı Tek Kart Demo (2:45 – 3:00):** Standart dışı siyah/altın destelerdeki renk sınırını ve `J/Q/K` ayrımı yapılmadığını söyle; terminalden `python demo.py "<resim>" --kes --debug` ile 4 panelli canlı tek kart çalıştırıp (HSV maskesi + Canny + özellik özeti) sunumu bitir.

---

## (iii-ek) 1 Dakikalık "Mekanizma Deneyi" Anlatımı

> **0:00–0:20 (Gözlem):** Bağımsız telefon fotoğraflarında (`playing-cards-master`) iki şaşırtıcı bulgu gördük: `spades` kapsaması %39'a düşmüş, sayılı kartlarda ise `n_blob - gerçek_rütbe = -2` tam 22 kez tekrarlanmıştı. `g2_f1_fdeg_spades_19.png` ve `d < 0` görsellerini incelediğimizde ikisinin de tek bir ortak mekanizmadan çıktığını gördük: takım maskesindeki **`5×5` morfolojik kapama**, üst-sol ve alt-sağ köşe simgelerini hemen yanındaki iki büyük pip'e yapıştırıyordu.
>
> **0:20–0:40 (Keşif — `-001`):** Bu yapışma `clubs`'ta 2 pip'in `solidity`'sini 0,70'in altına düşürüp filtrede kaybetmesine (`d = -2`), `spades`'te ise `sol_std`'yi 0,06'nın üstüne çıkarıp 19 kartın `"grup tutarsiz"` olarak reddedilmesine yol açıyordu. Takım pipeline'ını bozmadan `rutbe.py`'de **kapamasız `3×3` açma** kullandık; geliştirme kümesi `-001` (36 sayılı kart) üzerinde `n_blob == rütbe` oranı **%58,33'ten (21/36) %91,67'ye (33/36)** sıçradı.
>
> **0:40–1:00 (Bağımsız Doğrulama ve Takım Yedeği — `f_deg`):** Bu mekanizma gerçekten genelliyor mu diye hiç dokunulmamış **108 bağımsız sayılı kartta** (`f_deg`) tek sefer doğruladık: rütbede eski `5×5` kapama **45/108 (%41,67)** verirken kapamasız `3×3` açma **73/108 (%67,59)** verdi (**+25,92 puan**). Ardından aynı mekanizmayı takım modülüne de (`grup tutarsiz` çıktığında kapamasız yedek geçiş) ekledik: `f_deg`'de `spades` kapsaması **%39,0'dan %80,5'e** (%100 doğruluk), genel takım uçtan uca doğruluğu **%64,7'den %80,8'e** (126/156) sıçradı.

---

## (iv) Rütbe Tanıma (`rutbe.py`) — Ek Hoca Soruları ve Cevapları

### 9. "Neden J, Q, K (Vale, Kız, Papaz) ayrımı yapmadın?"
Çünkü pip sayma ve merkez kenar yoğunluğu (Canny) yöntemleriyle resim kartı ile sayılı kartı **%98–%100** (TEST 54/55, bağımsız 32/32) doğrulukla ayırabiliyoruz; ancak Vale, Kız ve Papaz arasındaki fark yalnızca köşedeki küçük `J / Q / K` harfinde (veya figür çiziminde). Bu harfleri klasik yöntemle okumak için şablon eşleme (`cv2.matchTemplate`) veya OCR gerekir; Kaggle'daki çok sayıda farklı yazı tipi ve eğik kartta tek şablon genellemediği için J/Q/K'yı tek `RESIM` sınıfında topladık.

### 10. "Rütbede uçtan uca başarı neden ~%58, tam kartta neden ~%40?"
İki nedeni var: (1) Güven filtresi (`rutbe emin degil`) emin olmadığı kartlarda karar vermiyor — rütbede kapsama %74–%80, karar verilenlerde doğruluk %74–%79 (sayılıda ±1 doğruluk %72–%75), ama uçtan uca hesapta karar verilmeyenler yanlış sayıldığı için ~%58'e düşüyor. (2) Tam kartta hem takım hem rütbe **aynı anda** karar verip doğru çıkmak zorunda (iki bağımsız kapsama çarpılıyor: ~%73 × ~%74 ≈ %54–%60 ortak kapsama), bu yüzden tam kart uçtan uca **%39–%42** (karar verilen tam kartlarda **%63–%70**), ayrıca **%20–%28** kartta kısmi doğru (biri doğru, diğeri emin değil) çıkıyor.

### 11. "Rütbe modülü ne zaman `'rutbe emin degil'` diyor?"
Altı açık kuraldan biri tetiklendiğinde:
1. Merkez Canny kenar yoğunluğu belirsiz bölgedeyse (`[0,06, 0,21)` — süslü sayılı kartlar ve sade resim kartları),
2. Hiç pip adayı bulunamadıysa (`aday yok`),
3. `n == 1` ama tek pip küçükse (`< 2000 px²` — kırık 2/3 kartlarının As sanılmasını önler),
4. `2 ≤ n ≤ 10` ama medyan pip alanı `< 250 px²` ise (yalnızca köşe simgeleri seçilmişse),
5. Grup içi alan değişimi `alan_cv > 0,10` ise (tutarsız grup),
6. Sayım `n > 10` çıktıysa.
Bu karar takım modülünün `"emin degil"` kararından tamamen bağımsızdır.

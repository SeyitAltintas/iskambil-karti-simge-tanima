# Hoca Sunumu ve Soru-Cevap Hazırlığı

Bu belge `cekirdek.py` (~245 satır) üzerinden hocaya yapılacak 3 dakikalık sunum ve olası sorulara sayılarla destekli kısa cevaplar için hazırlanmıştır. Tüm sayılar `rapor.md` ve `ciktilar/` altındaki JSON/CSV dosyalarından alınmıştır.

---

## (i) `cekirdek.py`'de Kullanılan OpenCV (`cv2`) Fonksiyonları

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
18. **`cv2.minEnclosingCircle(c)`**: Konturu tamamen içine alan en küçük çemberin merkez ve yarıçapını bulur. Alanın bu çember alanına oranı (`daire_oran`) şeklin dolgunluğunu ölçer.
19. **`cv2.GaussianBlur(img, (5, 5), 0)`**: 5×5 Gauss çekirdeğiyle görüntüyü hafifçe yumuşatır. Telefon fotoğraflarında Otsu eşiklemeden önce ahşap masa dokusundaki yüksek frekanslı gürültüyü bastırır.
20. **`cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`**: Sınıf içi varyansı en aza indiren eşik değerini otomatik (Otsu) seçerek görüntüyü ikili (0/255) maskeye çevirir. Telefon fotoğrafında beyaz kartı (`V - 2*S` skoru yüksek) masadan ayırmak için kullanılır.
21. **`cv2.getPerspectiveTransform(src, dst)`** ve **`cv2.warpPerspective(img, M, (224, 224))`**: Bulunan 4 kart köşesinden 224×224 hedef karesine 3×3 homografi matrisi hesaplar ve eğik/perspektifli kartı düzleştirerek kırpar.

---

## (ii) 8 Olası Hoca Sorusu ve Sayılarla Kısa Cevaplar

### 1. "Bu eşikleri kafandan mı yazdın, nasıl seçtin?"
Hayır, tahminle yazılmadı. Kaggle `train` kümesinden takım başına 120 kartlık **AYAR (480 kart)** alt kümesi ayırdık; tüm özelliklerin histogram/scatter dağılımlarını çizdik ve tek eşikli dengeli doğruluk tablosundan seçtik (`sonuc_ayar_dogrulama_b.json`: örneğin kırmızıda `hu3` %96,3, `tepe_say` %88,9; siyahta `kusur_say` %86,3, `kose` %85,1, `cevre_oran` %84,1). Güven ölçeğini ise AYAR ile çakışmayan **DOĞRULAMA-B (400 kart)** kapsama–doğruluk eğrisinden seçip `ESIKLER` sözlüğünde dondurduk.

### 2. "Neden sabit köşe ROI yöntemini bıraktın?"
İlk denemede sol üst köşeden sabit bir pencere kesip 4 kat büyüttük; ancak 20 rastgele kartta gözle incelediğimizde kartların yaklaşık yarısında ROI simgeyi ıskaladı (`ciktilar/a2_roi_20kart.png`). Çünkü veri setindeki kartların önemli bir kısmı eğik, elde tutuluyor veya arka planlı; köşe konumu sabit değil. Bu yüzden konumdan ve dönmeden bağımsız **tüm kartta aday blob + grup seçimi** yöntemine geçtik.

### 3. "Uçtan uca başarı oranın neden %61–%63 civarında?"
Çünkü sistem emin olmadığı kartlarda yanlış tahmin yapmak yerine `"emin degil"` diyor ve uçtan uca hesapta karar verilmeyen tüm kartlar yanlış sayılıyor. Karar verdiği kartlarda doğruluk Kaggle TEST'te **%85,86 (164/191)**, sayılı kartlarda **%90,07 (127/141)**; bağımsız telefon fotoğraflarında **%94,12 (96/102)**, sayılı kartlarda **%100,00 (79/79)**. Kapsama ise TEST'te %73,46, bağımsız sette %65,38 olduğu için uçtan uca %63,08 ve %61,54 çıkıyor. Kapsama–doğruluk eğrisinde güven eşiğini gevşetip kapsamayı artırmak mümkün ama o zaman doğruluk düşüyor.

### 4. "Veri sızıntısı (data leakage) var mı? Test kümesine kaç kez baktın?"
Eşik ve özellik seçimi yalnızca `AYAR` (480) ve güven çalışma noktası `DOĞRULAMA-B` (400, 0 çakışma) üzerinde yapıldı; ardından `ESIKLER` ve `KART_BULMA` donduruldu (`esik_kontrol()`). **Kaggle TEST (260)** ve **bağımsız DEĞERLENDİRME (156)** yalnızca eşikler dondurulduktan sonra çalıştırıldı ve sonuçlara bakılarak hiçbir ayar değiştirilmedi. Dürüstlük açısından şunu da açıkça belirttik: ilk denemede `valid` sonuçlarını gördüğümüz için `valid` tam tarafsız sayılmadı, yalnızca ikinci kontrol olarak bırakıldı; ayrıca `playing-cards-master` kart bulma yöntemi sadece `-001` (52 kart) üzerinde geliştirilip `-002..-005` (156 kart) üzerinde test edildi.

### 5. "Neden %100 değil? Hatalar nereden geliyor?"
Kaggle TEST'teki **27 yanlış kararın** tamamını görselden ayırdık (`hata_ayristirma_test.json`):
- **14'ü yanlış blob grubu** (9'u resim kartı elbise/yüz parçası, 4'ü süslü/zor sayılı kart, 1'i as),
- **9'u çift içi şekil hatası** (4'ü yıpranmış dokulu parşömen deste, 4'ü küçük/bulanık maça–sinek karışması, 1'i çizgiye değen kupa/maça),
- **4'ü saf renk hatası** (tamamı siyah zeminde altın, beyaz veya mavi simgeli standart dışı desteler; normal kırmızı/siyah destelerde saf renk hatası **0**).

### 6. "Bağımsız testte karar verilenlerde doğruluk (%94,12) neden Kaggle'dan (%85,86) daha yüksek?"
İki ihtimal var ve bunları ayırt etmek gerekir: Birincisi, bağımsız sette kapsama daha düşük (%65,38 vs %73,46; özellikle `spades` %39,02) — yani sistem daha seçici davranıp zor kartları `"emin degil"`e atmış olabilir (**seçicilik etkisi**). İkincisi, bağımsız set tek bir standart kırmızı/siyah desteden oluşuyor. Adil karşılaştırma olan **uçtan uca doğrulukta** iki set neredeyse aynı (**%63,08** vs **%61,54**, %95 Wilson güven aralıkları örtüşüyor).

### 7. "Resim kartları (J, Q, K) ve As kartları neden daha zayıf?"
Yöntemimizin ana varsayımı "kartta aynı boyda birden çok simge tekrar eder" şeklindedir. Resim kartlarında yalnızca 2 köşe simgesi varken figür içindeki elbise/yüz/süs desenleri çok sayıda benzer alanlı kontur üretip `n² × alan` skorunu kazanabiliyor (TEST'te resim kartları %71,43, bağımsızda 11/16). As kartlarında ise tek büyük pip olduğu için `tek blob` kuralı devreye giriyor; mutlak alan eşiği (`2500–12000 px²`) desteye göre değiştiği için örnek sayısı az (`n<30`, güvenilmez).

### 8. "Neden derin öğrenme kullanmadın? Peki kartın rütbesini (ör. Kupa 7) de bulabilir miydin?"
Ders kısıtı gereği yalnızca klasik görüntü işleme yöntemleri kullandık; bu sayede her kararın nedenini (hangi kontur seçildi, hangi özellik eşiği geçti) tam açıklayabiliyoruz. Rütbe için sayılı kartlarda bulunan pip sayısının (`n_blob`) gerçek rütbeyle eşleşme oranını ölçtük (`analiz_sonuclari.json`): Kaggle TEST'te **%62,41 (88/141)**, bağımsız sette **%41,77 (33/79)**. Pip saymak tek başına güvenilir değil (bazı pipler kenarda veya gruptan düşebiliyor); tam rütbe tanıma için ayrı bir köşe şablon eşleme (`cv2.matchTemplate`) adımı gerekir.

---

## (iii) 3 Dakikalık Sunum Akışı (6 Madde)

1. **Problem ve Kısıt (0:00 – 0:25):** İskambil kartından simgeyi (hearts, diamonds, spades, clubs) derin öğrenme olmadan, yalnızca klasik OpenCV yöntemleriyle tanımak. İki veri seti: Kaggle (7509 train / 260 valid / 260 test) ve bağımsız telefon fotoğrafları (`playing-cards-master`, 208 fotoğraf = 52 kart).
2. **Neden Sabit ROI'den Vazgeçtik? (0:25 – 0:50):** `a2_roi_20kart.png` görselini göster. Eğik, elde tutulan ve arka planlı kartlarda sabit köşe penceresi yaklaşık yarı yarıya ıskaladığı için tüm karttan **aday blob + grup seçimi** yaklaşımına geçtik.
3. **Çekirdek Algoritma — `cekirdek.py` (0:50 – 1:40):** 4 adımı akış şeması üzerinden anlat: (1) HSV kırmızı + uyarlamalı koyu maske + morfoloji + `RETR_CCOMP`, (2) alan/kenar/en-boy/solidity filtresi + `n² × alan` ile en güçlü pip grubu, (3) dönmeye dayanıklı grup medyan özellikleri (`hu3`, radyal tepe, dikdörtgensellik, `convexityDefects`, çevre/hull oranı, köşe sayısı), (4) güven kontrolü → renk → 3 oylu şekil kararı.
4. **Eşik Seçimi ve Sızıntı Önlemleri (1:40 – 2:05):** Özellik ve eşikler `AYAR` (480), güven çalışma noktası `DOĞRULAMA-B` (400, 0 çakışma) üzerinden seçildi (`d2_kapsama_dogruluk_egrisi.png`), `ESIKLER` donduruldu. Telefon fotoğraflarında kart kesme (`V - 2*S` + Otsu + `approxPolyDP` + `warpPerspective`) sadece `-001` (52 kart) üzerinde geliştirildi (`f4_deg_24kart.png`).
5. **Sonuçlar ve Hata Analizi (2:05 – 2:40):** Karışıklık matrislerini göster (`ozet_test.png`, `ozet_f_deg.png`). Üç sayıyı birlikte söyle:
   - Kaggle TEST: kapsama **%73,46**, karar verilenlerde **%85,86** (sayılı **%90,07**), uçtan uca **%63,08**.
   - Bağımsız DEĞERLENDİRME: kart bulma **156/156**, kapsama **%65,38**, karar verilenlerde **%94,12** (sayılı **%100,00**), uçtan uca **%61,54**.
   - `e_test_15_yanlis.png` üzerinden 27 yanlışı özetle: 14 yanlış blob grubu (çoğu resim kartı), 9 çift içi şekil, 4 standart dışı renk.
6. **Sınırlar ve Canlı Tek Kart Demo (2:40 – 3:00):** Resim kartları (%68–%71), düşük kapsama (özellikle bağımsız `spades` %39) ve açık zeminde kart bulma sınırını dürüstçe söyle; terminalden `python cekirdek.py "<resim>" [--kes]` ile tek bir kartı canlı çalıştırıp bitir.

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

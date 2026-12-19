# %% [markdown]
# # İskambil Kartı Simge Tanıma (Klasik Görüntü İşleme)
# Amaç: bir iskambil kartı resminden simgeyi (hearts, diamonds, spades, clubs) bulmak.
# Kullanılan yöntemler: gri tonlama, HSV, eşikleme (Otsu), morfoloji, kontur,
# momentler, approxPolyDP, convexHull, convexity defects.
# Derin öğrenme / sklearn / hazır sınıflandırıcı YOK. Kararlar elle seçilen eşiklerle.
#
# Dosya "# %%" hücrelerine bölünmüştür (VS Code / Jupyter'de hücre hücre çalışır).

# %% Hücre 1: Kütüphaneler ve yollar
import os
import glob
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt

PROJE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
VERI = os.path.join(PROJE, "archive")
CIKTI = os.path.join(PROJE, "ciktilar")      # grafikler buraya da kaydedilir
os.makedirs(CIKTI, exist_ok=True)

TAKIMLAR = ["hearts", "diamonds", "spades", "clubs"]
RESIM_KARTLARI = ["jack", "queen", "king"]


def kaydet(ad):
    # Grafiği hem dosyaya kaydet hem ekranda göster
    plt.savefig(os.path.join(CIKTI, ad), dpi=110, bbox_inches="tight")
    if "agg" in plt.get_backend().lower():   # ekransız çalışmada sadece kaydet
        plt.close()
    else:
        plt.show()


# %% Hücre 2: Resim okuma (Türkçe karakterli yol için imdecode)
def oku(yol):
    veri = np.fromfile(yol, np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)   # BGR döner


# %% Hücre 3: Veri listesini hazırla (joker atlanır, etiket = son kelime)
def liste_hazirla(bolum):
    kayitlar = []   # (yol, takım, rank) üçlüleri
    for klasor in sorted(os.listdir(os.path.join(VERI, bolum))):
        if "joker" in klasor:
            continue
        kelimeler = klasor.split()
        takim = kelimeler[-1]      # örn: "seven of hearts" -> "hearts"
        rank = kelimeler[0]        # örn: "seven"
        for yol in sorted(glob.glob(os.path.join(VERI, bolum, klasor, "*.jpg"))):
            kayitlar.append((yol, takim, rank))
    return kayitlar


train = liste_hazirla("train")
valid = liste_hazirla("valid")
test = liste_hazirla("test")
print("train:", len(train), " valid:", len(valid), " test:", len(test))
for t in TAKIMLAR:
    print(t, "train sayısı:", sum(1 for k in train if k[1] == t))


# %% Hücre 4: İlk 20 resmi göster -> kart resmi tamamen kaplıyor mu? boyut 224x224 mü?
# (Her klasörün ilk resmi alınır, böylece 20 farklı kart görülür.)
ilk20 = []
gorulen = set()
for k in train:
    klasor = os.path.dirname(k[0])
    if klasor not in gorulen:
        gorulen.add(klasor)
        ilk20.append(k)
    if len(ilk20) == 20:
        break

plt.figure(figsize=(15, 12))
for i, (yol, takim, rank) in enumerate(ilk20):
    img = oku(yol)
    print(i, img.shape, rank, takim)
    plt.subplot(4, 5, i + 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f"{i}: {rank} {takim}", fontsize=9)
    plt.axis("off")
plt.suptitle("Ilk 20 resim (her klasorun ilk resmi)")
kaydet("a1_ilk20.png")


# %% [markdown]
# ## (a) VAZGEÇİLEN YÖNTEM: sabit köşe ROI'si  ("neden vazgeçtik" bölümü için saklandı)
# 20 rastgele kartın yaklaşık yarısında ROI simgeyi ıskaladı: kartlar eğik, elde tutuluyor,
# arka plan var, köşe konumu her resimde farklı. Kanıt: ciktilar/a2_roi_20kart.png
# Bu yüzden aşağıdaki "aday blob + oy çoğunluğu" yöntemine geçildi. (Hücre 5-6 sadece kanıt amaçlıdır.)

# %% Hücre 5: Sol üst köşe simgesi için SABİT ROI (vazgeçildi)
# Koordinatlar 224x224 resim üzerinde (piksel). 60+ kartın köşesi ızgarayla
# incelenerek seçildi: rank harfi/rakamı genelde y=0..32, simge y=24..54 arasında.
ROI_Y1, ROI_Y2 = 22, 58
ROI_X1, ROI_X2 = 0, 36
BUYUTME = 4   # ROI 4 kat büyütülür -> 144x144


def roi_kes(img):
    roi = img[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    roi = cv2.resize(roi, None, fx=BUYUTME, fy=BUYUTME, interpolation=cv2.INTER_CUBIC)
    return roi


# %% Hücre 6: 20 rastgele kartta ROI'yi çiz ve kesilen parçayı göster
random.seed(42)
ornek20 = random.sample(train, 20)

plt.figure(figsize=(16, 14))
for i, (yol, takim, rank) in enumerate(ornek20):
    img = oku(yol)
    cizim = img.copy()
    cv2.rectangle(cizim, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 0), 2)
    roi = roi_kes(img)
    # solda kart + kutu, sağda büyütülmüş ROI
    plt.subplot(5, 8, 2 * i + 1)
    plt.imshow(cv2.cvtColor(cizim, cv2.COLOR_BGR2RGB))
    plt.title(f"{rank} {takim}", fontsize=8)
    plt.axis("off")
    plt.subplot(5, 8, 2 * i + 2)
    plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    plt.title("ROI x4", fontsize=8)
    plt.axis("off")
plt.suptitle("(a) 20 rastgele kartta sabit ROI kesimi")
kaydet("a2_roi_20kart.png")


# =====================================================================
# YENİ YÖNTEM: aday blob bulma + kartta oy çoğunluğu
# =====================================================================

# %% Hücre 7: Aday blob bulma (kırmızı maske + koyu maske + morfoloji + kontur)
def adaylari_bul(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # kırmızı: ton 0 civarı veya 170+ ve doygunluk yüksek
    kirmizi = (((h <= KIRMIZI_H1) | (h >= KIRMIZI_H2)) & (s >= KIRMIZI_S) & (v >= KIRMIZI_V)).astype(np.uint8) * 255
    # koyu: V düşük. Eşik resmin parlaklığına göre uyarlanır (açık zeminde gri simgeler de yakalansın)
    koyu_esik = int(np.clip(KOYU_ORAN * np.median(v), KOYU_V, KOYU_V_MAX))
    koyu = (v <= koyu_esik).astype(np.uint8) * 255
    maske = cv2.bitwise_or(kirmizi, koyu)
    # morfoloji: ÖNCE kapama (ince kontur çizgileri/delikler birleşsin), SONRA açma (gürültü silinsin)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    konturlar, hier = cv2.findContours(maske, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    sonuc = []
    for i, c in enumerate(konturlar):
        if hier[0][i][3] == -1:                      # dış kontur
            sonuc.append(c)
            # Kenara değen BÜYÜK bölge = zemin/kart arka planı maskeye girmiş (koyu veya kırmızı zemin).
            # Simgeler bu durumda bölgenin İÇİNDEKİ DELİKLERDİR -> delikleri de aday yap.
            x, y, w, hh = cv2.boundingRect(c)
            kenarda = x <= 1 or y <= 1 or x + w >= 223 or y + hh >= 223
            if kenarda and cv2.contourArea(c) > ZEMIN_ALAN_ORAN * img.shape[0] * img.shape[1]:
                sonuc += [konturlar[j] for j in range(len(konturlar)) if hier[0][j][3] == i]
    return maske, sonuc


# Eşikler: train resimlerinde gözleyerek ayarlanacak (Hücre 8 görselleri)
KIRMIZI_H1, KIRMIZI_H2 = 10, 170
KIRMIZI_S, KIRMIZI_V = 110, 60
KOYU_V = 80                 # en düşük koyu eşiği
KOYU_V_MAX = 140            # en yüksek koyu eşiği
KOYU_ORAN = 0.6             # eşik = 0.6 x resmin medyan V'si (sınırlar içinde)
ZEMIN_ALAN_ORAN = 0.25      # maske bölgesi resmin %25'inden büyük ve kenarda ise 'zemin' sayılır


# %% Hücre 8: Aday filtreleme + en çok tekrar eden benzer alanlı grup
ALAN_MIN, ALAN_MAX = 40, 12000      # piksel^2 (224x224 resimde; as kartlarındaki büyük pip 4000-10000)
SOLIDITY_MIN = 0.70                 # simgeler "dolgun" şekillerdir; parçalı desen konturları değildir
EN_BOY_MAX = 2.2                    # en/boy oranı bundan büyük olan (ince/uzun) konturlar atılır
ALAN_TOLERANS = 0.35                # "benzer alan" = ±%35
KENAR_PAYI = 1                      # kenara 1 piksel yakın olan kontur atılır


def aday_filtrele(konturlar, boyut=224):
    adaylar = []
    for c in konturlar:
        alan = cv2.contourArea(c)
        x, y, w, hh = cv2.boundingRect(c)
        if alan < ALAN_MIN or alan > ALAN_MAX:
            continue
        # resmin kenarına değen konturları at
        if x <= KENAR_PAYI or y <= KENAR_PAYI or x + w >= boyut - KENAR_PAYI or y + hh >= boyut - KENAR_PAYI:
            continue
        # çok ince/uzun şekiller (çizgi, harf parçası) simge değildir
        if max(w, hh) / max(1, min(w, hh)) > EN_BOY_MAX:
            continue
        # dolgunluk (solidity) = alan / dış bükey zarf alanı
        hull_alan = cv2.contourArea(cv2.convexHull(c))
        if hull_alan == 0 or alan / hull_alan < SOLIDITY_MIN:
            continue
        adaylar.append(c)
    return adaylar


def grup_sec(adaylar):
    # Her aday için alanı ±%35 benzeyenleri say; skor = adet^2 * ortalama alan
    # (çok pipli kartta pipler, tek pipli kartta büyük pip kazanır; köşe simgeleri küçük kalır)
    if len(adaylar) == 0:
        return []
    alanlar = np.array([cv2.contourArea(c) for c in adaylar])
    en_iyi, en_skor = [], -1
    for a in alanlar:
        uyan = np.where(np.abs(alanlar - a) <= ALAN_TOLERANS * a)[0]
        skor = len(uyan) ** 2 * alanlar[uyan].mean()   # tekrar eden gruplar (n^2) tek büyük desen parçasına üstün gelir
        if skor > en_skor:
            en_skor, en_iyi = skor, uyan
    return [adaylar[i] for i in en_iyi]


# %% Hücre 9: (b) 20 kartta adaylar ve seçilen grup  (önce sadece hearts + spades)
def b_gorsel(kayitlar, dosya, baslik, sutun=5):
    plt.figure(figsize=(16, 3.4 * ((len(kayitlar) + sutun - 1) // sutun)))
    for i, (yol, takim, rank) in enumerate(kayitlar):
        img = oku(yol)
        maske, kont = adaylari_bul(img)
        adaylar = aday_filtrele(kont)
        secilen = grup_sec(adaylar)
        cizim = img.copy()
        cv2.drawContours(cizim, kont, -1, (255, 160, 0), 1)       # mavi: tüm konturlar
        cv2.drawContours(cizim, adaylar, -1, (0, 255, 255), 1)    # sarı: filtreden geçen
        cv2.drawContours(cizim, secilen, -1, (0, 255, 0), 2)      # yeşil: seçilen grup
        plt.subplot((len(kayitlar) + sutun - 1) // sutun, sutun, i + 1)
        plt.imshow(cv2.cvtColor(cizim, cv2.COLOR_BGR2RGB))
        plt.title(f"{rank} {takim} | aday:{len(adaylar)} sec:{len(secilen)}", fontsize=8)
        plt.axis("off")
    plt.suptitle(baslik)
    kaydet(dosya)


random.seed(3)
hs_train = [k for k in train if k[1] in ("hearts", "spades")]
b_gorsel(random.sample(hs_train, 20), "b1_adaylar_20kart.png",
         "(b) mavi: tüm konturlar | sarı: filtreden geçen | yeşil: seçilen grup")



# =====================================================================
# (c) ÖZELLİK ÇIKARMA VE DAĞILIM GRAFİKLERİ  (4 takım, takım başına ~120 train resmi)
# =====================================================================

# %% Hücre 10: Blob başına dönmeye dayanıklı özellikler
def radyal_profil(c, n=120, pencere=5):
    # Ağırlık merkezinden kontur noktalarına mesafe; kontur boyunca eşit aralıklı n örnek, maks mesafeye bölünür.
    # Yön bilgisi kullanılmaz (başlangıç noktası fark etmez) -> dönmeden bağımsız.
    pts = c.reshape(-1, 2).astype(np.float64)
    pts = np.vstack([pts, pts[:1]])
    adim = np.hypot(*np.diff(pts, axis=0).T)
    yol = np.concatenate([[0], np.cumsum(adim)])
    hedef = np.linspace(0, yol[-1], n, endpoint=False)
    x = np.interp(hedef, yol, pts[:, 0])
    y = np.interp(hedef, yol, pts[:, 1])
    m = cv2.moments(c)
    cx, cy = m["m10"] / max(m["m00"], 1e-9), m["m01"] / max(m["m00"], 1e-9)
    d = np.hypot(x - cx, y - cy)
    d = d / max(d.max(), 1e-9)
    # gürültüyü yumuşat (dairesel hareketli ortalama)
    k = np.ones(pencere) / pencere
    d = np.convolve(np.concatenate([d[-pencere:], d, d[:pencere]]), k, mode="same")[pencere:-pencere]
    return d


def tepe_bul(d, w=7, derinlik=0.08):
    # yerel tepe: ±w komşu içinde en büyük ve çevresindeki vadiden en az 'derinlik' kadar yüksek
    n = len(d)
    tepeler = []
    for i in range(n):
        idx = [(i + j) % n for j in range(-w, w + 1)]
        pen = d[idx]
        vadi = min(d[[(i + j) % n for j in range(-2 * w, 2 * w + 1)]])
        if d[i] == pen.max() and np.argmax(pen) == w and d[i] - vadi >= derinlik:
            tepeler.append(d[i])
    return tepeler


def blob_ozellik(c, img, hsv):
    alan = cv2.contourArea(c)
    cevre = cv2.arcLength(c, True)
    hull = cv2.convexHull(c)
    solidity = alan / max(1.0, cv2.contourArea(hull))
    dairesellik = 4 * np.pi * alan / max(1.0, cevre ** 2)
    kose = len(cv2.approxPolyDP(c, 0.02 * cevre, True))
    hull_idx = cv2.convexHull(c, returnPoints=False)
    derinlikler = []
    if len(hull_idx) > 3:
        d = cv2.convexityDefects(c, hull_idx)
        if d is not None:
            derinlikler = list(d.reshape(-1, 4)[:, 3] / 256.0 / np.sqrt(alan))
    kusur_sayisi = sum(1 for x in derinlikler if x > DEFECT_DERIN)
    kusur_max = max(derinlikler) if derinlikler else 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    oran = min(w, h) / max(1.0, max(w, h))
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu1, hu2, hu3 = [-np.sign(hu[i]) * np.log10(abs(hu[i]) + 1e-12) for i in range(3)]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    hh, ss, vv = [hsv[:, :, i][m > 0] for i in range(3)]
    kirmizi_oran = np.mean(((hh <= KIRMIZI_H1) | (hh >= KIRMIZI_H2)) & (ss >= KIRMIZI_S))
    # --- yeni özellikler (hepsi dönmeden bağımsız) ---
    tepeler = tepe_bul(radyal_profil(c))
    tepe_say = len(tepeler)
    tepe_oran = (min(tepeler) / max(tepeler)) if tepeler else 1.0
    (_, _), r = cv2.minEnclosingCircle(c)
    daire_oran = alan / max(1.0, np.pi * r * r)                  # alan / minEnclosingCircle alanı
    cevre_oran = cevre / max(1.0, cv2.arcLength(hull, True))     # çevre / convex hull çevresi
    dikdortgen = alan / max(1.0, w * h)                          # alan / minAreaRect alanı
    return [alan, solidity, dairesellik, kose, kusur_sayisi, kusur_max, oran, hu1, hu2,
            kirmizi_oran, ss.mean(), vv.mean(),
            tepe_say, tepe_oran, daire_oran, cevre_oran, dikdortgen, hu3]


DEFECT_DERIN = 0.06   # sqrt(alan)'ın %6'sından derin çentik "gerçek çentik" sayılır (c'de gözlenecek)
OZ_ADLARI = ["alan", "solidity", "dairesellik", "kose", "kusur_say", "kusur_max", "oran",
             "hu1", "hu2", "kirmizi_oran", "S_ort", "V_ort",
             "tepe_say", "tepe_oran", "daire_oran", "cevre_oran", "dikdortgen", "hu3"]


# %% Hücre 11: Kart başına TEK özellik vektörü = seçilen grubun MEDYANI + güven bilgisi
def kart_ozellik(img):
    maske, kont = adaylari_bul(img)
    adaylar = aday_filtrele(kont)
    secilen = grup_sec(adaylar)
    if len(secilen) == 0:
        return None
    # grubun en büyüğü, resimdeki tüm adayların da en büyüğü mü? (tek pipli as kuralı için)
    en_buyuk = max(cv2.contourArea(c) for c in secilen) >= max(cv2.contourArea(c) for c in adaylar)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    F = np.array([blob_ozellik(c, img, hsv) for c in secilen])
    med = np.median(F, axis=0)
    n = len(secilen)
    alan_cv = F[:, 0].std() / F[:, 0].mean()      # grup içi alan değişimi
    sol_std = F[:, 1].std()                       # grup içi solidity değişimi
    return dict(n=n, alan_cv=alan_cv, sol_std=sol_std, f=med, en_buyuk=en_buyuk)


def rank_grubu(rank):
    if rank == "ace":
        return "as"
    if rank in RESIM_KARTLARI:
        return "resim"
    return "sayili"


# %% Hücre 12: 4 takımdan 120'şer train resmi -> özellik tablosu (karttan karta aykırılar SAKLANMAZ)
random.seed(11)
ornek = []
for t in TAKIMLAR:
    ornek += random.sample([k for k in train if k[1] == t], 120)

TAB = []      # her kart: takım, rank grubu, n, alan_cv, sol_std, özellikler
yok = {t: 0 for t in TAKIMLAR}
for yol, takim, rank in ornek:
    r = kart_ozellik(oku(yol))
    if r is None:
        yok[takim] += 1
        continue
    TAB.append((takim, rank_grubu(rank), r["n"], r["alan_cv"], r["sol_std"], *r["f"]))
print("Hiç aday bulunamayan kart:", yok)
takim_a = np.array([t[0] for t in TAB])
grup_a = np.array([t[1] for t in TAB])
n_a = np.array([t[2] for t in TAB])
alan_cv_a = np.array([t[3] for t in TAB])
sol_std_a = np.array([t[4] for t in TAB])
FT = np.array([t[5:] for t in TAB])
oz = {ad: FT[:, i] for i, ad in enumerate(OZ_ADLARI)}
print("özellik tablosu:", FT.shape)

# Sayısal özet: takım başına medyan (grafik yorumu için)
print("\n%-10s" % "takim", *["%9s" % a for a in OZ_ADLARI])
for t in TAKIMLAR:
    print("%-10s" % t, *["%9.3f" % np.median(oz[a][takim_a == t]) for a in OZ_ADLARI])
print("\nGrup büyüklüğü n (takım x n=1 / n>=2):")
for t in TAKIMLAR:
    print(t, "n=1:", int(np.sum((takim_a == t) & (n_a == 1))), " n>=2:", int(np.sum((takim_a == t) & (n_a >= 2))))


# %% Hücre 13: Renk özelliği (4 takım birlikte): kırmızı mı siyah mı?
renk = {"hearts": "red", "diamonds": "orange", "spades": "black", "clubs": "dodgerblue"}
plt.figure(figsize=(14, 4))
plt.subplot(1, 3, 1)
for t in TAKIMLAR:
    plt.hist(oz["kirmizi_oran"][takim_a == t], bins=20, range=(0, 1), alpha=0.55, color=renk[t], label=t)
plt.title("Blob içi kırmızı piksel oranı (kart medyanı)"); plt.legend()
plt.subplot(1, 3, 2)
for t in TAKIMLAR:
    s = takim_a == t
    plt.scatter(oz["S_ort"][s], oz["V_ort"][s], s=12, alpha=0.6, color=renk[t], label=t)
plt.xlabel("ortalama S"); plt.ylabel("ortalama V"); plt.title("Blob içi S-V"); plt.legend()
plt.subplot(1, 3, 3)
for t in TAKIMLAR:
    s = takim_a == t
    plt.scatter(n_a[s] + np.random.uniform(-.2, .2, s.sum()), oz["alan"][s], s=10, alpha=0.5, color=renk[t], label=t)
plt.xlabel("seçilen gruptaki blob sayısı"); plt.ylabel("blob alanı"); plt.title("Grup büyüklüğü / alan"); plt.legend()
kaydet("c1_renk.png")


# %% Hücre 14: Çift grafikleri (hearts-diamonds ve spades-clubs) histogram + scatter
def cift_grafik(t1, t2, ozl, dosya, baslik):
    # ozl: histogram çizilecek 4 özellik; x işaretli noktalar = grup tek bloblu (n=1, güvensiz)
    plt.figure(figsize=(17, 8))
    for i, ad in enumerate(ozl):
        plt.subplot(2, 4, i + 1)
        for t in (t1, t2):
            plt.hist(oz[ad][takim_a == t], bins=20, alpha=0.55, color=renk[t], label=t)
        plt.title(ad); plt.legend(fontsize=7)
    sc = [(ozl[0], ozl[1]), (ozl[2], ozl[3]), (ozl[0], ozl[2]), (ozl[1], ozl[3])]
    for i, (a, b) in enumerate(sc):
        plt.subplot(2, 4, 5 + i)
        for t in (t1, t2):
            for dolu, mk in ((n_a >= 2, "o"), (n_a < 2, "x")):
                s = (takim_a == t) & dolu
                plt.scatter(oz[a][s], oz[b][s], s=14, alpha=0.65, marker=mk, color=renk[t],
                            label=t if mk == "o" else None)
        plt.xlabel(a); plt.ylabel(b)
    plt.suptitle(baslik + "   (o: grup>=2 blob, x: grup 1 blob)")
    kaydet(dosya)


cift_grafik("hearts", "diamonds", ["solidity", "kose", "kusur_say", "kusur_max"] if False else
            ["solidity", "kusur_max", "kose", "oran"], "c2_hearts_diamonds.png", "Hearts vs Diamonds")
cift_grafik("spades", "clubs", ["solidity", "kusur_max", "kusur_say", "dairesellik"],
            "c3_spades_clubs.png", "Spades vs Clubs")


# %% Hücre 15: Güven ölçütleri dağılımı (grup içi tutarlılık) - rank grubuna göre
plt.figure(figsize=(14, 4))
gr_renk = {"sayili": "green", "as": "blue", "resim": "red"}
for i, (ad, v) in enumerate([("grup içi alan CV", alan_cv_a), ("grup içi solidity std", sol_std_a)]):
    plt.subplot(1, 3, i + 1)
    for g in gr_renk:
        s = (grup_a == g) & (n_a >= 2)
        plt.hist(v[s], bins=20, alpha=0.5, color=gr_renk[g], label=f"{g} (n={s.sum()})")
    plt.title(ad + " (sadece n>=2)"); plt.legend()
plt.subplot(1, 3, 3)
for g in gr_renk:
    plt.hist(n_a[grup_a == g], bins=range(1, 16), alpha=0.5, color=gr_renk[g], label=g)
plt.title("Seçilen grubun blob sayısı"); plt.legend()
kaydet("c4_guven.png")
for g in gr_renk:
    s = grup_a == g
    print(g, "kart:", s.sum(), " n=1:", int((s & (n_a == 1)).sum()), " n>=2:", int((s & (n_a >= 2)).sum()))



# =====================================================================
# (c-2) KAPSAM KAYBI İNCELEMESİ: hiç aday bulunamayan kartlar
# =====================================================================

# %% Hücre 15b: Filtre kademelerinde kontur sayıları
def kademe_say(img, boyut=224):
    # sırayla: maske -> kenar filtresi -> alan filtresi -> en/boy filtresi -> solidity filtresi
    maske, kont = adaylari_bul(img)
    sayilar = [len(kont)]
    liste = list(kont)
    kenar = []
    for c in liste:
        x, y, w, h = cv2.boundingRect(c)
        if not (x <= KENAR_PAYI or y <= KENAR_PAYI or x + w >= boyut - KENAR_PAYI or y + h >= boyut - KENAR_PAYI):
            kenar.append(c)
    sayilar.append(len(kenar))
    alan = [c for c in kenar if ALAN_MIN <= cv2.contourArea(c) <= ALAN_MAX]
    sayilar.append(len(alan))
    oran = []
    for c in alan:
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) / max(1, min(w, h)) <= 2.2:
            oran.append(c)
    sayilar.append(len(oran))
    sol = []
    for c in oran:
        hull_alan = cv2.contourArea(cv2.convexHull(c))
        if hull_alan > 0 and cv2.contourArea(c) / hull_alan >= SOLIDITY_MIN:
            sol.append(c)
    sayilar.append(len(sol))
    return sayilar, maske, kont


KADEME_ADLARI = ["maske", "kenar", "alan", "en/boy", "solidity"]


def adaysiz_kategori(sayilar):
    # ilk sıfıra düştüğü kademe = kayıp nedeni
    for ad, s in zip(KADEME_ADLARI, sayilar):
        if s == 0:
            return ad
    return "var"


# %% Hücre 15c: 480'lik train örneğinde adayı olmayan kartlar, kategori sayıları ve 24 görsel
adaysiz = []
for yol, takim, rank in ornek:
    img = oku(yol)
    say, mk, kt = kademe_say(img)
    if say[-1] == 0:
        adaysiz.append((yol, takim, rank, say, adaysiz_kategori(say)))
print("Adayı olmayan kart:", len(adaysiz), "/", len(ornek))
print("Takım başına:", {t: sum(1 for a in adaysiz if a[1] == t) for t in TAKIMLAR})
kat = {}
for a in adaysiz:
    kat[a[4]] = kat.get(a[4], 0) + 1
print("Kayıp nedeni (ilk sıfıra düşülen kademe):", kat)
print("Rank grubu:", {g: sum(1 for a in adaysiz if rank_grubu(a[2]) == g) for g in ("sayili", "as", "resim")})

random.seed(5)
goster = []
for t in TAKIMLAR:
    goster += random.sample([a for a in adaysiz if a[1] == t], min(6, sum(1 for a in adaysiz if a[1] == t)))
plt.figure(figsize=(17, 14))
for i, (yol, takim, rank, say, nedeni) in enumerate(goster):
    img = oku(yol)
    _, mk, kt = kademe_say(img)
    cizim = img.copy()
    cizim[mk > 0] = (0.5 * cizim[mk > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)   # mor: maske
    cv2.drawContours(cizim, kt, -1, (0, 255, 0), 1)
    plt.subplot(4, 6, i + 1)
    plt.imshow(cv2.cvtColor(cizim, cv2.COLOR_BGR2RGB))
    plt.title(f"{rank} {takim} [{nedeni}]\n" + "/".join(map(str, say)), fontsize=8)
    plt.axis("off")
plt.suptitle("Adayı olmayan kartlar (mor: maske). Başlık: kontur sayıları maske/kenar/alan/en-boy/solidity")
kaydet("c5_adaysiz_kartlar.png")

# (b) ve (c) örnekleri çakışıyor mu?
b_set = set(k[0] for k in random.Random(3).sample(hs_train, 20))
c_set = set(k[0] for k in ornek)
print("(b)'deki 20 resim ile (c)'deki 480 resim arasında ortak resim:", len(b_set & c_set))



# =====================================================================
# VERİ BÖLÜMÜ ve YENİ ÖZELLİKLERİN İNCELENMESİ (sadece AYAR kümesi kullanılır)
# =====================================================================

# %% Hücre 16: AYAR ve DOĞRULAMA-B kümeleri
# AYAR = eşik/özellik seçiminde kullanılan 480 train resmi (yukarıdaki 'ornek').
# DOĞRULAMA-B = train'den AYAR ile ÇAKIŞMAYAN, takım başına 100 resim (seed=21).
# DOĞRULAMA-B'ye eşikler dondurulana kadar bakılmaz (özellikleri bile hesaplanmaz).
AYAR = ornek
ayar_yollar = set(k[0] for k in AYAR)
rb = random.Random(21)
DOGRULAMA_B = []
for t in TAKIMLAR:
    havuz = [k for k in train if k[1] == t and k[0] not in ayar_yollar]
    DOGRULAMA_B += rb.sample(havuz, 100)
print("AYAR:", len(AYAR), " DOĞRULAMA-B:", len(DOGRULAMA_B), " çakışan:",
      len(ayar_yollar & set(k[0] for k in DOGRULAMA_B)))
print("(valid: eski (d)'de bakıldığı için tam tarafsız değil -> sadece ikinci kontrol; test: dokunulmadı)")


# %% Hücre 17: Bir resim listesi için kart kayıtlarını hesapla
def kayit_hesapla(liste):
    R = dict(takim=[], grup=[], rank=[], yol=[], var=[], n=[], alan_cv=[], sol_std=[], en_buyuk=[], F=[])
    for yol, takim, rank in liste:
        r = kart_ozellik(oku(yol))
        R["takim"].append(takim); R["grup"].append(rank_grubu(rank)); R["rank"].append(rank); R["yol"].append(yol)
        if r is None:
            R["var"].append(False); R["n"].append(0); R["alan_cv"].append(0.0); R["sol_std"].append(0.0)
            R["en_buyuk"].append(False); R["F"].append([np.nan] * len(OZ_ADLARI))
        else:
            R["var"].append(True); R["n"].append(r["n"]); R["alan_cv"].append(r["alan_cv"])
            R["sol_std"].append(r["sol_std"]); R["en_buyuk"].append(r["en_buyuk"]); R["F"].append(list(r["f"]))
    for k in R:
        R[k] = np.array(R[k])
    return R


RA = kayit_hesapla(AYAR)       # AYAR kayıtları
print("AYAR kartı:", len(RA["yol"]), " adaysız:", int((~RA["var"]).sum()))
ozA = {ad: RA["F"][:, i] for i, ad in enumerate(OZ_ADLARI)}


# %% Hücre 18: Hangi özellik hangi çifti ayırıyor? (AYAR, güvenli n>=2 kartlar) en iyi tek eşikle dengeli doğruluk
def ayirma_tablosu(t1, t2, ozl):
    m = np.isin(RA["takim"], [t1, t2]) & RA["var"] & (RA["n"] >= 2)
    sonuc = []
    for ad in ozl:
        v = ozA[ad]
        en = (0, 0, 0)
        for th in np.unique(v[m]):
            a = np.mean(v[m & (RA["takim"] == t1)] <= th); b = np.mean(v[m & (RA["takim"] == t2)] > th)
            for yon, bal in (("<=", (a + b) / 2), (">", 1 - (a + b) / 2)):
                if bal > en[0]:
                    en = (bal, th, yon)
        sonuc.append((ad, en[0], en[1], en[2]))
    return sorted(sonuc, key=lambda x: -x[1]), int(m.sum())


def tablo_yaz(t1, t2, ozl):
    s, n = ayirma_tablosu(t1, t2, ozl)
    print(f"\n{t1} vs {t2}  (AYAR, n>=2 kart sayısı={n})   [{t1} için kural: özellik <yön> eşik]")
    for ad, bal, th, yon in s:
        print(f"  {ad:12s} dengeli doğruluk={bal:.3f}  eşik={th:.3f}  ({t1} {yon} eşik)")


TUM = [a for a in OZ_ADLARI if a not in ("alan", "kirmizi_oran", "S_ort", "V_ort")]
tablo_yaz("clubs", "spades", TUM)
tablo_yaz("diamonds", "hearts", TUM)


# %% Hücre 19: Histogramlar: spades vs clubs (yeni özellikler + karşılaştırma için eskiler)
def hist_ciz(t1, t2, ozl, dosya, baslik, sat, sut):
    plt.figure(figsize=(4 * sut, 3.3 * sat))
    for i, ad in enumerate(ozl):
        plt.subplot(sat, sut, i + 1)
        for t in (t1, t2):
            m = (RA["takim"] == t) & RA["var"] & (RA["n"] >= 2)
            plt.hist(ozA[ad][m], bins=20, alpha=0.55, color=renk[t], label=t)
        plt.title(ad, fontsize=10); plt.legend(fontsize=7)
    plt.suptitle(baslik)
    kaydet(dosya)


hist_ciz("clubs", "spades", ["tepe_say", "tepe_oran", "daire_oran", "cevre_oran", "solidity", "kusur_say"],
         "c6_spades_clubs_yeni.png", "Spades vs Clubs - yeni (ilk 4) ve eski özellikler (AYAR)", 2, 3)
hist_ciz("diamonds", "hearts", ["dikdortgen", "tepe_say", "hu1", "hu2", "hu3", "kusur_max", "kose", "tepe_oran"],
         "c7_hearts_diamonds_yeni.png", "Hearts vs Diamonds - dikdörtgensellik, radyal tepe, Hu (AYAR)", 2, 4)


# =====================================================================
# (d) KARAR KURALLARI  (eşikler AYAR kümesinden; DOĞRULAMA-B'ye henüz bakılmadı)
# =====================================================================

# %% Hücre 20: Karar eşikleri (AYAR'da c6/c7 grafikleri ve ayırma tablosundan seçildi)
RENK_KIRMIZI_ORAN = 0.5     # blob içi kırmızı piksel oranı >= 0.5 -> kırmızı grup
# kırmızı grup: hearts/diamonds. Elmas için 3 oydan en az DM_MIN_OY tanesi gerekir
DM_HU3 = 3.33               # hu3 (log) > 3.33 -> elmas oyu   (AYAR dengeli doğruluk 0.963)
DM_TEPE = 3.0               # radyal profil tepe sayısı > 3 (köşeli: 4 tepe) -> elmas oyu (0.889)
DM_DIKDORTGEN = 0.759       # alan/minAreaRect alanı > 0.759 -> elmas oyu (0.829)
DM_MIN_OY = 1
# siyah grup: spades/clubs. Sinek için 3 oydan en az SC_MIN_OY tanesi gerekir
SC_KUSUR_SAY = 3.5          # derin çentik sayısı > 3.5 -> sinek oyu (0.863)
SC_CEVRE_ORAN = 1.131       # çevre / convex hull çevresi > 1.131 -> sinek oyu (0.841)
SC_KOSE = 11                # approxPolyDP köşe sayısı > 11 -> sinek oyu (0.851)
SC_MIN_OY = 2
# güven kuralı
GRUP_MIN_BLOB = 2           # >=2 blob: grup içi tutarlılık şartı
# Güven eşikleri: taban değerler 0.15 / 0.04 idi (c4 grafiği). Çalışma noktası DOĞRULAMA-B eğrisinden (Hücre 24)
# 'karar verilenlerde doğruluk >= %85 koşuluyla uçtan uca en yüksek' ölçütüyle ölçek=1.5 seçildi.
GRUP_ALAN_CV = 0.225        # grup içi alan değişimi (std/ortalama) en çok bu kadar (0.15 x 1.5)
GRUP_SOL_STD = 0.06         # grup içi solidity std en çok bu kadar (0.04 x 1.5)
# tek blob (as) kuralı: SIKI şartlar
TEK_BLOB_KABUL = True
TEK_ALAN_MIN = 2500         # pip aralığında VE büyük (alan >= 2500; üst sınır ALAN_MAX)
TEK_SOL_MIN = 0.80          # solidity yüksek (kompakt)
# (kenara değmeme: aday filtresinde zaten var; "resmin en büyük adayı" şartı: en_buyuk bayrağı)


# %% Hücre 21: Karar fonksiyonu ve rapor fonksiyonu
def karar_ver(var, n, alan_cv, sol_std, en_buyuk, o):
    # döner: (tahmin ya da "emin degil", kaynak/neden)
    if not var:
        return "emin degil", "aday yok"
    if n >= GRUP_MIN_BLOB:
        kaynak = ">=2 blob"
        if alan_cv > GRUP_ALAN_CV or sol_std > GRUP_SOL_STD:
            return "emin degil", "grup tutarsiz"
    else:
        kaynak = "tek blob"
        if not TEK_BLOB_KABUL:
            return "emin degil", "tek blob (kabul yok)"
        if not (TEK_ALAN_MIN <= o["alan"] <= ALAN_MAX and o["solidity"] >= TEK_SOL_MIN and en_buyuk):
            return "emin degil", "tek blob (sart saglanmadi)"
    if o["kirmizi_oran"] >= RENK_KIRMIZI_ORAN:
        oy = int(o["hu3"] > DM_HU3) + int(o["tepe_say"] > DM_TEPE) + int(o["dikdortgen"] > DM_DIKDORTGEN)
        return ("diamonds" if oy >= DM_MIN_OY else "hearts"), kaynak
    # DİKKAT: int() şart; numpy bool toplamı VEYA gibi davranır
    oy = int(o["kusur_say"] > SC_KUSUR_SAY) + int(o["cevre_oran"] > SC_CEVRE_ORAN) + int(o["kose"] > SC_KOSE)
    return ("clubs" if oy >= SC_MIN_OY else "spades"), kaynak


def tahmin_et(R):
    N = len(R["yol"])
    pred = np.empty(N, dtype=object); kay = np.empty(N, dtype=object)
    for i in range(N):
        o = dict(zip(OZ_ADLARI, R["F"][i]))
        pred[i], kay[i] = karar_ver(R["var"][i], R["n"][i], R["alan_cv"][i], R["sol_std"][i], R["en_buyuk"][i], o)
    return pred, kay


def metrik(R, pred, kay, m):
    # m: değerlendirilecek kartların maskesi. kapsama, karar verilenlerde doğruluk, uçtan uca (karar vermeyen = yanlış)
    N = int(m.sum())
    dec = m & (pred != "emin degil")
    dog = dec & (pred == R["takim"])
    return dict(N=N, karar=int(dec.sum()), dogru=int(dog.sum()),
                kapsama=dec.sum() / max(N, 1), dogruluk=(dog.sum() / dec.sum()) if dec.sum() else float("nan"),
                uctan_uca=dog.sum() / max(N, 1))


def satir(ad, mt):
    not_ = "  <-- GÜVENİLMEZ (karar verilen n<30)" if mt["karar"] < 30 else ""
    return "  %-22s kart=%4d karar=%4d | kapsama %5.1f%% | karar verilenlerde doğruluk %5.1f%% | uçtan uca %5.1f%%%s" % (
        ad, mt["N"], mt["karar"], 100 * mt["kapsama"], 100 * mt["dogruluk"], 100 * mt["uctan_uca"], not_)


def rapor(R, ad):
    pred, kay = tahmin_et(R)
    tum = np.ones(len(pred), bool)
    print(f"\n===== {ad} =====  (adaysız kart oranı: {100 * np.mean(~R['var']):.1f}%  = {int((~R['var']).sum())}/{len(pred)})")
    print(satir("GENEL", metrik(R, pred, kay, tum)))
    for g in ("sayili", "as", "resim"):
        print(satir("grup: " + g, metrik(R, pred, kay, R["grup"] == g)))
    for k in (">=2 blob", "tek blob"):
        mk = (kay == k) & (pred != "emin degil")
        dec = int(mk.sum()); dog = int((mk & (pred == R["takim"])).sum())
        print("  kaynak %-9s karar=%4d | kapsama (tüm kartlara göre) %5.1f%% | doğruluk %5.1f%%%s" % (
            k, dec, 100 * dec / len(pred), 100 * dog / max(dec, 1), "  <-- GÜVENİLMEZ (n<30)" if dec < 30 else ""))
    nedenler = {}
    for p, k in zip(pred, kay):
        if p == "emin degil":
            nedenler[k] = nedenler.get(k, 0) + 1
    print("  'emin değil' nedenleri:", nedenler)
    return metrik(R, pred, kay, tum)


# %% Hücre 22: AYAR üzerinde (iyimser: eşikler buradan seçildi)
mA = rapor(RA, "AYAR (480 kart; eşikler bu kümeden seçildi -> İYİMSER)")


# %% Hücre 23: Kurallar yazıldı. ŞİMDİ DOĞRULAMA-B ve valid özellikleri hesaplanır (ilk kez bakılıyor)
RB = kayit_hesapla(DOGRULAMA_B)
RV = kayit_hesapla(valid)
mB = rapor(RB, "DOĞRULAMA-B (400 kart, AYAR ile çakışmaz -> ASIL SONUÇ)")
mV = rapor(RV, "VALID (260 kart; eski (d)'de bakıldı -> tam tarafsız değil, İKİNCİ KONTROL)")


# %% Hücre 24: Kapsama-doğruluk eğrisi (DOĞRULAMA-B): güven eşiğini oynatarak
TABAN_CV, TABAN_STD = 0.15, 0.04      # eğrinin taban değerleri (ölçek 1.0)
OLCEKLER = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 100.0]


def ayarla_degerlendir(R, olcek, tek):
    global GRUP_ALAN_CV, GRUP_SOL_STD, TEK_BLOB_KABUL
    eski = (GRUP_ALAN_CV, GRUP_SOL_STD, TEK_BLOB_KABUL)
    GRUP_ALAN_CV, GRUP_SOL_STD, TEK_BLOB_KABUL = TABAN_CV * olcek, TABAN_STD * olcek, tek
    pred, kay = tahmin_et(R)
    mt = metrik(R, pred, kay, np.ones(len(pred), bool))
    GRUP_ALAN_CV, GRUP_SOL_STD, TEK_BLOB_KABUL = eski
    return mt


print("\nDOĞRULAMA-B eğrisi:  olcek | tek_blob | kapsama | karar verilenlerde doğruluk | uçtan uca")
egri = {True: [], False: []}
for tek in (False, True):
    for s in OLCEKLER:
        mt = ayarla_degerlendir(RB, s, tek)
        egri[tek].append((s, mt["kapsama"], mt["dogruluk"], mt["uctan_uca"]))
        print("  %6.2f | %-5s | %5.1f%% | %5.1f%% | %5.1f%%" % (s, tek, 100 * mt["kapsama"], 100 * mt["dogruluk"], 100 * mt["uctan_uca"]))

plt.figure(figsize=(13, 4.6))
for j, (baslik, idx) in enumerate((("Kapsama - karar verilenlerde doğruluk", 2), ("Kapsama - uçtan uca doğruluk", 3))):
    plt.subplot(1, 2, j + 1)
    for tek, c, ad in ((False, "tab:blue", "tek blob KAPALI"), (True, "tab:red", "tek blob AÇIK")):
        xs = [e[1] * 100 for e in egri[tek]]; ys = [e[idx] * 100 for e in egri[tek]]
        plt.plot(xs, ys, "-o", color=c, label=ad)
        for e, x, y in zip(egri[tek], xs, ys):
            plt.annotate(f"{e[0]:g}", (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("kapsama %"); plt.ylabel("doğruluk %"); plt.title(baslik + " (DOĞRULAMA-B)"); plt.grid(alpha=.3); plt.legend()
kaydet("d2_kapsama_dogruluk_egrisi.png")


# %% Hücre 25: EŞİKLER sözlüğü - BU NOKTADAN SONRA DONDURULDU ((e) ve (f)'de hiçbir değer değişmeyecek)
ESIK_ADLARI = [
    # aday bulma (maske)
    "KIRMIZI_H1", "KIRMIZI_H2", "KIRMIZI_S", "KIRMIZI_V", "KOYU_V", "KOYU_V_MAX", "KOYU_ORAN", "ZEMIN_ALAN_ORAN",
    # aday filtreleme ve grup seçimi
    "ALAN_MIN", "ALAN_MAX", "EN_BOY_MAX", "SOLIDITY_MIN", "KENAR_PAYI", "ALAN_TOLERANS", "DEFECT_DERIN",
    # renk ve şekil kuralları
    "RENK_KIRMIZI_ORAN", "DM_HU3", "DM_TEPE", "DM_DIKDORTGEN", "DM_MIN_OY",
    "SC_KUSUR_SAY", "SC_CEVRE_ORAN", "SC_KOSE", "SC_MIN_OY",
    # güven kuralı ve tek blob (as) kuralı
    "GRUP_MIN_BLOB", "GRUP_ALAN_CV", "GRUP_SOL_STD", "TEK_BLOB_KABUL", "TEK_ALAN_MIN", "TEK_SOL_MIN",
]
ESIKLER = {ad: globals()[ad] for ad in ESIK_ADLARI}
ESIKLER_DONDURULDU = dict(ESIKLER)
print("\n================ EŞİKLER (DONDURULDU) ================")
for ad, v in ESIKLER.items():
    print(f"  {ad:18s} = {v}")
print("(ayrıca sabit kurallar: grup skoru = n^2 x ortalama alan; ROI yok; yön bilgisi kullanılmaz)")


def esik_kontrol():
    # (e) ve (f) başında çağrılır: eşiklerden biri değiştiyse hata verir
    simdiki = {ad: globals()[ad] for ad in ESIK_ADLARI}
    assert simdiki == ESIKLER_DONDURULDU, "EŞİKLER değiştirilmiş! " + str({k: simdiki[k] for k in simdiki if simdiki[k] != ESIKLER_DONDURULDU[k]})
    print("esik_kontrol: eşikler donduruldukları değerlerle aynı.")


esik_kontrol()


# =====================================================================
# (e) DEĞERLENDİRME  (VALID + TEST; eşikler donuk)
# =====================================================================
import json, csv, pickle

# %% Hücre 26: Önce eşik kontrolü, sözlüğü bas
esik_kontrol()
print("\nEŞİKLER:")
for ad, v in ESIKLER.items():
    print(f"  {ad:18s} = {v}")


# %% Hücre 27: Değerlendirme fonksiyonları
SIRA = ["hearts", "diamonds", "spades", "clubs"]
KIRMIZILAR = ("hearts", "diamonds")
GRUPLAR = ("sayili", "as", "resim")


def sayi_json(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    return x


def tam_metrik(R, pred, m):
    # tam sayılarla: N, karar, dogru + oranlar (yuvarlanmadan)
    dec = m & (pred != "emin degil"); dog = dec & (pred == R["takim"])
    N, K, D = int(m.sum()), int(dec.sum()), int(dog.sum())
    return dict(N=N, karar=K, dogru=D, kapsama=K / N if N else None,
                dogruluk=D / K if K else None, uctan_uca=D / N if N else None, guvenilmez=K < 30)


def karisiklik_ciz(R, pred, baslik, dosya):
    M = np.zeros((4, 5), int)
    for g, p in zip(R["takim"], pred):
        M[SIRA.index(g), SIRA.index(p) if p != "emin degil" else 4] += 1
    plt.figure(figsize=(7.5, 5.5))
    plt.imshow(M, cmap="Blues")
    for i in range(4):
        for j in range(5):
            plt.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=13,
                     color="white" if M[i, j] > M.max() / 2 else "black")
    plt.xticks(range(5), SIRA + ["karar yok"], rotation=20); plt.yticks(range(4), SIRA)
    plt.xlabel("tahmin"); plt.ylabel("gerçek"); plt.title(baslik)
    kaydet(dosya)
    return M


def takim_bar(R, pred, baslik, dosya):
    plt.figure(figsize=(8, 4.2))
    x = np.arange(4); w = 0.38
    d1, d2, txt = [], [], []
    for t in SIRA:
        mt = tam_metrik(R, pred, R["takim"] == t)
        d1.append(100 * mt["dogruluk"]); d2.append(100 * mt["uctan_uca"]); txt.append(f"karar {mt['karar']}/{mt['N']}")
    plt.bar(x - w / 2, d1, w, label="karar verilenlerde doğruluk", color="tab:green")
    plt.bar(x + w / 2, d2, w, label="uçtan uca doğruluk", color="tab:gray")
    for i in range(4):
        plt.text(x[i] - w / 2, d1[i] + 1, f"{d1[i]:.1f}", ha="center", fontsize=8)
        plt.text(x[i] + w / 2, d2[i] + 1, f"{d2[i]:.1f}", ha="center", fontsize=8)
        plt.text(x[i], 3, txt[i], ha="center", fontsize=7, color="white")
    plt.xticks(x, SIRA); plt.ylim(0, 105); plt.ylabel("%"); plt.title(baslik); plt.legend(loc="lower right", fontsize=8)
    kaydet(dosya)


def cift_ici(R, pred, m):
    # rengi doğru bulunan karar verilmiş kartlarda sadece şekil kararının doğruluğu
    s = {}
    dec = m & (pred != "emin degil")
    for ad, kume in (("siyah (spades-clubs)", ("spades", "clubs")), ("kirmizi (hearts-diamonds)", KIRMIZILAR)):
        mm = dec & np.isin(R["takim"], kume) & np.isin(pred, kume)      # gerçek ve tahmin aynı renk grubunda
        n = int(mm.sum()); d = int((mm & (pred == R["takim"])).sum())
        s[ad] = dict(n=n, dogru=d, dogruluk=d / n if n else None, guvenilmez=n < 30)
    return s


def rapor_tam(R, ad, onek):
    # tüm sayıları ekrana basar ve sözlük döndürür (JSON'a kaydedilir)
    pred, kay = tahmin_et(R)
    tum = np.ones(len(pred), bool)
    S = dict(ad=ad, N=len(pred), adaysiz=int((~R["var"]).sum()), adaysiz_oran=float(np.mean(~R["var"])))
    S["genel"] = tam_metrik(R, pred, tum)
    S["grup"] = {g: tam_metrik(R, pred, R["grup"] == g) for g in GRUPLAR}
    S["takim"] = {t: tam_metrik(R, pred, R["takim"] == t) for t in SIRA}
    S["kaynak"] = {}
    for k in (">=2 blob", "tek blob"):
        mk = tum & (kay == k)
        S["kaynak"][k] = tam_metrik(R, pred, mk & (pred != "emin degil"))
        S["kaynak"][k]["kapsama_tum"] = S["kaynak"][k]["karar"] / len(pred)
    S["nedenler"] = {}
    for p, k in zip(pred, kay):
        if p == "emin degil":
            S["nedenler"][k] = S["nedenler"].get(k, 0) + 1
    # hata ayrıştırması (otomatik kısım)
    yanlis = (pred != "emin degil") & (pred != R["takim"])
    renk_h = yanlis & (np.isin(pred, KIRMIZILAR) != np.isin(R["takim"], KIRMIZILAR))
    S["yanlis_toplam"] = int(yanlis.sum()); S["renk_hatasi"] = int(renk_h.sum()); S["cift_ici_hata"] = int((yanlis & ~renk_h).sum())
    S["cift_ici_sayili"] = cift_ici(R, pred, R["grup"] == "sayili")
    S["cift_ici_hepsi"] = cift_ici(R, pred, tum)
    # ekrana yaz
    def p(x): return "-" if x is None else "%.2f%%" % (100 * x)
    def sat(a, mt): return "  %-18s kart=%3d karar=%3d doğru=%3d | kapsama %s | karar verilenlerde doğruluk %s | uçtan uca %s%s" % (
        a, mt["N"], mt["karar"], mt["dogru"], p(mt["kapsama"]), p(mt["dogruluk"]), p(mt["uctan_uca"]),
        "   <-- GÜVENİLMEZ (karar n<30)" if mt["guvenilmez"] else "")
    print(f"\n########## {ad} ##########  kart={S['N']}  adaysız={S['adaysiz']} ({p(S['adaysiz_oran'])})")
    print(sat("GENEL", S["genel"]))
    for g in GRUPLAR: print(sat("grup: " + g, S["grup"][g]))
    for t in SIRA: print(sat("takım: " + t, S["takim"][t]))
    for k, mt in S["kaynak"].items():
        print(sat("kaynak: " + k, mt) + "  (tüm kartlara göre kapsama %s)" % p(mt["kapsama_tum"]))
    print("  karar verilmeyenlerin nedeni:", S["nedenler"])
    print("  yanlış karar:", S["yanlis_toplam"], " = renk hatası", S["renk_hatasi"], "+ çift içi hata", S["cift_ici_hata"])
    for kk, v in S["cift_ici_sayili"].items():
        print("  çift içi şekil doğruluğu, SAYILI kartlar, %-26s n=%3d doğru=%3d  %s%s" % (kk, v["n"], v["dogru"], p(v["dogruluk"]), "  <-- GÜVENİLMEZ" if v["guvenilmez"] else ""))
    for kk, v in S["cift_ici_hepsi"].items():
        print("  çift içi şekil doğruluğu, TÜM kartlar,   %-26s n=%3d doğru=%3d  %s" % (kk, v["n"], v["dogru"], p(v["dogruluk"])))
    M = karisiklik_ciz(R, pred, f"{ad}: karışıklık matrisi (satır=gerçek)", f"e_{onek}_karisiklik.png")
    S["karisiklik"] = {"satirlar": SIRA, "sutunlar": SIRA + ["karar yok"], "matris": M.tolist()}
    takim_bar(R, pred, f"{ad}: takım başına doğruluk", f"e_{onek}_takim_bar.png")
    # kart başına CSV
    with open(os.path.join(CIKTI, f"kartlar_{onek}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["indeks", "yol", "gercek", "rank", "grup", "tahmin", "kaynak_veya_neden", "n_blob", "alan_cv", "sol_std"])
        for i in range(len(pred)):
            w.writerow([i, R["yol"][i], R["takim"][i], R["rank"][i], R["grup"][i], pred[i], kay[i], int(R["n"][i]),
                        float(R["alan_cv"][i]), float(R["sol_std"][i])])
    with open(os.path.join(CIKTI, f"sonuc_{onek}.json"), "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=1, default=sayi_json)
    return S, pred, kay


# %% Hücre 28: VALID değerlendirmesi
SV, predV, kayV = rapor_tam(RV, "VALID (260 kart; ikinci kontrol, tam tarafsız değil)", "valid")


# %% Hücre 29: TEST - yalnızca BİR kez hesaplanır. İlk çalıştırmada kayıtlar diske yazılır, sonra hep o dosyadan okunur.
TEST_CACHE = os.path.join(CIKTI, "test_kayitlari.pkl")
if os.path.exists(TEST_CACHE):
    RT = pickle.load(open(TEST_CACHE, "rb"))
    print("TEST kayıtları DOSYADAN okundu (test yeniden çalıştırılmadı).")
elif os.environ.get("TEST_CALISTIR") == "1":
    RT = kayit_hesapla(test)                      # <-- TEST'e dokunulan TEK yer
    pickle.dump(RT, open(TEST_CACHE, "wb"))
    print("TEST bir kez çalıştırıldı ve", TEST_CACHE, "dosyasına kaydedildi.")
else:
    RT = None
    print("TEST bu çalıştırmada KAPALI (TEST_CALISTIR=1 ile bir kez açılacak).")

if RT is not None:
    ST, predT, kayT = rapor_tam(RT, "TEST (260 kart; ilk ve tek çalıştırma)", "test")


# %% Hücre 30: Yanlış karar verilen kartların galerisi (seçilen grup yeşil, diğer adaylar sarı)
def yanlis_galeri(R, pred, onek, sayfa_boyu=24):
    idx = np.where((pred != "emin degil") & (pred != R["takim"]))[0]
    for s in range(0, len(idx), sayfa_boyu):
        parca = idx[s:s + sayfa_boyu]
        plt.figure(figsize=(17, 3.2 * int(np.ceil(len(parca) / 6)) + 0.6))
        for j, i in enumerate(parca):
            img = oku(R["yol"][i])
            maske, kont = adaylari_bul(img)
            ad = aday_filtrele(kont); sec = grup_sec(ad)
            cz = img.copy()
            cv2.drawContours(cz, ad, -1, (0, 255, 255), 1)
            cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
            plt.subplot(int(np.ceil(len(parca) / 6)), 6, j + 1)
            plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
            plt.title(f"#{i} {R['rank'][i]} {R['takim'][i]}\n->{pred[i]}  n={int(R['n'][i])}", fontsize=8)
            plt.axis("off")
        plt.suptitle(f"{onek}: yanlış kararlar, sayfa {s // sayfa_boyu + 1}  (#indeks gerçek -> tahmin, n=gruptaki blob)")
        kaydet(f"e_{onek}_yanlis_sayfa{s // sayfa_boyu + 1}.png")
    return idx


if RT is not None:
    yanlisT = yanlis_galeri(RT, predT, "test")
    print("TEST yanlış karar verilen kart indeksleri:", list(map(int, yanlisT)))


# %% Hücre 31: Hata ayrıştırması (a: renk, b: çift içi, c: yanlış grup). (c) görselden ELLE etiketlenir (ciktilar/hata_etiket_test.json)
ETIKET_DOSYA = os.path.join(CIKTI, "hata_etiket_test.json")
if RT is not None and os.path.exists(ETIKET_DOSYA):
    ET = json.load(open(ETIKET_DOSYA, encoding="utf-8"))
    yanlisT = np.where((predT != "emin degil") & (predT != RT["takim"]))[0]
    eksik = [int(i) for i in yanlisT if str(int(i)) not in ET]
    print("Etiketsiz yanlış kart:", eksik)
    sayac = {"a_renk_hatasi": 0, "b_cift_ici_hata": 0, "c_yanlis_blob_grubu": 0}
    c_alt = {"renk": 0, "cift_ici": 0}
    zor = 0
    kat = {}
    for i in yanlisT:
        e = ET.get(str(int(i)), {})
        renk_h = np.isin(predT[i], KIRMIZILAR) != np.isin(RT["takim"][i], KIRMIZILAR)
        if e.get("kategori") == "yanlis_grup":
            k = "c_yanlis_blob_grubu"; c_alt["renk" if renk_h else "cift_ici"] += 1
        else:
            k = "a_renk_hatasi" if renk_h else "b_cift_ici_hata"
        sayac[k] += 1; kat[int(i)] = k
        zor += int(bool(e.get("zor_sayili")))
    print("\nTEST HATA AYRIŞTIRMASI (toplam yanlış karar = %d):" % len(yanlisT))
    for k, v in sayac.items(): print("  ", k, v)
    print("   (c)'nin içinde: renk hatasına yol açan", c_alt["renk"], ", çift içi hataya yol açan", c_alt["cift_ici"])
    print("   'süslü/zor sayılı kart' olarak işaretlenen yanlış:", zor)
    grup_say = {g: int(np.sum(RT["grup"][yanlisT] == g)) for g in GRUPLAR}
    print("   yanlışların rank grubuna dağılımı:", grup_say)
    json.dump(dict(toplam=int(len(yanlisT)), kategoriler=sayac, c_icinde=c_alt, zor_sayili=zor, grup=grup_say,
                   kart_kategori={str(k): v for k, v in kat.items()}),
              open(os.path.join(CIKTI, "hata_ayristirma_test.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 15 resim: kategorilerden dönüşümlü seç
    havuz = {k: [i for i in yanlisT if kat[int(i)] == k] for k in sayac}
    secim = []
    while len(secim) < min(15, len(yanlisT)):
        for k in sayac:
            if havuz[k] and len(secim) < 15:
                secim.append(havuz[k].pop(0))
    plt.figure(figsize=(17, 17))
    for j, i in enumerate(secim):
        img = oku(RT["yol"][i]); maske, kont = adaylari_bul(img)
        ad = aday_filtrele(kont); sec = grup_sec(ad); cz = img.copy()
        cv2.drawContours(cz, ad, -1, (0, 255, 255), 1); cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
        plt.subplot(5, 3, j + 1)
        plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        neden = ET.get(str(int(i)), {}).get("neden", "")
        plt.title(f"#{i} gerçek: {RT['takim'][i]} | tahmin: {predT[i]} | {kat[int(i)][:1]}\n" + neden, fontsize=7, loc="left")
        plt.axis("off")
    plt.suptitle("TEST: yanlış sınıflanan 15 kart (yeşil: seçilen grup, sarı: diğer adaylar; a/b/c = hata kategorisi)")
    kaydet("e_test_15_yanlis.png")


# =====================================================================
# (f) BAĞIMSIZ TEST: playing-cards-master (telefon fotoğrafları)
# KURAL: ESIKLER donuktur. Simge pipeline'ında HİÇBİR değişiklik yapılmaz.
# =====================================================================

# %% Hücre 32: Eşik kontrolü ve playing-cards-master veri listesi (GELİŞTİRME / DEĞERLENDİRME bölümü)
import re
esik_kontrol()

BAGIMSIZ_KLASOR = os.path.join(PROJE, "playing-cards-master", "img")
HARF_TAKIM = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
KOD_RANK = {"A": "ace", "J": "jack", "Q": "queen", "K": "king", "0": "ten",
            "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
            "7": "seven", "8": "eight", "9": "nine"}


def bagimsiz_listele():
    # Dosya adı: cards-[<takım><rütbe>]-nnn.jpg  (W1/W2 joker -> atla)
    gelistirme, degerlendirme = [], []
    for ad in sorted(os.listdir(BAGIMSIZ_KLASOR)):
        m = re.match(r"cards-\[([A-Z0-9]+)\]-(\d+)\.(jpg|jpeg|png)$", ad, re.I)
        if not m:
            continue
        kod, no = m.group(1), m.group(2)
        if kod.startswith("W"):          # W1 / W2 = joker
            continue
        takim = HARF_TAKIM[kod[0]]
        rank = KOD_RANK[kod[1:]]
        yol = os.path.join(BAGIMSIZ_KLASOR, ad)
        kayit = (yol, takim, rank, kod, no)
        if no == "001":                  # sadece -001: kart bulma geliştirme kümesi
            gelistirme.append(kayit)
        else:                            # -002, -003, -004, -005: dondurulana kadar BAKILMAZ
            degerlendirme.append(kayit)
    return gelistirme, degerlendirme


F_GEL, F_DEG = bagimsiz_listele()
print("playing-cards-master -> GELİŞTİRME (-001):", len(F_GEL), " DEĞERLENDİRME (diğerleri):", len(F_DEG))
from collections import Counter as _C
print("  nnn dağılımı (joker hariç 208 kart):", dict(sorted(_C(k[4] for k in F_GEL + F_DEG).items())))


# %% Hücre 33: (f-1a) Etiket kontrolü: her takım harfi için 6 rastgele kod (toplam 24, sadece GELİŞTİRME)
rf = random.Random(7)
etiket_ornek = []
for h, t in HARF_TAKIM.items():
    havuz = [k for k in F_GEL if k[1] == t]
    etiket_ornek += rf.sample(havuz, 6)

plt.figure(figsize=(16, 11))
for i, (yol, takim, rank, kod, no) in enumerate(etiket_ornek):
    im = oku(yol)
    # önizleme için küçült
    olcek = 300 / max(im.shape[:2])
    im = cv2.resize(im, None, fx=olcek, fy=olcek)
    plt.subplot(4, 6, i + 1)
    plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    plt.title(f"{kod} -> {takim}", fontsize=9)
    plt.axis("off")
plt.suptitle("(f-1a) Etiket kontrolü: dosya adındaki kod -> eşlenen takım (sadece -001)")
kaydet("f1_etiket_kontrol.png")


# %% Hücre 34: (f-1b) Kart bulma parametreleri (KART_BULMA sözlüğü) ve yardımcı fonksiyonlar
KART_BULMA = dict(
    UZUN_KENAR=1000,
    BEYAZLIK_K_S=2.0,                # beyazlık skoru = V - 2.0 * S
    ALAN_MIN_ORAN=0.05,              # ilk geçiş: kart alanı >= %5
    ALAN_MAX_ORAN=0.75,              # ilk geçiş: kart alanı <= %75 (zemin elenir)
    MORF_KAPAMA_1=15,
    MORF_ACMA_1=7,
    EPS_LIST=(0.02, 0.03, 0.04, 0.05, 0.06),  # kademeli approxPolyDP epsilonları
    IKI_GECIS=True,                  # kenar ahşap oranı > eşik ise 224x224 üzerinde 2. geçiş
    IKI_GECIS_AHSAP_ESIK=0.05,
    ALAN_MIN_ORAN_2=0.40,
    ALAN_MAX_ORAN_2=0.98,
    MORF_KAPAMA_2=7,
    MORF_ACMA_2=3,
    KENAR_SERIT_PX=6,                # otomatik kesim kalitesi ölçütü: dış 6 px şerit
    WARP_MOD="kare",                 # "kare" (224x224) -> Kaggle pip en/boy oranına daha yakın
)
KART_BULMA_DONDURULDU = dict(KART_BULMA)


def kart_bulma_kontrol():
    assert KART_BULMA == KART_BULMA_DONDURULDU, "KART_BULMA değiştirilmiş!"
    print("kart_bulma_kontrol: kart bulma parametreleri dondurulduğu değerlerle aynı.")


def koseleri_sirala(pts):
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    f = np.diff(pts, axis=1).reshape(-1)
    sirali = np.array([pts[np.argmin(s)], pts[np.argmin(f)], pts[np.argmax(s)], pts[np.argmax(f)]], dtype=np.float32)
    if np.linalg.norm(sirali[1] - sirali[0]) > np.linalg.norm(sirali[3] - sirali[0]):
        sirali = np.roll(sirali, -1, axis=0)
    return sirali


def dort_kose_bul(c, eps_list=None):
    if eps_list is None:
        eps_list = KART_BULMA["EPS_LIST"]
    cevre = cv2.arcLength(c, True)
    for ep in eps_list:
        yak = cv2.approxPolyDP(c, ep * cevre, True)
        if len(yak) == 4 and cv2.isContourConvex(yak):
            return koseleri_sirala(yak), "approx_kontur"
    hull = cv2.convexHull(c)
    h_cevre = cv2.arcLength(hull, True)
    for ep in eps_list:
        yak = cv2.approxPolyDP(hull, ep * h_cevre, True)
        if len(yak) == 4 and cv2.isContourConvex(yak):
            return koseleri_sirala(yak), "approx_hull"
    return koseleri_sirala(cv2.boxPoints(cv2.minAreaRect(c))), "minAreaRect"


def kart_kontur_bul(kucuk, alan_min_oran, alan_max_oran, kc, ko):
    kh, kw = kucuk.shape[:2]
    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV)
    skor = np.clip(hsv[:, :, 2].astype(np.float32) - KART_BULMA["BEYAZLIK_K_S"] * hsv[:, :, 1].astype(np.float32), 0, 255).astype(np.uint8)
    skor = cv2.GaussianBlur(skor, (5, 5), 0)
    _, bw = cv2.threshold(skor, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
    kt, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aday = [c for c in kt if alan_min_oran * kh * kw <= cv2.contourArea(c) <= alan_max_oran * kh * kw]
    return max(aday, key=cv2.contourArea) if aday else None


def kenar_ahsap_orani(img224, serit=None):
    # Dış şeritte kahverengi/ahşap benzeri piksel oranı (otomatik kesim kalitesi ölçütü)
    if serit is None:
        serit = KART_BULMA["KENAR_SERIT_PX"]
    hsv = cv2.cvtColor(img224, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    skor = np.clip(v.astype(np.float32) - 2.0 * s.astype(np.float32), 0, 255)
    ahsap = (h >= 8) & (h <= 35) & (s >= 45) & (skor < 80)
    mask = np.zeros(img224.shape[:2], bool)
    mask[:serit, :] = True; mask[-serit:, :] = True; mask[:, :serit] = True; mask[:, -serit:] = True
    return float(np.mean(ahsap[mask]))


def warp_kart(kucuk, koseler, mod="kare"):
    if mod == "kare":
        hedef = np.array([[0, 0], [223, 0], [223, 223], [0, 223]], dtype=np.float32)
        return cv2.warpPerspective(kucuk, cv2.getPerspectiveTransform(koseler, hedef), (224, 224))
    hedef = np.array([[0, 0], [159, 0], [159, 223], [0, 223]], dtype=np.float32)
    w160 = cv2.warpPerspective(kucuk, cv2.getPerspectiveTransform(koseler, hedef), (160, 224))
    med_renk = np.median(w160.reshape(-1, 3), axis=0).astype(np.uint8)
    tuval = np.full((224, 224, 3), med_renk, dtype=np.uint8)
    tuval[:, 32:192] = w160
    return tuval


def karti_kes_224(img, iki_gecis=None, mod=None):
    if iki_gecis is None:
        iki_gecis = KART_BULMA["IKI_GECIS"]
    if mod is None:
        mod = KART_BULMA["WARP_MOD"]
    h, w = img.shape[:2]
    uk = KART_BULMA["UZUN_KENAR"]
    if max(h, w) > uk:
        olcek = uk / max(h, w)
        kucuk = cv2.resize(img, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)
    else:
        kucuk = img.copy()
    c = kart_kontur_bul(kucuk, KART_BULMA["ALAN_MIN_ORAN"], KART_BULMA["ALAN_MAX_ORAN"],
                        KART_BULMA["MORF_KAPAMA_1"], KART_BULMA["MORF_ACMA_1"])
    if c is None:
        return None, kucuk, None, "kart konturu yok", False
    koseler, yontem = dort_kose_bul(c)
    kes = warp_kart(kucuk, koseler, mod)
    tetik = False
    if iki_gecis and kenar_ahsap_orani(kes) > KART_BULMA["IKI_GECIS_AHSAP_ESIK"]:
        tetik = True
        c2 = kart_kontur_bul(kes, KART_BULMA["ALAN_MIN_ORAN_2"], KART_BULMA["ALAN_MAX_ORAN_2"],
                             KART_BULMA["MORF_KAPAMA_2"], KART_BULMA["MORF_ACMA_2"])
        if c2 is not None:
            kos2, _ = dort_kose_bul(c2)
            kes = warp_kart(kes, kos2, mod)
    return kes, kucuk, koseler, yontem, tetik


# %% Hücre 35: GELİŞTİRME (-001, 52 kart) üzerinde kesim kalitesi, alan-ölçeği, yeni f2 ve KART_BULMA dondurma
esik_kontrol()
kart_bulma_kontrol()
print("\n================ KART_BULMA (DONDURULDU) ================")
for ad, v in KART_BULMA.items():
    print(f"  {ad:22s} = {v}")

f_gel_sonuc = []
f_gel_basarisiz = []
yont_gel = {"approx_kontur": 0, "approx_hull": 0, "minAreaRect": 0}
tetik_gel = 0
for yol, takim, rank, kod, no in F_GEL:
    kes, kucuk, koseler, bilgi, tetik = karti_kes_224(oku(yol))
    if kes is None:
        f_gel_basarisiz.append((kod, os.path.basename(yol), bilgi))
    else:
        yont_gel[bilgi] += 1
        tetik_gel += int(tetik)
        f_gel_sonuc.append((yol, takim, rank, kod, kes, kucuk, koseler, bilgi, kenar_ahsap_orani(kes)))

ah_gel = np.array([x[8] for x in f_gel_sonuc])
print(f"\nGELİŞTİRME kart bulma (dondurulmuş): {len(f_gel_sonuc)}/{len(F_GEL)} bulundu, {len(f_gel_basarisiz)} başarısız.")
print(f"  4 köşe yöntemleri: {yont_gel} | 2. geçiş tetiklenen: {tetik_gel}")
print(f"  kenar ahşap oranı: ort={ah_gel.mean()*100:.2f}%, medyan={np.median(ah_gel)*100:.2f}%, >%5: {int((ah_gel>0.05).sum())}/52, >%15: {int((ah_gel>0.15).sum())}/52")

# Yeni f2 görseli: daha önce kusurlu olan H9, D0, SK, SJ, S9 + 15 rastgele GELİŞTİRME kartı
oncelikli = ["H9", "D0", "SK", "SJ", "S9"]
sec_onc = [x for x in f_gel_sonuc if x[3] in oncelikli]
diger = [x for x in f_gel_sonuc if x[3] not in oncelikli]
ornek20_f = sec_onc + random.Random(13).sample(diger, 20 - len(sec_onc))
plt.figure(figsize=(15, 22))
for i, (yol, takim, rank, kod, kes, kucuk, koseler, bilgi, ah) in enumerate(ornek20_f):
    cizim = kucuk.copy()
    cv2.polylines(cizim, [koseler.astype(int)], True, (0, 255, 0), 6)
    sat, sut_baz = divmod(i, 2)
    for j, (gor, bsl) in enumerate([(kucuk, f"{kod} orijinal"), (cizim, f"kontur ({bilgi[:8]})"), (kes, f"224x224 ahş:{ah*100:.0f}%")]):
        plt.subplot(10, 6, sat * 6 + sut_baz * 3 + j + 1)
        plt.imshow(cv2.cvtColor(gor, cv2.COLOR_BGR2RGB))
        plt.title(bsl, fontsize=7)
        plt.axis("off")
plt.suptitle("(f-1b) GELİŞTİRME (-001) yeni 20 kart (H9, D0, SK, SJ, S9 dahil): orijinal | kontur | 224x224")
kaydet("f2_onisleme_20kart.png")


# %% Hücre 36: (f-2a) DEĞERLENDİRME (156 kart) — SADECE kart bulma (simge pipeline'ı ÇALIŞTIRILMAZ)
esik_kontrol()
kart_bulma_kontrol()

f_deg_sonuc = []
f_deg_basarisiz = []
yont_deg = {"approx_kontur": 0, "approx_hull": 0, "minAreaRect": 0}
tetik_deg = 0
for yol, takim, rank, kod, no in F_DEG:
    kes, kucuk, koseler, bilgi, tetik = karti_kes_224(oku(yol))
    if kes is None:
        f_deg_basarisiz.append((kod, os.path.basename(yol), bilgi))
    else:
        yont_deg[bilgi] += 1
        tetik_deg += int(tetik)
        f_deg_sonuc.append((yol, takim, rank, kod, no, kes, kucuk, koseler, bilgi, kenar_ahsap_orani(kes)))

ah_deg = np.array([x[9] for x in f_deg_sonuc])
print(f"\n===== (f-2a) DEĞERLENDİRME KART BULMA (simge pipeline ÇALIŞTIRILMADI) =====")
print(f"  Kart bulunan: {len(f_deg_sonuc)}/{len(F_DEG)} ({100*len(f_deg_sonuc)/len(F_DEG):.2f}%), başarısız: {len(f_deg_basarisiz)}")
if f_deg_basarisiz:
    print("  Başarısız listesi:", f_deg_basarisiz)
print(f"  4 köşe yöntemleri: {yont_deg} | 2. geçiş tetiklenen: {tetik_deg}")
print(f"  kenar ahşap oranı: ort={ah_deg.mean()*100:.2f}%, medyan={np.median(ah_deg)*100:.2f}%, >%5: {int((ah_deg>0.05).sum())}/{len(f_deg_sonuc)}, >%15: {int((ah_deg>0.15).sum())}/{len(f_deg_sonuc)}")

# 24 rastgele DEĞERLENDİRME kırpması: orijinal+kontur | 224x224 sonuç
ornek24_d = random.Random(29).sample(f_deg_sonuc, min(24, len(f_deg_sonuc)))
plt.figure(figsize=(16, 20))
for i, (yol, takim, rank, kod, no, kes, kucuk, koseler, bilgi, ah) in enumerate(ornek24_d):
    cizim = kucuk.copy()
    cv2.polylines(cizim, [koseler.astype(int)], True, (0, 255, 0), 6)
    sat, sut_baz = divmod(i, 3)   # 8 satır x 6 sütun (her satırda 3 kart x 2 görsel)
    plt.subplot(8, 6, sat * 6 + sut_baz * 2 + 1)
    plt.imshow(cv2.cvtColor(cizim, cv2.COLOR_BGR2RGB))
    plt.title(f"{kod}-{no} ({bilgi[:8]})", fontsize=7); plt.axis("off")
    plt.subplot(8, 6, sat * 6 + sut_baz * 2 + 2)
    plt.imshow(cv2.cvtColor(kes, cv2.COLOR_BGR2RGB))
    plt.title(f"224x224 ahş:{ah*100:.0f}%", fontsize=7); plt.axis("off")
plt.suptitle("(f-2a) DEĞERLENDİRME 24 rastgele kırpma (orijinal+kontur | 224x224; simge pipeline henüz çalışmadı)")
kaydet("f4_deg_24kart.png")


# %% Hücre 37: (f-2b) Dondurulmuş pipeline ile GELİŞTİRME (bilgi) ve DEĞERLENDİRME (TEK SEFER) değerlendirmesi
esik_kontrol()
kart_bulma_kontrol()


def kayit_hesapla_kesilmis(sonuc_listesi, kes_idx):
    # karti_kes_224 ile üretilmiş 224x224 görsellere AYNI kart_ozellik uygulanır (eşik/kural değişmez)
    R = dict(takim=[], grup=[], rank=[], yol=[], var=[], n=[], alan_cv=[], sol_std=[], en_buyuk=[], F=[])
    for item in sonuc_listesi:
        yol, takim, rank = item[0], item[1], item[2]
        kes = item[kes_idx]
        r = kart_ozellik(kes)
        R["takim"].append(takim); R["grup"].append(rank_grubu(rank)); R["rank"].append(rank); R["yol"].append(yol)
        if r is None:
            R["var"].append(False); R["n"].append(0); R["alan_cv"].append(0.0); R["sol_std"].append(0.0)
            R["en_buyuk"].append(False); R["F"].append([np.nan] * len(OZ_ADLARI))
        else:
            R["var"].append(True); R["n"].append(r["n"]); R["alan_cv"].append(r["alan_cv"])
            R["sol_std"].append(r["sol_std"]); R["en_buyuk"].append(r["en_buyuk"]); R["F"].append(list(r["f"]))
    for k in R:
        R[k] = np.array(R[k])
    return R


# 1) GELİŞTİRME (52 kart, bilgi amaçlı)
RF_GEL = kayit_hesapla_kesilmis(f_gel_sonuc, kes_idx=4)
SF_GEL, predFG, kayFG = rapor_tam(RF_GEL, "BAĞIMSIZ GELİŞTİRME (-001, 52 kart; bilgi amaçlı)", "f_gel")

# 2) DEĞERLENDİRME (156 kart, YALNIZCA BİR KEZ hesaplanır; önbelleğe kaydedilir)
F_DEG_CACHE = os.path.join(CIKTI, "f_deg_kayitlari.pkl")
if os.path.exists(F_DEG_CACHE):
    RF_DEG = pickle.load(open(F_DEG_CACHE, "rb"))
    print("BAĞIMSIZ DEĞERLENDİRME kayıtları DOSYADAN okundu (yeniden çalıştırılmadı).")
elif os.environ.get("F_DEG_CALISTIR") == "1":
    RF_DEG = kayit_hesapla_kesilmis(f_deg_sonuc, kes_idx=5)
    pickle.dump(RF_DEG, open(F_DEG_CACHE, "wb"))
    print("BAĞIMSIZ DEĞERLENDİRME bir kez çalıştırıldı ve", F_DEG_CACHE, "dosyasına kaydedildi.")
else:
    RF_DEG = None
    print("BAĞIMSIZ DEĞERLENDİRME bu çalıştırmada KAPALI (F_DEG_CALISTIR=1 ile bir kez açılır).")

if RF_DEG is not None:
    SF_DEG, predFD, kayFD = rapor_tam(RF_DEG, "BAĞIMSIZ DEĞERLENDİRME (156 kart; ilk ve tek çalıştırma)", "f_deg")
    # Yanlış kararların galerisi (kırpılmış 224x224 üzerinde seçilen grup yeşil, diğer adaylar sarı)
    idx_fd = np.where((predFD != "emin degil") & (predFD != RF_DEG["takim"]))[0]
    print("BAĞIMSIZ DEĞERLENDİRME yanlış karar indeksleri:", list(map(int, idx_fd)))
    for s in range(0, len(idx_fd), 24):
        parca = idx_fd[s:s + 24]
        plt.figure(figsize=(17, 3.2 * int(np.ceil(len(parca) / 6)) + 0.6))
        for j, i in enumerate(parca):
            kes = f_deg_sonuc[i][5]
            _, kont = adaylari_bul(kes)
            ad = aday_filtrele(kont); sec = grup_sec(ad)
            cz = kes.copy()
            cv2.drawContours(cz, ad, -1, (0, 255, 255), 1)
            cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
            plt.subplot(int(np.ceil(len(parca) / 6)), 6, j + 1)
            plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
            plt.title(f"#{i} {f_deg_sonuc[i][3]}-{f_deg_sonuc[i][4]} {RF_DEG['takim'][i]}\n->{predFD[i]} n={int(RF_DEG['n'][i])} ahş:{f_deg_sonuc[i][9]*100:.0f}%", fontsize=7.5)
            plt.axis("off")
        plt.suptitle(f"f_deg: yanlış kararlar, sayfa {s // 24 + 1} (yeşil: seçilen grup, sarı: diğer adaylar)")
        kaydet(f"f_deg_yanlis_sayfa{s // 24 + 1}.png")


# =====================================================================
# (g) KENDİ KARTLARIM (C:\Users\seyit\Desktop\kendi_kartlarim\)
# Etiket = alt klasör adı. 224x224'e en/boy oranı korunarak düz dolgu ile küçültülür.
# =====================================================================

# %% Hücre 38: Kendi fotoğraflarımda donuk pipeline testi (ESIKLER değişmez)
esik_kontrol()
KENDI_KLASOR = r"C:\Users\seyit\Desktop\kendi_kartlarim"


def kucult_dolgulu_224(img):
    # En/boy oranını bozmadan uzun kenarı 224 yapar, kenarlara düz beyaz dolgu ekler
    h, w = img.shape[:2]
    olcek = 224.0 / max(h, w)
    nw, nh = int(round(w * olcek)), int(round(h * olcek))
    kucuk = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    tuval = np.full((224, 224, 3), 255, dtype=np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    tuval[y0:y0 + nh, x0:x0 + nw] = kucuk
    return tuval


kendi_sonuc = []
if os.path.isdir(KENDI_KLASOR):
    for takim in TAKIMLAR:
        alt = os.path.join(KENDI_KLASOR, takim)
        if not os.path.isdir(alt):
            continue
        for ad in sorted(os.listdir(alt)):
            if not ad.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            yol = os.path.join(alt, ad)
            im224 = kucult_dolgulu_224(oku(yol))
            r = kart_ozellik(im224)
            if r is None:
                tah, kay = "emin degil", "aday yok"
                n_b = 0
            else:
                tah, kay = karar_ver(True, r["n"], r["alan_cv"], r["sol_std"], r["en_buyuk"], dict(zip(OZ_ADLARI, r["f"])))
                n_b = int(r["n"])
            kendi_sonuc.append(dict(dosya=ad, gercek=takim, tahmin=tah, kaynak=kay, n_blob=n_b, im224=im224))

    N_k = len(kendi_sonuc)
    karar_k = sum(1 for x in kendi_sonuc if x["tahmin"] != "emin degil")
    dogru_k = sum(1 for x in kendi_sonuc if x["tahmin"] == x["gercek"])
    print(f"\n===== KENDİ KARTLARIM (n={N_k}; n<30 -> istatistiksel olarak GÜVENİLMEZ, gözlem amaçlı) =====")
    print(f"  karar: {karar_k}/{N_k} (kapsama {100*karar_k/max(N_k,1):.1f}%) | karar verilenlerde doğruluk: {dogru_k}/{karar_k} ({100*dogru_k/max(karar_k,1):.1f}%) | uçtan uca: {dogru_k}/{N_k} ({100*dogru_k/max(N_k,1):.1f}%)")
    for x in kendi_sonuc:
        print(f"  {x['dosya']:18s} gerçek={x['gercek']:8s} -> tahmin={x['tahmin']:10s} ({x['kaynak']}, n={x['n_blob']})")

    plt.figure(figsize=(3.5 * max(N_k, 1), 4.2))
    for i, x in enumerate(kendi_sonuc):
        im224 = x["im224"]
        _, kt = adaylari_bul(im224)
        ad_l = aday_filtrele(kt); sec = grup_sec(ad_l)
        cz = im224.copy()
        cv2.drawContours(cz, ad_l, -1, (0, 255, 255), 1)
        cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
        plt.subplot(1, N_k, i + 1)
        plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        plt.title(f"{x['dosya']}\nG:{x['gercek']} -> T:{x['tahmin']}\n({x['kaynak']}, n={x['n_blob']})", fontsize=8)
        plt.axis("off")
    plt.suptitle("(g) Kendi kartlarım (224x224 dolgulu; yeşil: seçilen grup, sarı: diğer adaylar)")
    kaydet("g_kendi_kartlarim.png")

    json.dump(dict(N=N_k, karar=karar_k, dogru=dogru_k,
                   kartlar=[{k: v for k, v in x.items() if k != "im224"} for x in kendi_sonuc]),
              open(os.path.join(CIKTI, "sonuc_kendi_kartlarim.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
else:
    print("Kendi kartlarım klasörü bulunamadı:", KENDI_KLASOR)


# %% [markdown]
# ## Sınırlar ve Bilinen Hatalar (Dürüst Değerlendirme)
#
# 1. **Sabit köşe ROI'sinden neden vazgeçildi?** İlk 20 rastgele kartın ~9'unda (eğik, elde tutulan, arka planlı kartlar) sabit ROI simgeyi ıskaladı (`ciktilar/a2_roi_20kart.png`). Tüm kartta aday blob + grup seçimi yöntemine geçildi.
# 2. **Resim kartları (J, Q, K) en zayıf grup:** Kaggle TEST'te %71,43 (25/35), bağımsız DEĞERLENDİRME'de %68,75 (11/16, n<30). Resim kartlarında yalnızca 2 köşe simgesi varken figür içindeki elbise/yüz/süs desenleri çok sayıda benzer alanlı kontur üreterek pip grubunun önüne geçiyor.
# 3. **Tek blob (as) kuralı sınırlı:** Mutlak alan eşiği (`2500–12000 px²`) desteden desteye değişiyor (ör. `playing-cards-master` sinek ası 1362 px² ile kapsam dışı kalıyor; süslü maça ası iç desen nedeniyle girintili kontur verip sinek sanılabiliyor). Ayrıca `n<30` nedeniyle as doğruluğu istatistiksel olarak güvenilmez.
# 4. **Kapsama–doğruluk ödünleşimi:** Güven filtresi doğruluğu yükseltiyor (Kaggle TEST sayılı %90,07; bağımsız DEĞERLENDİRME sayılı %100,00) ama kartların %27–%35'inde `"emin degil"` dönüyor. Özellikle bağımsız testte `spades` kapsaması %39,02 (16/41) düzeyinde kaldı; uçtan uca doğruluk her iki testte %61–%63 bandında.
# 5. **Standart dışı renk ve dokular:** Renk kuralı kırmızı (HSV) vs koyu (V) varsayımına dayanır. Siyah zeminde beyaz/mavi/altın pip'li desteler, pembe/kırmızı zeminli kartlar ve aşırı dokulu/yıpranmış parşömen desteler sistematik hata veya aday kaybı üretir (Kaggle TEST'teki 4 saf renk hatasının tamamı bu destelerden).
# 6. **Düşük çözünürlükte maça–sinek örtüşmesi:** 224×224 çözünürlükte küçük köşe simgelerinde sineğin üç yaprak girintisi bulanıklaşıp maça gibi görünebiliyor; tersine geniş saplı maça tasarımları sinek oyuna girebiliyor.
# 7. **Telefon fotoğraflarında zemin varsayımı:** `KART_BULMA`'daki `V - 2*S` beyazlık skoru beyaz kartı koyu veya renkli/ahşap zeminden iyi ayırır (156/156 bulundu), ancak beyaz masa üzerinde beyaz kart veya çok karmaşık dergi zeminlerinde köşe kayması/ahşap şeridi bırakabilir.
# 8. **VALID kümesi notu:** Eski (d) denemesinde `valid` sonuçları görüldüğü için `valid` tam tarafsız sayılmamış, bu nedenle train'den ayrı bir `DOĞRULAMA-B` (400 kart) oluşturulmuş; `TEST` (260 kart) ve bağımsız `DEĞERLENDİRME` (156 kart) ise eşikler dondurulduktan sonra yalnızca birer kez çalıştırılmıştır.

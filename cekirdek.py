"""
İskambil Kartı Simge Tanıma — Çekirdek Algoritma (Klasik Görüntü İşleme)
========================================================================
Derin öğrenme, sklearn veya hazır sınıflandırıcı YOKTUR.
Tek kart deneme için `demo.py` kullanılır:
    python demo.py "playing-cards-master\\img\\cards-[H7]-002.jpg" --kes [--debug]
"""
import numpy as np
import cv2

TAKIMLAR = ["hearts", "diamonds", "spades", "clubs"]
RESIM_KARTLARI = ["jack", "queen", "king"]
OZ_ADLARI = [
    "alan", "solidity", "kose", "kusur_say",
    "kirmizi_oran", "tepe_say", "cevre_oran", "dikdortgen", "hu3",
]

# =====================================================================
# 1) DONDURULMUŞ EŞİKLER
# =====================================================================
ESIKLER = dict(
    # Renk maskesi (HSV)
    KIRMIZI_H1=10, KIRMIZI_H2=170, KIRMIZI_S=110, KIRMIZI_V=60,
    KOYU_V=80, KOYU_V_MAX=140, KOYU_ORAN=0.6, ZEMIN_ALAN_ORAN=0.25,
    # Aday simge filtreleri
    ALAN_MIN=40, ALAN_MAX=12000, EN_BOY_MAX=2.2, SOLIDITY_MIN=0.70,
    KENAR_PAYI=1, ALAN_TOLERANS=0.35, DEFECT_DERIN=0.06,
    # Renk ve şekil oylama eşikleri (DM: diamonds/hearts, SC: clubs/spades)
    RENK_KIRMIZI_ORAN=0.5,
    DM_HU3=3.33, DM_TEPE=3.0, DM_DIKDORTGEN=0.759, DM_MIN_OY=1,
    SC_KUSUR_SAY=3.5, SC_CEVRE_ORAN=1.131, SC_KOSE=11, SC_MIN_OY=2,
    # Güven kontrolü ve resim kartı merkez payı
    GRUP_MIN_BLOB=2, GRUP_ALAN_CV=0.225, GRUP_SOL_STD=0.06,
    TEK_BLOB_KABUL=True, TEK_ALAN_MIN=2500, TEK_SOL_MIN=0.80,
    RESIM_MERKEZ_PAY=50, RESIM_YAN_SERIT=40,
)
# Eşikleri kilitle (testte hile/değişiklik olmasın)
ESIKLER_DONDURULDU = dict(ESIKLER)

KART_BULMA = dict(
    # 1. geçiş: beyazlık skoru + Otsu
    UZUN_KENAR=1000, BEYAZLIK_K_S=2.0,
    ALAN_MIN_ORAN=0.05, ALAN_MAX_ORAN=0.75, MORF_KAPAMA_1=15, MORF_ACMA_1=7,
    EPS_LIST=(0.02, 0.03, 0.04, 0.05, 0.06),
    # 2. geçiş: kenarda ahşap masa kaldıysa tekrar kırpma
    IKI_GECIS=True, IKI_GECIS_AHSAP_ESIK=0.05,
    ALAN_MIN_ORAN_2=0.40, ALAN_MAX_ORAN_2=0.98, MORF_KAPAMA_2=7, MORF_ACMA_2=3,
    # Açık zemin yedeği: Canny kenar + kapama
    KENAR_CANNY_ALT=30, KENAR_CANNY_UST=100, KENAR_KAPAMA=9, KENAR_ALAN_MAX=0.96,
    KENAR_SERIT_PX=6, WARP_MOD="kare",
)
KART_BULMA_DONDURULDU = dict(KART_BULMA)


def esik_kontrol():
    """ESIKLER sözlüğünün deney sırasında değişmediğini doğrular."""
    assert ESIKLER == ESIKLER_DONDURULDU, "ESIKLER değiştirilmiş!"


def kart_bulma_kontrol():
    """KART_BULMA sözlüğünün deney sırasında değişmediğini doğrular."""
    assert KART_BULMA == KART_BULMA_DONDURULDU, "KART_BULMA değiştirilmiş!"


# =====================================================================
# 2) RESİM OKUMA VE BOYUTLANDIRMA
# =====================================================================
def oku(yol):
    """Türkçe karakterli dosya yollarını destekleyerek renkli BGR görüntü okur."""
    return cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)


def kucult_dolgulu_224(img):
    """En-boy oranını koruyarak görüntüyü beyaz tuval üzerinde 224x224'e küçültür."""
    yukseklik, genislik = img.shape[:2]
    olcek = 224.0 / max(yukseklik, genislik)
    yeni_w = int(round(genislik * olcek))
    yeni_h = int(round(yukseklik * olcek))

    tuval = np.full((224, 224, 3), 255, dtype=np.uint8)
    y0 = (224 - yeni_h) // 2
    x0 = (224 - yeni_w) // 2
    tuval[y0:y0 + yeni_h, x0:x0 + yeni_w] = cv2.resize(img, (yeni_w, yeni_h), interpolation=cv2.INTER_AREA)
    return tuval


def rank_grubu(rank):
    """Rütbe adını 'as', 'resim' veya 'sayili' üst grubuna eşler."""
    if rank == "ace":
        return "as"
    if rank in RESIM_KARTLARI:
        return "resim"
    return "sayili"


# =====================================================================
# 3) ADAY SİMGE BULMA, FİLTRELEME VE GRUP SEÇİMİ
# =====================================================================
def adaylari_bul(img, kapama=True):
    """HSV kırmızı ve uyarlamalı koyu maskelerini birleştirip aday konturları çıkarır."""
    esik = ESIKLER
    # Resmi renk (H), canlılık (S), parlaklık (V) diye 3'e böl
    h_kanal, s_kanal, v_kanal = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))

    # Kırmızı yerleri beyaz (255), gerisini siyah (0) yap
    kirmizi_ton = (h_kanal <= esik["KIRMIZI_H1"]) | (h_kanal >= esik["KIRMIZI_H2"])
    kirmizi_maske = (kirmizi_ton & (s_kanal >= esik["KIRMIZI_S"]) & (v_kanal >= esik["KIRMIZI_V"])).astype(np.uint8) * 255

    # Siyah/koyu yerleri beyaz (255) yap
    koyu_esik = int(np.clip(esik["KOYU_ORAN"] * np.median(v_kanal), esik["KOYU_V"], esik["KOYU_V_MAX"]))
    koyu_maske = (v_kanal <= koyu_esik).astype(np.uint8) * 255

    # Kırmızı ve siyahı tek maskede birleştir
    maske = cv2.bitwise_or(kirmizi_maske, koyu_maske)
    if kapama:
        # İçteki siyah delikleri kapat (yakın simgeler yapışmasın diye bazen kapalı)
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # Dıştaki beyaz tozları sil
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Beyaz şekillerin dış sınırlarını ve iç deliklerini çiz
    konturlar, hiyerarsi = cv2.findContours(maske, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    yukseklik, genislik = img.shape[:2]
    sonuc = []
    if hiyerarsi is None:
        return maske, sonuc

    for i, kontur in enumerate(konturlar):
        dis_kontur_mu = (hiyerarsi[0][i][3] == -1)
        if not dis_kontur_mu:
            continue
        sonuc.append(kontur)

        # Koyu/kırmızı zeminli kartlarda zeminin içindeki simge deliklerini de aday olarak ekle
        x, y, w, h = cv2.boundingRect(kontur)
        kenara_degiyor = (x <= 1 or y <= 1 or x + w >= genislik - 1 or y + h >= yukseklik - 1)
        buyuk_zemin = cv2.contourArea(kontur) > esik["ZEMIN_ALAN_ORAN"] * yukseklik * genislik
        if kenara_degiyor and buyuk_zemin:
            for j in range(len(konturlar)):
                if hiyerarsi[0][j][3] == i:
                    sonuc.append(konturlar[j])
    return maske, sonuc


def aday_filtrele(konturlar, boyut=224):
    """Alan, kenar payı, en/boy oranı ve dışbükey doluluk (solidity) ile adayları eler."""
    esik = ESIKLER
    pay = esik["KENAR_PAYI"]
    adaylar = []
    for kontur in konturlar:
        # 1) Çok küçük tozları ve dev şekilleri at
        alan = cv2.contourArea(kontur)
        if not (esik["ALAN_MIN"] <= alan <= esik["ALAN_MAX"]):
            continue
        # 2) Kenara yapışık gölge/masa artığını at
        x, y, w, h = cv2.boundingRect(kontur)
        if x <= pay or y <= pay or x + w >= boyut - pay or y + h >= boyut - pay:
            continue
        # 3) Çok ince-uzun çizgileri at
        en_boy = max(w, h) / max(1, min(w, h))
        if en_boy > esik["EN_BOY_MAX"]:
            continue
        # 4) İçi boş 7, J, K gibi harfleri at (doluluk >= %70)
        hull_alan = cv2.contourArea(cv2.convexHull(kontur))
        if hull_alan > 0 and (alan / hull_alan) >= esik["SOLIDITY_MIN"]:
            adaylar.append(kontur)
    return adaylar


def grup_sec(adaylar):
    """Benzer alanlı (±%35) en güçlü tekrar eden simge grubunu (skor = n² × ortalama alan) seçer."""
    if not adaylar:
        return []
    alanlar = np.array([cv2.contourArea(c) for c in adaylar])
    en_iyi_indeksler = None
    en_iyi_skor = -1.0

    # Aynı boydaki şekilleri grupla; en yüksek (adet² × alan) puanlı ana grubu seç
    for referans_alan in alanlar:
        benzerler = np.where(np.abs(alanlar - referans_alan) <= ESIKLER["ALAN_TOLERANS"] * referans_alan)[0]
        skor = (len(benzerler) ** 2) * alanlar[benzerler].mean()
        if skor > en_iyi_skor:
            en_iyi_skor = skor
            en_iyi_indeksler = benzerler
    return [adaylar[i] for i in en_iyi_indeksler]


# =====================================================================
# 4) DÖNMEYE DAYANIKLI ÖZELLİKLER VE TAKIM KARARI
# =====================================================================
def radyal_profil(kontur, nokta_sayisi=120, pencere=5):
    """Kontur boyunca eşit aralıklı noktaların ağırlık merkezine normalize mesafe profilini çıkarır."""
    noktalar = kontur.reshape(-1, 2).astype(np.float64)
    kapali = np.vstack([noktalar, noktalar[:1]])
    adimlar = np.hypot(*np.diff(kapali, axis=0).T)
    yol = np.concatenate([[0], np.cumsum(adimlar)])

    hedef = np.linspace(0, yol[-1], nokta_sayisi, endpoint=False)
    x = np.interp(hedef, yol, kapali[:, 0])
    y = np.interp(hedef, yol, kapali[:, 1])

    moment = cv2.moments(kontur)
    merkez_x = moment["m10"] / max(moment["m00"], 1e-9)
    merkez_y = moment["m01"] / max(moment["m00"], 1e-9)

    mesafe = np.hypot(x - merkez_x, y - merkez_y)
    mesafe /= max(mesafe.max(), 1e-9)

    # Dairesel yumuşatma (baş ve son birbirine bağlı)
    genisletilmis = np.concatenate([mesafe[-pencere:], mesafe, mesafe[:pencere]])
    yumusak = np.convolve(genisletilmis, np.ones(pencere) / pencere, mode="same")
    return yumusak[pencere:-pencere]


def tepe_bul(profil, yaricap=7, derinlik=0.08):
    """Dairesel radyal profildeki belirgin yerel tepe noktalarını bulur."""
    n = len(profil)
    tepeler = []
    for i in range(n):
        yakin_pencere = profil[[(i + j) % n for j in range(-yaricap, yaricap + 1)]]
        genis_pencere = profil[[(i + j) % n for j in range(-2 * yaricap, 2 * yaricap + 1)]]
        yerel_max_mi = (profil[i] == yakin_pencere.max()) and (np.argmax(yakin_pencere) == yaricap)
        yeterince_derin_mi = (profil[i] - genis_pencere.min()) >= derinlik
        if yerel_max_mi and yeterince_derin_mi:
            tepeler.append(profil[i])
    return tepeler


def blob_ozellik(kontur, img, hsv):
    """Tek bir simge konturundan dönmeye dayanıklı 9 şekil/renk özelliği hesaplar."""
    esik = ESIKLER
    alan = cv2.contourArea(kontur)
    cevre = cv2.arcLength(kontur, True)
    hull = cv2.convexHull(kontur)

    # Doluluk, köşe sayısı (Sinek çok) ve çevre oranı (Sinek uzun)
    solidity = alan / max(1.0, cv2.contourArea(hull))
    kose = len(cv2.approxPolyDP(kontur, 0.02 * cevre, True))
    cevre_oran = cevre / max(1.0, cv2.arcLength(hull, True))

    # İçe çentik sayısı: Sinek 4+, Maça 2
    hull_idx = cv2.convexHull(kontur, returnPoints=False)
    kusurlar = cv2.convexityDefects(kontur, hull_idx) if len(hull_idx) > 3 else None
    derinlikler = list(kusurlar.reshape(-1, 4)[:, 3] / 256.0 / np.sqrt(alan)) if kusurlar is not None else []
    kusur_say = sum(1 for d in derinlikler if d > esik["DEFECT_DERIN"])

    # Kutu doluluğu: Karo daha dolu
    (_, _), (w, h), _ = cv2.minAreaRect(kontur)
    dikdortgen = alan / max(1.0, w * h)

    # Simetri ölçüsü: Karo simetrik, Kupa değil
    hu2 = cv2.HuMoments(cv2.moments(kontur)).flatten()[2]
    hu3 = -np.sign(hu2) * np.log10(abs(hu2) + 1e-12)

    # Simge kırmızı mı siyah mı?
    blob_maske = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(blob_maske, [kontur], -1, 255, -1)
    h_ic = hsv[:, :, 0][blob_maske > 0]
    s_ic = hsv[:, :, 1][blob_maske > 0]
    kirmizi_oran = np.mean(((h_ic <= esik["KIRMIZI_H1"]) | (h_ic >= esik["KIRMIZI_H2"])) & (s_ic >= esik["KIRMIZI_S"]))

    # Sivri tepe sayısı: Karo 4, Kupa 3
    tepe_say = len(tepe_bul(radyal_profil(kontur)))
    return [alan, solidity, kose, kusur_say, kirmizi_oran, tepe_say, cevre_oran, dikdortgen, hu3]


def merkez_disi_filtre(adaylar, pay, boyut=224):
    """Resim kartlarında merkezdeki figür desenlerini eleyip dış şeritteki simgeleri bırakır."""
    temiz = []
    for kontur in adaylar:
        x, y, w, h = cv2.boundingRect(kontur)
        cx, cy = x + w / 2.0, y + h / 2.0
        merkezde_mi = (pay <= cx <= boyut - pay) and (pay <= cy <= boyut - pay)
        if not merkezde_mi:
            temiz.append(kontur)
    return temiz


def yan_serit_filtre(adaylar, serit, boyut=224):
    """Yalnızca kartın en sol ve en sağ kenar şeridindeki (köşe bandı) adayları bırakır."""
    temiz = []
    for kontur in adaylar:
        x, _, w, _ = cv2.boundingRect(kontur)
        cx = x + w / 2.0
        if cx < serit or cx > boyut - serit:
            temiz.append(kontur)
    return temiz


def takim_oyla(ozellikler):
    """Renk ve 3'lü şekil oylamasıyla 4 takımdan birini seçer."""
    esik = ESIKLER
    # True=1, False=0 şeklinde 3 özellikten oy topla
    if ozellikler["kirmizi_oran"] >= esik["RENK_KIRMIZI_ORAN"]:
        # Kırmızı: 1+ oy -> Karo, yoksa Kupa
        karo_oyu = (
            int(ozellikler["hu3"] > esik["DM_HU3"])
            + int(ozellikler["tepe_say"] > esik["DM_TEPE"])
            + int(ozellikler["dikdortgen"] > esik["DM_DIKDORTGEN"])
        )
        return "diamonds" if karo_oyu >= esik["DM_MIN_OY"] else "hearts"

    # Siyah: 2+ oy -> Sinek, yoksa Maça
    sinek_oyu = (
        int(ozellikler["kusur_say"] > esik["SC_KUSUR_SAY"])
        + int(ozellikler["cevre_oran"] > esik["SC_CEVRE_ORAN"])
        + int(ozellikler["kose"] > esik["SC_KOSE"])
    )
    return "clubs" if sinek_oyu >= esik["SC_MIN_OY"] else "spades"


def _adaydan_tahmin(img224, adaylar, ek=""):
    """Verilen aday konturlardan grup seçimi, güven kontrolü ve takım oylaması yapar."""
    esik = ESIKLER
    secilen = grup_sec(adaylar)
    if not secilen:
        return "emin degil", "aday yok"

    en_buyuk_mu = max(cv2.contourArea(c) for c in secilen) >= max(cv2.contourArea(c) for c in adaylar)
    hsv = cv2.cvtColor(img224, cv2.COLOR_BGR2HSV)
    ozellik_matrisi = np.array([blob_ozellik(c, img224, hsv) for c in secilen])

    # Simgeler birbirine benziyor mu? (medyan al ki 1 bozuk şekil sonucu bozmasın)
    n_blob = len(secilen)
    alan_cv = ozellik_matrisi[:, 0].std() / ozellik_matrisi[:, 0].mean()
    sol_std = ozellik_matrisi[:, 1].std()
    medyan_oz = dict(zip(OZ_ADLARI, np.median(ozellik_matrisi, axis=0)))

    # Grup tutarsızsa yanlış atma, 'emin degil' de
    if n_blob >= esik["GRUP_MIN_BLOB"]:
        if alan_cv > esik["GRUP_ALAN_CV"] or sol_std > esik["GRUP_SOL_STD"]:
            return "emin degil", "grup tutarsiz"
        kaynak = f">=2 blob{ek}"
    else:
        tek_gecerli = (
            esik["TEK_BLOB_KABUL"]
            and esik["TEK_ALAN_MIN"] <= medyan_oz["alan"] <= esik["ALAN_MAX"]
            and medyan_oz["solidity"] >= esik["TEK_SOL_MIN"]
            and en_buyuk_mu
        )
        if not tek_gecerli:
            return "emin degil", "tek blob (sart saglanmadi)"
        kaynak = f"tek blob{ek}"

    return takim_oyla(medyan_oz), kaynak


def kart_tahmin(img224, resim_karti=False, as_konturu=None):
    """224x224 kart görüntüsünden takım tahmini ve karar kaynağını döndürür."""
    # 1. Kapı (As): ortadaki tek As simgesinden direkt takım oku
    if as_konturu is not None:
        hsv = cv2.cvtColor(img224, cv2.COLOR_BGR2HSV)
        ozellikler = dict(zip(OZ_ADLARI, blob_ozellik(as_konturu, img224, hsv)))
        return takim_oyla(ozellikler), "merkez as"

    # 2. Kapı (Resim J/Q/K): ortadaki figürü kapat, köşelere bak
    if resim_karti:
        adaylar = aday_filtrele(adaylari_bul(img224, kapama=False)[1])
        dis_adaylar = merkez_disi_filtre(adaylar, ESIKLER["RESIM_MERKEZ_PAY"])
        takim, neden = _adaydan_tahmin(img224, dis_adaylar, ek=" (resim kose)")
        # Olmazsa sadece en sol/sağ dar şeride bak
        if takim == "emin degil":
            dar_adaylar = yan_serit_filtre(adaylar, ESIKLER["RESIM_YAN_SERIT"])
            return _adaydan_tahmin(img224, dar_adaylar, ek=" (dar kose)")
        return takim, neden

    # 3. Kapı (Sayılı 2..10): kapamalı dene, tutarsızsa kapamasız dene
    adaylar = aday_filtrele(adaylari_bul(img224, kapama=True)[1])
    takim, neden = _adaydan_tahmin(img224, adaylar)
    if neden == "grup tutarsiz":
        kapamasiz_adaylar = aday_filtrele(adaylari_bul(img224, kapama=False)[1])
        return _adaydan_tahmin(img224, kapamasiz_adaylar, ek=" (kapamasiz)")
    return takim, neden


# =====================================================================
# 5) TELEFON FOTOĞRAFINDAN KART BULMA VE 224x224'E PERSPEKTİF GERDİRME
# =====================================================================
def koseleri_sirala(noktalar):
    """4 köşe noktasını [sol-üst, sağ-üst, sağ-alt, sol-alt] ve dikey hizada sıralar."""
    pts = np.array(noktalar, dtype=np.float32).reshape(4, 2) #Noktaları düzgün bir tabloya çevirir: 4 satır 2 sütun 
    toplam = pts.sum(axis=1)
    fark = np.diff(pts, axis=1).reshape(-1)
    sirali = np.array([
        pts[np.argmin(toplam)],
        pts[np.argmin(fark)],
        pts[np.argmax(toplam)],
        pts[np.argmax(fark)],
    ], dtype=np.float32)

    ust_kenar = np.linalg.norm(sirali[1] - sirali[0])
    sol_kenar = np.linalg.norm(sirali[3] - sirali[0])
    return np.roll(sirali, -1, axis=0) if ust_kenar > sol_kenar else sirali


def dort_kose_bul(kontur):
    """Konturdan kademeli approxPolyDP (gerekirse convexHull veya minAreaRect) ile 4 köşe bulur."""
    for hedef_kontur in (kontur, cv2.convexHull(kontur)):
        cevre = cv2.arcLength(hedef_kontur, True)
        for eps in KART_BULMA["EPS_LIST"]:
            yaklasim = cv2.approxPolyDP(hedef_kontur, eps * cevre, True)
            if len(yaklasim) == 4 and cv2.isContourConvex(yaklasim):
                return koseleri_sirala(yaklasim)
    return koseleri_sirala(cv2.boxPoints(cv2.minAreaRect(kontur)))


def kart_kontur_bul(kucuk, min_alan_oran, max_alan_oran, kapama_boyut, acma_boyut):
    """Beyazlık skoru (V - 2*S) ve Otsu eşikleme ile kartın dış konturunu bulur."""
    yukseklik, genislik = kucuk.shape[:2]
    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV)
    # Beyaz kart parlar, renkli masa kararır (V - 2*S)
    beyazlik = np.clip(
        hsv[:, :, 2].astype(np.float32) - KART_BULMA["BEYAZLIK_K_S"] * hsv[:, :, 1].astype(np.float32),
        0, 255,
    ).astype(np.uint8)

    # Siyah-beyaz yap; CLOSE delikleri kapatır, OPEN tozları siler
    _, ikili = cv2.threshold(cv2.GaussianBlur(beyazlik, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ikili = cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, np.ones((kapama_boyut, kapama_boyut), np.uint8))
    ikili = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, np.ones((acma_boyut, acma_boyut), np.uint8))

    konturlar, _ = cv2.findContours(ikili, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    toplam_alan = yukseklik * genislik
    adaylar = [c for c in konturlar if min_alan_oran * toplam_alan <= cv2.contourArea(c) <= max_alan_oran * toplam_alan]
    return max(adaylar, key=cv2.contourArea) if adaylar else None


def kenar_ahsap_orani(img224):
    """Kırpılmış kartın dış şeridinde ahşap/masa pikseli kalıp kalmadığını ölçer."""
    serit = KART_BULMA["KENAR_SERIT_PX"]
    h, s, v = cv2.split(cv2.cvtColor(img224, cv2.COLOR_BGR2HSV))
    beyazlik = np.clip(v.astype(np.float32) - 2.0 * s.astype(np.float32), 0, 255)
    ahsap = (h >= 8) & (h <= 35) & (s >= 45) & (beyazlik < 80)

    kenar_maske = np.zeros(img224.shape[:2], bool)
    kenar_maske[:serit, :] = kenar_maske[-serit:, :] = True
    kenar_maske[:, :serit] = kenar_maske[:, -serit:] = True
    return float(np.mean(ahsap[kenar_maske]))


def kart_kontur_bul_kenar(kucuk, min_alan_oran, max_alan_oran):
    """Açık renkli zeminde Otsu başarısız olduğunda Canny kenar + kapama ile kart sınırını bulur."""
    ayar = KART_BULMA
    yukseklik, genislik = kucuk.shape[:2]
    gri = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    kenar = cv2.Canny(gri, ayar["KENAR_CANNY_ALT"], ayar["KENAR_CANNY_UST"])
    kenar = cv2.morphologyEx(kenar, cv2.MORPH_CLOSE, np.ones((ayar["KENAR_KAPAMA"], ayar["KENAR_KAPAMA"]), np.uint8))
    kenar = cv2.dilate(kenar, np.ones((3, 3), np.uint8))

    konturlar, _ = cv2.findContours(kenar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    toplam_alan = yukseklik * genislik
    adaylar = [c for c in konturlar if min_alan_oran * toplam_alan <= cv2.contourArea(c) <= max_alan_oran * toplam_alan]
    return max(adaylar, key=cv2.contourArea) if adaylar else None


def karti_kes_224(img):
    """Telefon fotoğrafından kartı bulur ve perspektif dönüşümüyle 224x224'e düzleştirir."""
    return hazirla_224(img, zorla_kes=True)[0]


def hazirla_224(img, zorla_kes=False):
    """Kartın kesilmeye ihtiyacı olup olmadığını otomatik anlar; (img224, mod_etiketi) döndürür."""
    if not zorla_kes and img.shape[0] == 224 and img.shape[1] == 224:
        return img.copy(), "Hazır 224×224 (kesilmedi)"

    ayar = KART_BULMA
    yukseklik, genislik = img.shape[:2]
    uzun_kenar = max(yukseklik, genislik)
    if uzun_kenar > ayar["UZUN_KENAR"]:
        olcek = ayar["UZUN_KENAR"] / uzun_kenar
        kucuk = cv2.resize(img, (int(genislik * olcek), int(yukseklik * olcek)), interpolation=cv2.INTER_AREA)
    else:
        kucuk = img.copy()

    # Önce Otsu ile bul; beyaz masada bulamazsa Canny dene; yine yoksa zaten kesilmiştir
    kontur = kart_kontur_bul(kucuk, ayar["ALAN_MIN_ORAN"], ayar["ALAN_MAX_ORAN"], ayar["MORF_KAPAMA_1"], ayar["MORF_ACMA_1"])
    mod = "Otomatik kesildi (Otsu)"
    if kontur is None:
        kontur = kart_kontur_bul_kenar(kucuk, ayar["ALAN_MIN_ORAN"], ayar["KENAR_ALAN_MAX"])
        mod = "Otomatik kesildi (Canny kenar)"
    if kontur is None:
        return kucult_dolgulu_224(img), "Doğrudan küçültüldü (arka plan yok)"

    # Eğik kartı 4 köşesinden tutup 224x224 düz kare yap
    hedef = np.array([[0, 0], [223, 0], [223, 223], [0, 223]], dtype=np.float32)
    kesilmis = cv2.warpPerspective(kucuk, cv2.getPerspectiveTransform(dort_kose_bul(kontur), hedef), (224, 224))

    if ayar["IKI_GECIS"] and kenar_ahsap_orani(kesilmis) > ayar["IKI_GECIS_AHSAP_ESIK"]:
        kontur_2 = kart_kontur_bul(kesilmis, ayar["ALAN_MIN_ORAN_2"], ayar["ALAN_MAX_ORAN_2"], ayar["MORF_KAPAMA_2"], ayar["MORF_ACMA_2"])
        if kontur_2 is not None:
            kesilmis = cv2.warpPerspective(kesilmis, cv2.getPerspectiveTransform(dort_kose_bul(kontur_2), hedef), (224, 224))
            mod = "Otomatik kesildi (Otsu, 2. geçiş)"
    return kesilmis, mod


if __name__ == "__main__":
    import demo
    demo.main()

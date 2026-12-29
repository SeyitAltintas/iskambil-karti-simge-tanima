"""
ADIM 3 — Özellik Çıkar, Güven Kontrolü Yap ve Takımı Oyla
=========================================================
Akış sırası: kart_tahmin -> _adaydan_tahmin -> blob_ozellik (radyal_profil, tepe_bul) -> takim_oyla
"""
import numpy as np
import cv2
from algoritma.adim0_ayarlar import ESIKLER, OZ_ADLARI
from algoritma.adim2_simge_bul import adaylari_bul, aday_filtrele, merkez_disi_filtre, yan_serit_filtre, grup_sec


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

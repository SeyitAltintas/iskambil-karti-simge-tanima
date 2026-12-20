"""
İskambil Kartı Rütbe Tanıma (A, 2..10, RESIM) — Klasik Görüntü İşleme
=====================================================================
Takım modülünden (cekirdek.py) BAĞIMSIZ çalışır; ESIKLER ve KART_BULMA'ya dokunmaz.
Kendi dondurulmuş eşik sözlüğü (ESIKLER_RUTBE) ve kendi "rutbe emin degil" çıkışı vardır.
Kullanılan yöntemler: HSV maske, 3x3 morfolojik açma (kapamasız), kontur, alan, Canny kenar yoğunluğu.
"""
import numpy as np
import cv2
import cekirdek as ck

RUTBE_SINIFLARI = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "RESIM"]
RANK_ETIKET = {
    "ace": "A", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "jack": "RESIM", "queen": "RESIM", "king": "RESIM",
}

# =====================================================================
# DONDURULMUŞ RÜTBE EŞİKLERİ (GELİŞTİRME seed=31'den seçildi)
# =====================================================================
ESIKLER_RUTBE = dict(
    MORFOLOJI="a_kapamasiz_3x3_ac",  # kapamasız 3x3 açma (5x5 kapama köşe pip'ini ana pip'e yapıştırıyordu)
    # Merkez resim kartı kontrolü (her kenardan %20 içeride = 45..179, pip'ler maskelenmiş Canny yoğunluğu)
    MERKEZ_PAY_PX=45,
    CANNY_ALT=60,
    CANNY_UST=150,
    RESIM_KENAR_ALT=0.06,            # < 0.06 -> temiz sayılı/as bölgesi (v2: v1 0.08 idi)
    RESIM_KENAR_UST=0.21,            # >= 0.21 -> RESIM (J/Q/K); [0.06, 0.21) -> rutbe emin degil (v2: v1 0.16 idi)
    # Köşe ayıklama: birincil kural = grup medyanına göre göreli alan; ikincil = resim kenarına mesafe (px)
    KOSE_ALAN_ORAN=0.55,
    KOSE_KENAR_PX=18,
    KOSE_KENAR_ALAN_ORAN=0.85,
    # Sayılı ve As karar / güven kuralları
    AS_ALAN_MIN=2000,                # n=1 ve alan >= 2000 -> A (v2: v1 600 idi, kırık 2/3 kartları elendi)
    SAYILI_PIP_ALAN_MIN=250,         # n in [2..10] için medyan pip alanı >= 250 (sadece köşe pip'i grubunu eler)
    SAYILI_ALAN_CV_MAX=0.10,         # grup içi alan değişimi <= 0.10 (v2: v1 0.20 idi)
)
ESIKLER_RUTBE_DONDURULDU = dict(ESIKLER_RUTBE)


def esik_rutbe_kontrol():
    ck.esik_kontrol()
    ck.kart_bulma_kontrol()
    assert ESIKLER_RUTBE == ESIKLER_RUTBE_DONDURULDU, "ESIKLER_RUTBE değiştirilmiş!"


def rutbe_adaylari_bul(img224, morf=None):
    # Takım pipeline'ındaki HSV eşikleri aynı kalır; sadece morfoloji kapamasız 3x3 açmadır.
    E = ck.ESIKLER
    if morf is None:
        morf = ESIKLER_RUTBE["MORFOLOJI"]
    h, s, v = cv2.split(cv2.cvtColor(img224, cv2.COLOR_BGR2HSV))
    kirmizi = (((h <= E["KIRMIZI_H1"]) | (h >= E["KIRMIZI_H2"])) & (s >= E["KIRMIZI_S"]) & (v >= E["KIRMIZI_V"])).astype(np.uint8) * 255
    koyu_esik = int(np.clip(E["KOYU_ORAN"] * np.median(v), E["KOYU_V"], E["KOYU_V_MAX"]))
    koyu = (v <= koyu_esik).astype(np.uint8) * 255
    maske = cv2.bitwise_or(kirmizi, koyu)

    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    if morf == "a_kapamasiz_3x3_ac":
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, k3)
    elif morf == "b_3x3_ac_kapa":
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, k3)
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, k3)
    else:
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, k5)
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, k3)

    kt, hier = cv2.findContours(maske, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    sonuc = []
    if hier is not None:
        for i, c in enumerate(kt):
            if hier[0][i][3] == -1:
                sonuc.append(c)
                x, y, w, hh = cv2.boundingRect(c)
                kenarda = x <= 1 or y <= 1 or x + w >= 223 or y + hh >= 223
                if kenarda and cv2.contourArea(c) > E["ZEMIN_ALAN_ORAN"] * 224 * 224:
                    sonuc += [kt[j] for j in range(len(kt)) if hier[0][j][3] == i]
    return maske, ck.aday_filtrele(sonuc)


def merkez_kenar_yogunlugu(img224, pip_konturlari):
    R = ESIKLER_RUTBE
    p = R["MERKEZ_PAY_PX"]
    gri = cv2.cvtColor(img224, cv2.COLOR_BGR2GRAY)
    pip_mask = np.zeros((224, 224), np.uint8)
    if pip_konturlari:
        cv2.drawContours(pip_mask, pip_konturlari, -1, 255, -1)
        pip_mask = cv2.dilate(pip_mask, np.ones((5, 5), np.uint8))
    kenar = cv2.Canny(gri, R["CANNY_ALT"], R["CANNY_UST"])
    kenar[pip_mask > 0] = 0
    return float(np.mean(kenar[p:224 - p, p:224 - p] > 0))


def kose_ayikla(secilen):
    # Birincil: grup medyanına göre göreli alan; ikincil: resim kenarına mesafe (px).
    R = ESIKLER_RUTBE
    if len(secilen) <= 1:
        return secilen
    alanlar = np.array([cv2.contourArea(c) for c in secilen])
    med = float(np.median(alanlar))
    mx = float(alanlar.max())
    temiz = []
    for c, a in zip(secilen, alanlar):
        if a < R["KOSE_ALAN_ORAN"] * med:
            continue
        x, y, w, h = cv2.boundingRect(c)
        # DİKKAT: bu mesafe 224x224 RESİM KENARINA olan en kısa mesafedir (kart konturuna değil).
        resim_kenar_d = min(x, y, 224 - (x + w), 224 - (y + h))
        if len(secilen) >= 3 and resim_kenar_d < R["KOSE_KENAR_PX"] and a < R["KOSE_KENAR_ALAN_ORAN"] * mx:
            continue
        temiz.append(c)
    return temiz


def rutbe_tahmin(img224):
    # Döner: (tahmin, neden_veya_kaynak, detay_dict)
    R = ESIKLER_RUTBE
    _, adaylar = rutbe_adaylari_bul(img224)
    sec = ck.grup_sec(adaylar)
    kenar_yog = merkez_kenar_yogunlugu(img224, sec)

    # 1) Resim kartı mı? (3 bölgeli Canny kenar yoğunluğu)
    if kenar_yog >= R["RESIM_KENAR_UST"]:
        return "RESIM", "merkez kenar yogunlugu", dict(n=len(sec), kenar_yog=kenar_yog, med_alan=0.0, alan_cv=0.0)
    if kenar_yog >= R["RESIM_KENAR_ALT"]:
        return "rutbe emin degil", "resim/sayili belirsiz bolge", dict(n=len(sec), kenar_yog=kenar_yog, med_alan=0.0, alan_cv=0.0)

    # 2) Sayılı / As pip sayımı
    if not sec:
        return "rutbe emin degil", "aday yok", dict(n=0, kenar_yog=kenar_yog, med_alan=0.0, alan_cv=0.0)
    temiz = kose_ayikla(sec)
    if not temiz:
        return "rutbe emin degil", "kose sonrasi bos", dict(n=0, kenar_yog=kenar_yog, med_alan=0.0, alan_cv=0.0)

    alanlar = np.array([cv2.contourArea(c) for c in temiz])
    n = len(temiz)
    med_alan = float(np.median(alanlar))
    alan_cv = float(alanlar.std() / alanlar.mean()) if n >= 2 else 0.0
    det = dict(n=n, kenar_yog=kenar_yog, med_alan=med_alan, alan_cv=alan_cv)

    if n == 1:
        if med_alan >= R["AS_ALAN_MIN"]:
            return "A", "tek buyuk pip", det
        return "rutbe emin degil", "tek pip cok kucuk", det

    if 2 <= n <= 10:
        if med_alan < R["SAYILI_PIP_ALAN_MIN"]:
            return "rutbe emin degil", "pip alani kucuk (kose grubu)", det
        if alan_cv > R["SAYILI_ALAN_CV_MAX"]:
            return "rutbe emin degil", "grup alan cv yuksek", det
        return str(n), "pip sayimi", det

    return "rutbe emin degil", "n>10", det

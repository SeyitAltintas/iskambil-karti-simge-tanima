"""
İskambil Kartı Rütbe Tanıma (A, 2..10, RESIM) — Klasik Görüntü İşleme
=====================================================================
Takım modülünden (cekirdek.py) bağımsız karar verir; kendi dondurulmuş ESIKLER_RUTBE sözlüğü vardır.
"""
import numpy as np
import cv2
import cekirdek as ck

RANK_ETIKET = {
    "ace": "A", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "jack": "RESIM", "queen": "RESIM", "king": "RESIM",
}

ESIKLER_RUTBE = dict(
    MORFOLOJI="a_kapamasiz_3x3_ac",
    MERKEZ_PAY_PX=45, BILAT_D=5, BILAT_SIGMA=50, CANNY_ALT=60, CANNY_UST=150,
    RESIM_KENAR_ALT=0.04, RESIM_KENAR_UST=0.15,
    KOSE_ALAN_ORAN=0.55, KOSE_KENAR_PX=18, KOSE_KENAR_ALAN_ORAN=0.85,
    AS_ALAN_MIN=600, AS_MERKEZ_DIST=18, AS_ES_ORAN=0.55,
    SAYILI_PIP_ALAN_MIN=250, SAYILI_ALAN_CV_MAX=0.10,
)
ESIKLER_RUTBE_DONDURULDU = dict(ESIKLER_RUTBE)


def esik_rutbe_kontrol():
    ck.esik_kontrol()
    ck.kart_bulma_kontrol()
    assert ESIKLER_RUTBE == ESIKLER_RUTBE_DONDURULDU, "ESIKLER_RUTBE değiştirilmiş!"


def rutbe_adaylari_bul(img224):
    maske, sonuc = ck.adaylari_bul(img224, kapama=False)
    return maske, ck.aday_filtrele(sonuc)


def merkez_kenar_yogunlugu(img224, pip_konturlari):
    R = ESIKLER_RUTBE
    p = R["MERKEZ_PAY_PX"]
    pip_mask = np.zeros((224, 224), np.uint8)
    if pip_konturlari:
        pip_mask = cv2.dilate(cv2.drawContours(pip_mask, pip_konturlari, -1, 255, -1), np.ones((5, 5), np.uint8))
    gri = cv2.bilateralFilter(cv2.cvtColor(img224, cv2.COLOR_BGR2GRAY), R["BILAT_D"], R["BILAT_SIGMA"], R["BILAT_SIGMA"])
    kenar = cv2.Canny(gri, R["CANNY_ALT"], R["CANNY_UST"])
    kenar[pip_mask > 0] = 0
    return float(np.mean(kenar[p:224 - p, p:224 - p] > 0))


def kose_ayikla(secilen):
    R = ESIKLER_RUTBE
    if len(secilen) <= 1:
        return secilen
    alanlar = np.array([cv2.contourArea(c) for c in secilen])
    med, mx = float(np.median(alanlar)), float(alanlar.max())
    temiz = []
    for c, a in zip(secilen, alanlar):
        if a < R["KOSE_ALAN_ORAN"] * med:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if len(secilen) >= 3 and min(x, y, 224 - (x + w), 224 - (y + h)) < R["KOSE_KENAR_PX"] and a < R["KOSE_KENAR_ALAN_ORAN"] * mx:
            continue
        temiz.append(c)
    return temiz


def tek_merkez_as_bul(adaylar):
    """Kart merkezine yakın ve kendisiyle benzer boyutta başka pip olmayan tek büyük simgeyi (As) bulur."""
    R = ESIKLER_RUTBE
    if not adaylar:
        return None
    alanlar = [cv2.contourArea(c) for c in adaylar]
    i_max = int(np.argmax(alanlar))
    a_max = alanlar[i_max]
    if a_max < R["AS_ALAN_MIN"]:
        return None
    if sum(1 for a in alanlar if a >= R["AS_ES_ORAN"] * a_max) != 1:
        return None
    x, y, w, h = cv2.boundingRect(adaylar[i_max])
    dist = float(np.hypot((x + w / 2.0) - 112.0, (y + h / 2.0) - 112.0))
    return adaylar[i_max] if dist <= R["AS_MERKEZ_DIST"] else None


def rutbe_tahmin(img224):
    R = ESIKLER_RUTBE
    adaylar = rutbe_adaylari_bul(img224)[1]
    sec = ck.grup_sec(adaylar)
    as_c = tek_merkez_as_bul(adaylar)
    kenar_yog = merkez_kenar_yogunlugu(img224, [as_c] if as_c is not None else sec)
    det = dict(n=len(sec), kenar_yog=kenar_yog)

    if kenar_yog >= R["RESIM_KENAR_UST"]:
        return "RESIM", "merkez kenar yogunlugu", det
    if kenar_yog >= R["RESIM_KENAR_ALT"]:
        return "rutbe emin degil", "resim/sayili belirsiz bolge", det
    if as_c is not None:
        return "A", "merkez tek buyuk pip", dict(n=1, kenar_yog=kenar_yog)
    if not sec:
        return "rutbe emin degil", "aday yok", dict(n=0, kenar_yog=kenar_yog)

    temiz = kose_ayikla(sec)
    if not temiz:
        return "rutbe emin degil", "kose sonrasi bos", dict(n=0, kenar_yog=kenar_yog)

    alanlar = np.array([cv2.contourArea(c) for c in temiz])
    n, med_alan = len(temiz), float(np.median(alanlar))
    det = dict(n=n, kenar_yog=kenar_yog)

    if n == 1:
        return "rutbe emin degil", "tek pip merkezde degil", det
    if 2 <= n <= 10:
        if med_alan < R["SAYILI_PIP_ALAN_MIN"]:
            return "rutbe emin degil", "pip alani kucuk (kose grubu)", det
        if float(alanlar.std() / alanlar.mean()) > R["SAYILI_ALAN_CV_MAX"]:
            return "rutbe emin degil", "grup alan cv yuksek", det
        return str(n), "pip sayimi", det
    return "rutbe emin degil", "n>10", det


def tam_kart_tahmin(img224):
    """Önce rütbeyi tahmin eder; RESIM ise köşe simgelerinden, As ise merkez tek simgeden takım okur."""
    r_tah, r_ned, r_det = rutbe_tahmin(img224)
    if r_tah == "A":
        as_c = tek_merkez_as_bul(rutbe_adaylari_bul(img224)[1])
        t_tah, t_ned = ck.kart_tahmin(img224, as_konturu=as_c)
    else:
        t_tah, t_ned = ck.kart_tahmin(img224, resim_karti=(r_tah == "RESIM"))
    return t_tah, t_ned, r_tah, r_ned, r_det

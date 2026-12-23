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
    MERKEZ_PAY_PX=45, CANNY_ALT=60, CANNY_UST=150,
    RESIM_KENAR_ALT=0.06, RESIM_KENAR_UST=0.21,
    KOSE_ALAN_ORAN=0.55, KOSE_KENAR_PX=18, KOSE_KENAR_ALAN_ORAN=0.85,
    AS_ALAN_MIN=2000, SAYILI_PIP_ALAN_MIN=250, SAYILI_ALAN_CV_MAX=0.10,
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
    kenar = cv2.Canny(cv2.cvtColor(img224, cv2.COLOR_BGR2GRAY), R["CANNY_ALT"], R["CANNY_UST"])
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


def rutbe_tahmin(img224):
    R = ESIKLER_RUTBE
    sec = ck.grup_sec(rutbe_adaylari_bul(img224)[1])
    kenar_yog = merkez_kenar_yogunlugu(img224, sec)
    det = dict(n=len(sec), kenar_yog=kenar_yog)

    if kenar_yog >= R["RESIM_KENAR_UST"]:
        return "RESIM", "merkez kenar yogunlugu", det
    if kenar_yog >= R["RESIM_KENAR_ALT"]:
        return "rutbe emin degil", "resim/sayili belirsiz bolge", det
    if not sec:
        return "rutbe emin degil", "aday yok", dict(n=0, kenar_yog=kenar_yog)

    temiz = kose_ayikla(sec)
    if not temiz:
        return "rutbe emin degil", "kose sonrasi bos", dict(n=0, kenar_yog=kenar_yog)

    alanlar = np.array([cv2.contourArea(c) for c in temiz])
    n, med_alan = len(temiz), float(np.median(alanlar))
    det = dict(n=n, kenar_yog=kenar_yog)

    if n == 1:
        return ("A", "tek buyuk pip", det) if med_alan >= R["AS_ALAN_MIN"] else ("rutbe emin degil", "tek pip cok kucuk", det)
    if 2 <= n <= 10:
        if med_alan < R["SAYILI_PIP_ALAN_MIN"]:
            return "rutbe emin degil", "pip alani kucuk (kose grubu)", det
        if float(alanlar.std() / alanlar.mean()) > R["SAYILI_ALAN_CV_MAX"]:
            return "rutbe emin degil", "grup alan cv yuksek", det
        return str(n), "pip sayimi", det
    return "rutbe emin degil", "n>10", det


def tam_kart_tahmin(img224):
    """Önce rütbeyi tahmin eder; resim kartı (RESIM) ise takımı merkez dışı köşe simgelerinden okur."""
    r_tah, r_ned, r_det = rutbe_tahmin(img224)
    t_tah, t_ned = ck.kart_tahmin(img224, resim_karti=(r_tah == "RESIM"))
    return t_tah, t_ned, r_tah, r_ned, r_det

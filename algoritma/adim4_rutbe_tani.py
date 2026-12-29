"""
ADIM 4 — Rütbe Tanıma (A, 2..10, RESIM) ve Tam Kart Kararı
==========================================================
Akış sırası: rutbe_adaylari_bul -> merkez_kenar_yogunlugu / tek_merkez_as_bul / kose_ayikla
             -> rutbe_tahmin -> tam_kart_tahmin (rütbe + takım birleşimi)
"""
import numpy as np
import cv2
from algoritma.adim0_ayarlar import esik_kontrol, kart_bulma_kontrol
from algoritma.adim2_simge_bul import adaylari_bul, aday_filtrele, grup_sec
from algoritma.adim3_takim_tani import kart_tahmin

RANK_ETIKET = {
    "ace": "A", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "jack": "RESIM", "queen": "RESIM", "king": "RESIM",
}

ESIKLER_RUTBE = dict(
    MORFOLOJI="a_kapamasiz_3x3_ac",
    # Merkez Canny kenar yoğunluğu (RESIM / belirsiz / sayılı-As ayrımı)
    MERKEZ_PAY_PX=45, BILAT_D=5, BILAT_SIGMA=50, CANNY_ALT=60, CANNY_UST=150,
    RESIM_KENAR_ALT=0.04, RESIM_KENAR_UST=0.15,
    # Köşe simgesi ayıklama
    KOSE_ALAN_ORAN=0.55, KOSE_KENAR_PX=18, KOSE_KENAR_ALAN_ORAN=0.85,
    # As (merkez benzersiz tek pip) ve sayılı pip sayımı
    AS_ALAN_MIN=600, AS_MERKEZ_DIST=18, AS_ES_ORAN=0.55,
    SAYILI_PIP_ALAN_MIN=250, SAYILI_ALAN_CV_MAX=0.10,
)
ESIKLER_RUTBE_DONDURULDU = dict(ESIKLER_RUTBE)


def esik_rutbe_kontrol():
    """Tüm donmuş eşik sözlüklerinin değişmediğini doğrular."""
    esik_kontrol()
    kart_bulma_kontrol()
    assert ESIKLER_RUTBE == ESIKLER_RUTBE_DONDURULDU, "ESIKLER_RUTBE değiştirilmiş!"


def rutbe_adaylari_bul(img224):
    """Kapamasız 3x3 açma ile rütbe sayımı için aday simge konturlarını çıkarır."""
    maske, ham_konturlar = adaylari_bul(img224, kapama=False)
    return maske, aday_filtrele(ham_konturlar)


def merkez_kenar_yogunlugu(img224, pip_konturlari):
    """Pip'leri maskeledikten sonra kart merkezindeki Bilateral+Canny kenar yoğunluğunu ölçer."""
    ayar = ESIKLER_RUTBE
    pay = ayar["MERKEZ_PAY_PX"]

    # Simgelerin üstünü boyayıp kapat
    pip_maske = np.zeros((224, 224), np.uint8)
    if pip_konturlari:
        cv2.drawContours(pip_maske, pip_konturlari, -1, 255, -1)
        pip_maske = cv2.dilate(pip_maske, np.ones((5, 5), np.uint8))

    # Kağıt pürüzünü yumuşat, figür çizgisini koru
    gri = cv2.cvtColor(img224, cv2.COLOR_BGR2GRAY)
    yumusak = cv2.bilateralFilter(gri, ayar["BILAT_D"], ayar["BILAT_SIGMA"], ayar["BILAT_SIGMA"])
    kenar = cv2.Canny(yumusak, ayar["CANNY_ALT"], ayar["CANNY_UST"])
    # Simgeleri sil, yoksa Kupa 10'u resim sanar
    kenar[pip_maske > 0] = 0
    # Ortada kalan çizgi oranı (çoksa J/Q/K resim kartı)
    return float(np.mean(kenar[pay:224 - pay, pay:224 - pay] > 0))


def kose_ayikla(secilen):
    """Seçilen gruptaki küçük ve kenara yapışık köşe simgelerini ayıklar."""
    ayar = ESIKLER_RUTBE
    if len(secilen) <= 1:
        return secilen

    alanlar = np.array([cv2.contourArea(c) for c in secilen])
    medyan_alan = float(np.median(alanlar))
    en_buyuk_alan = float(alanlar.max())

    temiz = []
    for kontur, alan in zip(secilen, alanlar):
        # Çok küçük köşe simgesini at
        if alan < ayar["KOSE_ALAN_ORAN"] * medyan_alan:
            continue
        # Kenara yakın küçük simgeyi at
        x, y, w, h = cv2.boundingRect(kontur)
        kenara_mesafe = min(x, y, 224 - (x + w), 224 - (y + h))
        kose_simgesi_mi = (
            len(secilen) >= 3
            and kenara_mesafe < ayar["KOSE_KENAR_PX"]
            and alan < ayar["KOSE_KENAR_ALAN_ORAN"] * en_buyuk_alan
        )
        if kose_simgesi_mi:
            continue
        temiz.append(kontur)
    return temiz


def tek_merkez_as_bul(adaylar):
    """Kart merkezine yakın ve kendisiyle benzer boyutta başka pip olmayan tek büyük simgeyi (As) bulur."""
    ayar = ESIKLER_RUTBE
    if not adaylar:
        return None

    alanlar = [cv2.contourArea(c) for c in adaylar]
    en_buyuk_idx = int(np.argmax(alanlar))
    en_buyuk_alan = alanlar[en_buyuk_idx]
    if en_buyuk_alan < ayar["AS_ALAN_MIN"]:
        return None

    # 3, 5, 7, 9'u ele: aynı boyda sadece 1 büyük simge olmalı
    benzer_buyuk_sayisi = sum(1 for a in alanlar if a >= ayar["AS_ES_ORAN"] * en_buyuk_alan)
    if benzer_buyuk_sayisi != 1:
        return None

    # 224x224'ün tam ortasına (112, 112) yakınsa As'tır
    x, y, w, h = cv2.boundingRect(adaylar[en_buyuk_idx])
    merkeze_mesafe = float(np.hypot((x + w / 2.0) - 112.0, (y + h / 2.0) - 112.0))
    return adaylar[en_buyuk_idx] if merkeze_mesafe <= ayar["AS_MERKEZ_DIST"] else None


def rutbe_tahmin(img224):
    """224x224 karttan rütbe tahmini ('A', '2'..'10', 'RESIM' veya 'rutbe emin degil') döndürür."""
    ayar = ESIKLER_RUTBE
    adaylar = rutbe_adaylari_bul(img224)[1]
    secilen = grup_sec(adaylar)
    as_konturu = tek_merkez_as_bul(adaylar)

    maske_konturlari = [as_konturu] if as_konturu is not None else secilen
    kenar_yog = merkez_kenar_yogunlugu(img224, maske_konturlari)
    detay = dict(n=len(secilen), kenar_yog=kenar_yog, as_konturu=as_konturu)

    # Sıra: 1) Resim mi? 2) Belirsiz mi? 3) As mı? 4) Sayılı (2..10)
    if kenar_yog >= ayar["RESIM_KENAR_UST"]:
        return "RESIM", "merkez kenar yogunlugu", detay
    if kenar_yog >= ayar["RESIM_KENAR_ALT"]:
        return "rutbe emin degil", "resim/sayili belirsiz bolge", detay
    if as_konturu is not None:
        return "A", "merkez tek buyuk pip", dict(n=1, kenar_yog=kenar_yog, as_konturu=as_konturu)
    if not secilen:
        return "rutbe emin degil", "aday yok", dict(n=0, kenar_yog=kenar_yog, as_konturu=None)

    temiz = kose_ayikla(secilen)
    if not temiz:
        return "rutbe emin degil", "kose sonrasi bos", dict(n=0, kenar_yog=kenar_yog, as_konturu=None)

    alanlar = np.array([cv2.contourArea(c) for c in temiz])
    n_pip = len(temiz)
    medyan_alan = float(np.median(alanlar))
    detay = dict(n=n_pip, kenar_yog=kenar_yog, as_konturu=None)

    if n_pip == 1:
        return "rutbe emin degil", "tek pip merkezde degil", detay
    if 2 <= n_pip <= 10:
        if medyan_alan < ayar["SAYILI_PIP_ALAN_MIN"]:
            return "rutbe emin degil", "pip alani kucuk (kose grubu)", detay
        if float(alanlar.std() / alanlar.mean()) > ayar["SAYILI_ALAN_CV_MAX"]:
            return "rutbe emin degil", "grup alan cv yuksek", detay
        return str(n_pip), "pip sayimi", detay
    return "rutbe emin degil", "n>10", detay


def tam_kart_tahmin(img224):
    """Önce rütbeyi tahmin eder; RESIM ise köşe simgelerinden, As ise merkez simgeden takım okur."""
    # Önce rütbeyi bul, sonra çıkan türe göre takıma ipucu ver
    r_tah, r_ned, r_det = rutbe_tahmin(img224)
    if r_tah == "A":
        # As ise direkt ortadaki simgeden takım oku
        t_tah, t_ned = kart_tahmin(img224, as_konturu=r_det["as_konturu"])
    else:
        # Resim ise köşeye bak, sayılıysa normal bak
        t_tah, t_ned = kart_tahmin(img224, resim_karti=(r_tah == "RESIM"))
    return t_tah, t_ned, r_tah, r_ned, r_det

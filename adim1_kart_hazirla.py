"""
ADIM 1 — Fotoğrafı Oku, Kartı Bul ve 224x224'e Düzleştir
========================================================
Akış sırası: oku -> hazirla_224 -> (kart_kontur_bul / kart_kontur_bul_kenar)
             -> dort_kose_bul -> koseleri_sirala -> warpPerspective
"""
import numpy as np
import cv2
from adim0_ayarlar import KART_BULMA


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


def _en_buyuk_kontur(maske, min_alan_oran, max_alan_oran):
    """Maskedeki alan aralığına uyan en büyük dış konturu döndürür."""
    yukseklik, genislik = maske.shape[:2]
    toplam_alan = yukseklik * genislik
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    adaylar = [c for c in konturlar if min_alan_oran * toplam_alan <= cv2.contourArea(c) <= max_alan_oran * toplam_alan]
    return max(adaylar, key=cv2.contourArea) if adaylar else None


def kart_kontur_bul(kucuk, min_alan_oran, max_alan_oran, kapama_boyut, acma_boyut):
    """Beyazlık skoru (V - 2*S) ve Otsu eşikleme ile kartın dış konturunu bulur."""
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
    return _en_buyuk_kontur(ikili, min_alan_oran, max_alan_oran)


def kart_kontur_bul_kenar(kucuk, min_alan_oran, max_alan_oran):
    """Açık renkli zeminde Otsu başarısız olduğunda Canny kenar + kapama ile kart sınırını bulur."""
    ayar = KART_BULMA
    gri = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    kenar = cv2.Canny(gri, ayar["KENAR_CANNY_ALT"], ayar["KENAR_CANNY_UST"])
    kenar = cv2.morphologyEx(kenar, cv2.MORPH_CLOSE, np.ones((ayar["KENAR_KAPAMA"], ayar["KENAR_KAPAMA"]), np.uint8))
    kenar = cv2.dilate(kenar, np.ones((3, 3), np.uint8))
    return _en_buyuk_kontur(kenar, min_alan_oran, max_alan_oran)


def koseleri_sirala(noktalar):
    """4 köşe noktasını [sol-üst, sağ-üst, sağ-alt, sol-alt] ve dikey hizada sıralar."""
    pts = np.array(noktalar, dtype=np.float32).reshape(4, 2)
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
    # Kart yan yatmışsa 90° dikey çevir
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


def _duzlestir_224(img, kontur):
    """Bulunan kart konturunun 4 köşesini warpPerspective ile 224x224 düz kareye gerdirir."""
    hedef = np.array([[0, 0], [223, 0], [223, 223], [0, 223]], dtype=np.float32)
    matris = cv2.getPerspectiveTransform(dort_kose_bul(kontur), hedef)
    return cv2.warpPerspective(img, matris, (224, 224))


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
    kesilmis = _duzlestir_224(kucuk, kontur)

    if ayar["IKI_GECIS"] and kenar_ahsap_orani(kesilmis) > ayar["IKI_GECIS_AHSAP_ESIK"]:
        kontur_2 = kart_kontur_bul(kesilmis, ayar["ALAN_MIN_ORAN_2"], ayar["ALAN_MAX_ORAN_2"], ayar["MORF_KAPAMA_2"], ayar["MORF_ACMA_2"])
        if kontur_2 is not None:
            kesilmis = _duzlestir_224(kesilmis, kontur_2)
            mod = "Otomatik kesildi (Otsu, 2. geçiş)"
    return kesilmis, mod


def karti_kes_224(img):
    """Telefon fotoğrafından kartı bulur ve perspektif dönüşümüyle 224x224'e düzleştirir."""
    return hazirla_224(img, zorla_kes=True)[0]

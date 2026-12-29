"""
ADIM 2 — Karttaki Simgeleri Bul, Çöpleri Ele ve Ana Grubu Seç
=============================================================
Akış sırası: adaylari_bul -> aday_filtrele -> (merkez_disi / yan_serit) -> grup_sec
"""
import numpy as np
import cv2
from adim0_ayarlar import ESIKLER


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

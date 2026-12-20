"""
AŞAMA g2 — FAZ 2, ADIM 1: YALNIZCA GELİŞTİRME (seed=31, 520 kart) + AYAR köşe histogramı.
DOĞRULAMA-B, valid, TEST ve f_deg'e BU ADIMDA HİÇ BAKILMAZ.
cekirdek.py, ESIKLER ve KART_BULMA değiştirilmez.
"""
import os, glob, json, random
from collections import Counter
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cekirdek as ck

ck.esik_kontrol()
ck.kart_bulma_kontrol()

PROJE = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(PROJE, "ciktilar")
RANK_SAYI = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
TUM_RANKLAR = ["ace", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "jack", "queen", "king"]

# 1) Kaggle train listesi ve çakışmayan AYAR / DOĞRULAMA-B / GELİŞTİRME (seed=31) kümeleri
train = []
for kl in sorted(os.listdir(os.path.join(PROJE, "archive", "train"))):
    if "joker" in kl:
        continue
    w = kl.split()
    for y in sorted(glob.glob(os.path.join(PROJE, "archive", "train", kl, "*.jpg"))):
        train.append((y, w[-1], w[0]))

random.seed(11)
AYAR = sum([random.sample([k for k in train if k[1] == t], 120) for t in ck.TAKIMLAR], [])
ay_set = {k[0] for k in AYAR}
rb = random.Random(21)
DOGB = sum([rb.sample([k for k in train if k[1] == t and k[0] not in ay_set], 100) for t in ck.TAKIMLAR], [])
yasak = ay_set | {k[0] for k in DOGB}

rg = random.Random(31)
GEL = []
for rk in TUM_RANKLAR:
    havuz = [k for k in train if k[2] == rk and k[0] not in yasak]
    GEL += rg.sample(havuz, 40)

gel_set = {k[0] for k in GEL}
assert not (gel_set & ay_set) and not (gel_set & {k[0] for k in DOGB})
print(f"GELİŞTİRME (seed=31): {len(GEL)} kart (13 rütbe x 40). Çakışma AYAR: 0, DOĞRULAMA-B: 0.")


# 2) Rütbe için 3 morfoloji seçeneğiyle aday bulma (ESIKLER'in HSV maskesi aynı, sadece morfoloji değişir)
def rutbe_adaylari(img, morf="b_3x3_ac_kapa"):
    E = ck.ESIKLER
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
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
    elif morf == "c_eski_5x5_kapa":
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


# =====================================================================
# (Düzeltme 4) 3 morfoloji seçeneğinin GELİŞTİRME sayılı kartlarda (n=360) karşılaştırması
# =====================================================================
gel_sayili = [k for k in GEL if k[2] in RANK_SAYI]
print(f"\n=== 3 MORFOLOJİ KARŞILAŞTIRMASI (GELİŞTİRME sayılı kartlar, N={len(gel_sayili)}) ===")
morf_sonuc = {}
for m_ad in ("a_kapamasiz_3x3_ac", "b_3x3_ac_kapa", "c_eski_5x5_kapa"):
    es = neg = poz = yok = 0
    for yol, takim, rank in gel_sayili:
        _, ad = rutbe_adaylari(ck.oku(yol), m_ad)
        sec = ck.grup_sec(ad)
        if not sec:
            yok += 1
            continue
        d = len(sec) - RANK_SAYI[rank]
        if d == 0: es += 1
        elif d < 0: neg += 1
        else: poz += 1
    var = len(gel_sayili) - yok
    morf_sonuc[m_ad] = dict(N=len(gel_sayili), aday_var=var, aday_yok=yok, d_0=es, d_neg=neg, d_poz=poz,
                            oran_tum=es / len(gel_sayili), oran_var=es / max(var, 1))
    print(f"  {m_ad:22s} | aday_var={var:3d}/{len(gel_sayili)} (yok={yok:2d}) | "
          f"d=0: {es:3d} (tümünde %{100*es/len(gel_sayili):5.2f}, adaylıda %{100*es/var:5.2f}) | d<0: {neg:3d} | d>0: {poz:3d}")

secilen_morf = max(morf_sonuc, key=lambda k: morf_sonuc[k]["oran_tum"])
print(f"  -> Seçilen morfoloji (GELİŞTİRME d=0 en yüksek): {secilen_morf}")


# =====================================================================
# (Düzeltme 2) Köşe ayıklama: AYAR'da köşe vs merkez histogramı + GELİŞTİRME'de eşik seçimi
# =====================================================================
def kose_ozellikleri(liste, morf):
    kose_r, merk_r, kose_k, merk_k = [], [], [], []
    for yol, takim, rank in liste:
        if rank not in RANK_SAYI:
            continue
        _, ad = rutbe_adaylari(ck.oku(yol), morf)
        if len(ad) < 2:
            continue
        alanlar = [cv2.contourArea(c) for c in ad]
        ref = max(alanlar)
        for c, a in zip(ad, alanlar):
            x, y, w, h = cv2.boundingRect(c)
            cx, cy = x + w / 2.0, y + h / 2.0
            kenar_d = min(x, y, 224 - (x + w), 224 - (y + h))
            kosede = (cx < 38 and cy < 85) or (cx > 186 and cy > 139) or (cx > 186 and cy < 85) or (cx < 38 and cy > 139)
            if kosede:
                kose_r.append(a / ref); kose_k.append(kenar_d)
            else:
                merk_r.append(a / ref); merk_k.append(kenar_d)
    return np.array(kose_r), np.array(merk_r), np.array(kose_k), np.array(merk_k)


ak_r, am_r, ak_k, am_k = kose_ozellikleri(AYAR, secilen_morf)
plt.figure(figsize=(13, 4.4))
plt.subplot(1, 2, 1)
plt.hist(am_r, bins=25, range=(0, 1), alpha=0.55, color="tab:blue", label=f"merkez adayları (n={len(am_r)})")
plt.hist(ak_r, bins=25, range=(0, 1), alpha=0.55, color="tab:red", label=f"köşe adayları (n={len(ak_r)})")
plt.xlabel("göreli alan = blob alanı / karttaki en büyük aday alanı"); plt.ylabel("adet")
plt.title(f"AYAR: göreli alan ayrışması ({secilen_morf})"); plt.legend(fontsize=8)
plt.subplot(1, 2, 2)
plt.hist(am_k, bins=25, range=(0, 100), alpha=0.55, color="tab:blue", label="merkez adayları")
plt.hist(ak_k, bins=25, range=(0, 100), alpha=0.55, color="tab:red", label="köşe adayları")
plt.xlabel("en yakın kart kenarına mesafe (px)"); plt.ylabel("adet")
plt.title("AYAR: kenara mesafe (ikincil ipucu)"); plt.legend(fontsize=8)
plt.suptitle("Faz 2 (GELİŞTİRME): Köşe vs Merkez ayrışma histogramı (AYAR)")
plt.savefig(os.path.join(CIKTI, "g2_f2_kose_ayrisma_ayar.png"), dpi=110, bbox_inches="tight")
plt.close()

# GELİŞTİRME üzerinde köşe ayıklama eşik taraması (göreli alan birincil, kenar mesafesi ikincil)
gk_r, gm_r, gk_k, gm_k = kose_ozellikleri(GEL, secilen_morf)
en_r = max((((gk_r < th).mean() + (gm_r >= th).mean()) / 2, th) for th in np.linspace(0.25, 0.75, 51))
en_k = max((((gk_k < th).mean() + (gm_k >= th).mean()) / 2, th) for th in range(8, 36))
print(f"\n=== KÖŞE AYIKLAMA (AYAR histogramı + GELİŞTİRME eşik taraması) ===")
print(f"  AYAR medyan -> köşe göreli alan: {np.median(ak_r):.3f}, merkez: {np.median(am_r):.3f} | kenar px: köşe {np.median(ak_k):.1f}, merkez {np.median(am_k):.1f}")
print(f"  GELİŞTİRME en iyi tek eşik -> göreli alan < {en_r[1]:.2f} (dengeli doğruluk {en_r[0]:.3f}) | kenar < {en_k[1]} px (dengeli doğruluk {en_k[0]:.3f})")

# GELİŞTİRME'de farklı göreli alan + ikincil kenar eşiklerinin sayılı kart d=0 oranına etkisi
print("\n  GELİŞTİRME sayılı kartlarda (N=360) köşe ayıklama sonrası d=0 oranı:")
kose_tarama = []
for r_esik in (0.0, 0.35, 0.45, 0.50, 0.55):
    for k_px in (0, 14, 18):
        es = neg = poz = yok = 0
        for yol, takim, rank in gel_sayili:
            _, ad = rutbe_adaylari(ck.oku(yol), secilen_morf)
            if not ad:
                yok += 1; continue
            ref = max(cv2.contourArea(c) for c in ad)
            temiz = []
            for c in ad:
                a = cv2.contourArea(c)
                x, y, w, h = cv2.boundingRect(c)
                kenar_d = min(x, y, 224 - (x + w), 224 - (y + h))
                # Birincil: göreli alan küçükse at. İkincil: kenara çok yakınsa biraz daha sıkı alan iste
                if a / ref < r_esik:
                    continue
                if k_px > 0 and kenar_d < k_px and a / ref < 0.75:
                    continue
                temiz.append(c)
            sec = ck.grup_sec(temiz)
            if not sec:
                yok += 1; continue
            d = len(sec) - RANK_SAYI[rank]
            if d == 0: es += 1
            elif d < 0: neg += 1
            else: poz += 1
        kose_tarama.append(dict(r_esik=r_esik, k_px=k_px, d_0=es, d_neg=neg, d_poz=poz, yok=yok, oran=es / len(gel_sayili)))
        print(f"    alan<{r_esik:.2f}, kenar<{k_px:2d}px -> d=0: {es:3d}/360 (%{100*es/360:5.2f}) | d<0: {neg:3d} | d>0: {poz:2d} | yok: {yok:2d}")


# =====================================================================
# Resim kartı (J/Q/K) vs Sayılı+As: merkez bölgede kalan mürekkep ve kenar yoğunluğu (GELİŞTİRME)
# =====================================================================
def merkez_ozellik(img, morf):
    maske, ad = rutbe_adaylari(img, morf)
    sec = ck.grup_sec(ad)
    # Pip bloblarını maskeden çıkar
    kalan = maske.copy()
    if sec:
        cv2.drawContours(kalan, sec, -1, 0, -1)
    # Merkez bölge: her kenardan %20 içeride (45..179)
    m_kalan = kalan[45:179, 45:179]
    murekkep = float(np.mean(m_kalan > 0))
    # Gri görüntüde merkez kenar yoğunluğu (pip maskesi çıkarılmış)
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pip_mask = np.zeros((224, 224), np.uint8)
    if sec:
        cv2.drawContours(pip_mask, sec, -1, 255, -1)
        pip_mask = cv2.dilate(pip_mask, np.ones((5, 5), np.uint8))
    kenar = cv2.Canny(gri, 60, 150)
    kenar[pip_mask > 0] = 0
    kenar_yog = float(np.mean(kenar[45:179, 45:179] > 0))
    # Merkezde kalan kontur sayısı (küçük gürültüler hariç alan >= 15)
    kt, _ = cv2.findContours(m_kalan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    k_say = sum(1 for c in kt if cv2.contourArea(c) >= 15)
    return murekkep, kenar_yog, k_say


res_m, say_m, res_k, say_k, res_c, say_c = [], [], [], [], [], []
for yol, takim, rank in GEL:
    mu, ke, ks = merkez_ozellik(ck.oku(yol), secilen_morf)
    if rank in ck.RESIM_KARTLARI:
        res_m.append(mu); res_k.append(ke); res_c.append(ks)
    else:
        say_m.append(mu); say_k.append(ke); say_c.append(ks)

res_m, say_m = np.array(res_m), np.array(say_m)
res_k, say_k = np.array(res_k), np.array(say_k)
res_c, say_c = np.array(res_c), np.array(say_c)

en_mu = max((((res_m >= th).mean() + (say_m < th).mean()) / 2, th) for th in np.linspace(0.02, 0.40, 77))
en_ke = max((((res_k >= th).mean() + (say_k < th).mean()) / 2, th) for th in np.linspace(0.02, 0.30, 57))
en_ks = max((((res_c >= th).mean() + (say_c < th).mean()) / 2, th) for th in range(1, 25))
print(f"\n=== RESİM KARTI (n={len(res_m)}) vs SAYILI+AS (n={len(say_m)}) — GELİŞTİRME ===")
print(f"  merkez kalan mürekkep: en iyi eşik >= {en_mu[1]:.3f} -> dengeli doğruluk {en_mu[0]:.3f}")
print(f"  merkez kenar yoğunluğu: en iyi eşik >= {en_ke[1]:.3f} -> dengeli doğruluk {en_ke[0]:.3f}")
print(f"  merkez kalan kontur:    en iyi eşik >= {en_ks[1]:2d}    -> dengeli doğruluk {en_ks[0]:.3f}")

plt.figure(figsize=(15, 4.2))
for i, (ad, r_v, s_v, th, bal) in enumerate([
    ("Merkez kalan mürekkep oranı", res_m, say_m, en_mu[1], en_mu[0]),
    ("Merkez kenar yoğunluğu (Canny)", res_k, say_k, en_ke[1], en_ke[0]),
    ("Merkez kalan kontur sayısı", res_c, say_c, en_ks[1], en_ks[0]),
]):
    plt.subplot(1, 3, i + 1)
    plt.hist(s_v, bins=25, alpha=0.55, color="tab:blue", label=f"sayılı+as (n={len(s_v)})")
    plt.hist(r_v, bins=25, alpha=0.55, color="tab:red", label=f"RESİM J/Q/K (n={len(r_v)})")
    plt.axvline(th, color="k", ls="--", lw=1.2, label=f"eşik={th:.3f} (bal={bal:.3f})")
    plt.title(ad, fontsize=9); plt.legend(fontsize=7)
plt.suptitle("Faz 2 (GELİŞTİRME, seed=31): RESİM kartı vs SAYILI+AS ayrışması")
plt.savefig(os.path.join(CIKTI, "g2_f2_resim_hist.png"), dpi=110, bbox_inches="tight")
plt.close()

out = dict(
    gelistirme_n=len(GEL),
    morfoloji=morf_sonuc,
    secilen_morf=secilen_morf,
    kose_ayar=dict(kose_alan_med=float(np.median(ak_r)), merk_alan_med=float(np.median(am_r)),
                   kose_kenar_med=float(np.median(ak_k)), merk_kenar_med=float(np.median(am_k))),
    kose_tarama_gel=kose_tarama,
    resim_gel=dict(murekkep=[float(en_mu[0]), float(en_mu[1])],
                   kenar=[float(en_ke[0]), float(en_ke[1])],
                   kontur=[float(en_ks[0]), int(en_ks[1])]),
)
json.dump(out, open(os.path.join(CIKTI, "g2_f2_gelistirme.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nKaydedildi: ciktilar/g2_f2_gelistirme.json, g2_f2_kose_ayrisma_ayar.png, g2_f2_resim_hist.png")

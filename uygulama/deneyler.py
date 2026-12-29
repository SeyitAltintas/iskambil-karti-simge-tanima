"""
İskambil Kartı Simge ve Rütbe Tanıma — Toplu Deneyler ve Değerlendirme
======================================================================
Çalıştırma:
    python uygulama/deneyler.py
    (veya: python baslat.py --test)
"""
import os
import sys
import glob
import re
import pickle

PROJE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJE not in sys.path:
    sys.path.insert(0, PROJE)

import numpy as np
import algoritma as alg

VERI = os.path.join(PROJE, "archive")
CIKTI = os.path.join(PROJE, "ciktilar")
GRUPLAR = ("sayili", "as", "resim")
HARF_TAKIM = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
KOD_RANK = {
    "A": "ace", "J": "jack", "Q": "queen", "K": "king", "0": "ten",
    **{str(i): ad for i, ad in zip(range(2, 10), ["two", "three", "four", "five", "six", "seven", "eight", "nine"])},
}


def kaggle_listele(bolum):
    return [
        (yol, kl.split()[-1], kl.split()[0])
        for kl in sorted(os.listdir(os.path.join(VERI, bolum))) if "joker" not in kl
        for yol in sorted(glob.glob(os.path.join(VERI, bolum, kl, "*.jpg")))
    ]


def kayit_hesapla(liste, kes=False):
    kayitlar = []
    for yol, takim, rank in liste:
        img = alg.karti_kes_224(alg.oku(yol)) if kes else alg.oku(yol)
        if img is not None:
            t_tah, _, r_tah, _, _ = alg.tam_kart_tahmin(img)
        else:
            t_tah, r_tah = "emin degil", "rutbe emin degil"
        kayitlar.append((takim, alg.rank_grubu(rank), alg.RANK_ETIKET[rank], t_tah, r_tah))
    return np.array(kayitlar, dtype=object)


def onbellekli_hesapla(dosya, env_ad, liste, kes=False):
    yol = os.path.join(CIKTI, dosya)
    if os.path.exists(yol):
        with open(yol, "rb") as f:
            return pickle.load(f)
    if os.environ.get(env_ad) == "1":
        sonuc = kayit_hesapla(liste, kes=kes)
        with open(yol, "wb") as f:
            pickle.dump(sonuc, f)
        return sonuc
    return None


def rapor_yaz(kayitlar, ad):
    gt, grp, gr, pt, pr = kayitlar.T
    N = len(gt)
    p = lambda k, n: "-" if n == 0 else f"{100 * k / n:5.2f}% ({k}/{n})"
    tk, rk = (pt != "emin degil"), (pr != "rutbe emin degil")
    td, rd = tk & (pt == gt), rk & (pr == gr)
    ik, idog, kismi = (tk & rk), (tk & rk & td & rd), ((td & ~rk) | (~tk & rd))

    print(f"\n===== {ad} (N={N}) =====")
    for baslik, k_m, d_m in (("TAKIM", tk, td), ("RÜTBE", rk, rd)):
        print(f"  {baslik:8s} GENEL  | kapsama {p(int(k_m.sum()), N)} | doğruluk {p(int(d_m.sum()), int(k_m.sum()))} | uçtan uca {p(int(d_m.sum()), N)}")
        for g in GRUPLAR:
            m = grp == g
            print(f"    {baslik.lower():6s} {g:6s} | kapsama {p(int((k_m & m).sum()), int(m.sum()))} | doğruluk {p(int((d_m & m).sum()), int((k_m & m).sum()))} | uçtan uca {p(int((d_m & m).sum()), int(m.sum()))}")
    print(f"  TAM KART GENEL  | (i)kap {p(int(ik.sum()), N)} | (i)doğ {p(int(idog.sum()), int(ik.sum()))} | (ii)kısmi {p(int(kismi.sum()), N)} | (iii)uç {p(int(idog.sum()), N)}")


def main():
    alg.esik_rutbe_kontrol()
    os.makedirs(CIKTI, exist_ok=True)

    train, valid, test = kaggle_listele("train"), kaggle_listele("valid"), kaggle_listele("test")
    print(f"Kaggle -> train: {len(train)}, valid: {len(valid)}, test: {len(test)}")

    f_gel, f_deg = [], []
    for ad in sorted(os.listdir(os.path.join(PROJE, "playing-cards-master", "img"))):
        m = re.match(r"cards-\[([A-Z0-9]+)\]-(\d+)\.(jpg|jpeg|png)$", ad, re.I)
        if m and not m.group(1).startswith("W"):
            kayit = (os.path.join(PROJE, "playing-cards-master", "img", ad), HARF_TAKIM[m.group(1)[0]], KOD_RANK[m.group(1)[1:]])
            (f_gel if m.group(2) == "001" else f_deg).append(kayit)
    print(f"playing-cards-master -> GELİŞTİRME: {len(f_gel)}, DEĞERLENDİRME: {len(f_deg)}")

    rapor_yaz(kayit_hesapla(valid), "Kaggle VALID")
    rt = onbellekli_hesapla("test_tam_kayitlari.pkl", "TEST_CALISTIR", test)
    if rt is not None:
        rapor_yaz(rt, "Kaggle TEST (donuk eşikler)")

    rf_deg = onbellekli_hesapla("f_deg_tam_kayitlari.pkl", "F_DEG_CALISTIR", f_deg, kes=True)
    if rf_deg is not None:
        rapor_yaz(rf_deg, "Bağımsız DEĞERLENDİRME (156 telefon fotoğrafı)")

    kendi_klasor = r"C:\Users\seyit\Desktop\kendi_kartlarim"
    if os.path.isdir(kendi_klasor):
        kendi = [
            (ad, t, *alg.tam_kart_tahmin(alg.hazirla_224(alg.oku(os.path.join(kendi_klasor, t, ad)))[0])[:4])
            for t in alg.TAKIMLAR if os.path.isdir(os.path.join(kendi_klasor, t))
            for ad in sorted(os.listdir(os.path.join(kendi_klasor, t))) if ad.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        print(f"\n===== KENDİ KARTLARIM (n={len(kendi)}, gözlem amaçlı) ===== takım doğru: {sum(x[1] == x[2] for x in kendi)}/{len(kendi)}")
        for ad, g, tt, tk, rt_t, rn in kendi:
            print(f"  {ad:18s} gerçek={g:8s} -> takım={tt:10s} ({tk}) | rütbe={rt_t:16s} ({rn})")


if __name__ == "__main__":
    main()

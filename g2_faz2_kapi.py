"""
AŞAMA g2 — FAZ 2, ADIM 2: GELİŞTİRME diyagnostiği + mekanizma kontrolü (-001) + DOĞRULAMA-B ve valid KAPISI.
TEST ve playing-cards-master DEĞERLENDİRME (-002..-005) kümelerine DOKUNMAZ!
"""
import os, glob, json, random, re
from collections import Counter
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cekirdek as ck
import rutbe as rb

rb.esik_rutbe_kontrol()
PROJE = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(PROJE, "ciktilar")
SINIFLAR = rb.RUTBE_SINIFLARI
SAYILI_S = [str(i) for i in range(2, 11)]

print("================ ESIKLER_RUTBE (DONDURULDU) ================")
for k, v in rb.ESIKLER_RUTBE.items():
    print(f"  {k:22s} = {v}")


def kaggle_listele(bolum):
    out = []
    for kl in sorted(os.listdir(os.path.join(PROJE, "archive", bolum))):
        if "joker" in kl:
            continue
        w = kl.split()
        for y in sorted(glob.glob(os.path.join(PROJE, "archive", bolum, kl, "*.jpg"))):
            out.append((y, w[-1], w[0]))
    return out


train = kaggle_listele("train")
valid = kaggle_listele("valid")

random.seed(11)
AYAR = sum([random.sample([k for k in train if k[1] == t], 120) for t in ck.TAKIMLAR], [])
ay_set = {k[0] for k in AYAR}
r_b = random.Random(21)
DOGB = sum([r_b.sample([k for k in train if k[1] == t and k[0] not in ay_set], 100) for t in ck.TAKIMLAR], [])
yasak = ay_set | {k[0] for k in DOGB}
r_g = random.Random(31)
TUM_R = ["ace", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "jack", "queen", "king"]
GEL = sum([r_g.sample([k for k in train if k[2] == rk and k[0] not in yasak], 40) for rk in TUM_R], [])


def degerlendir_kume(liste, ad, matris_dosya=None):
    kayitlar = []
    for yol, takim, rank in liste:
        gercek = rb.RANK_ETIKET[rank]
        tah, ned, det = rb.rutbe_tahmin(ck.oku(yol))
        kayitlar.append(dict(gercek=gercek, rank=rank, grup=ck.rank_grubu(rank), tahmin=tah, neden=ned, **det, yol=yol))

    def ozet(alt):
        N = len(alt)
        kar = [x for x in alt if x["tahmin"] != "rutbe emin degil"]
        dog = [x for x in kar if x["tahmin"] == x["gercek"]]
        K, D = len(kar), len(dog)
        return dict(N=N, karar=K, dogru=D, kapsama=K / N if N else None,
                    dogruluk=D / K if K else None, uctan_uca=D / N if N else None, guvenilmez=K < 30)

    S = dict(ad=ad, genel=ozet(kayitlar),
             sayili=ozet([x for x in kayitlar if x["grup"] == "sayili"]),
             as_=ozet([x for x in kayitlar if x["grup"] == "as"]),
             resim=ozet([x for x in kayitlar if x["grup"] == "resim"]),
             sinif={s: ozet([x for x in kayitlar if x["gercek"] == s]) for s in SINIFLAR},
             nedenler=dict(Counter(x["neden"] for x in kayitlar if x["tahmin"] == "rutbe emin degil")))

    # Sayılı kartlarda ±1 hata oranı (karar verilen ve tahmin de sayısal olanlar)
    say_kar = [x for x in kayitlar if x["grup"] == "sayili" and x["tahmin"] != "rutbe emin degil"]
    pm1 = sum(1 for x in say_kar if x["tahmin"] in SAYILI_S and abs(int(x["tahmin"]) - int(x["gercek"])) <= 1)
    S["sayili_pm1"] = dict(adet=pm1, n=len(say_kar), oran=pm1 / max(len(say_kar), 1))

    # 11x12 karışıklık matrisi
    M = np.zeros((len(SINIFLAR), len(SINIFLAR) + 1), int)
    for x in kayitlar:
        i = SINIFLAR.index(x["gercek"])
        j = SINIFLAR.index(x["tahmin"]) if x["tahmin"] in SINIFLAR else len(SINIFLAR)
        M[i, j] += 1
    S["karisiklik"] = dict(satirlar=SINIFLAR, sutunlar=SINIFLAR + ["yok"], matris=M.tolist())

    p = lambda v: "-" if v is None else f"{100*v:5.2f}%"
    print(f"\n########## {ad} ##########")
    for et, m in (("GENEL", S["genel"]), ("sayili (2..10)", S["sayili"]), ("as (A)", S["as_"]), ("resim (J/Q/K)", S["resim"])):
        nt = " <-- GÜVENİLMEZ (n<30)" if m["guvenilmez"] else ""
        print(f"  {et:15s} kart={m['N']:3d} karar={m['karar']:3d} doğru={m['dogru']:3d} | "
              f"kapsama {p(m['kapsama'])} | karar verilenlerde {p(m['dogruluk'])} | uçtan uca {p(m['uctan_uca'])}{nt}")
    print(f"  sayılı ±1 doğruluk (karar verilenlerde): {pm1}/{len(say_kar)} ({p(S['sayili_pm1']['oran'])})")
    print("  emin değil nedenleri:", S["nedenler"])
    print("  Sınıf bazında (sınıf | kart | karar | kapsama | doğruluk | uçtan uca):")
    for s in SINIFLAR:
        m = S["sinif"][s]
        print(f"    {s:5s} | {m['N']:3d} | {m['karar']:3d} | {p(m['kapsama'])} | {p(m['dogruluk'])} | {p(m['uctan_uca'])}")

    if matris_dosya:
        plt.figure(figsize=(10.5, 7.2))
        plt.imshow(M, cmap="Blues")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] > 0:
                    plt.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                             color="white" if M[i, j] > M.max() / 2 else "black")
        plt.xticks(range(len(SINIFLAR) + 1), SINIFLAR + ["karar yok"], rotation=30)
        plt.yticks(range(len(SINIFLAR)), SINIFLAR)
        plt.xlabel("tahmin"); plt.ylabel("gerçek"); plt.title(f"{ad}: 11 sınıflı rütbe karışıklık matrisi")
        plt.savefig(os.path.join(CIKTI, matris_dosya), dpi=110, bbox_inches="tight")
        plt.close()
    return S, kayitlar


# =====================================================================
# (A) GELİŞTİRME diyagnostikleri: 3x3 RESIM tablosu, 40 As tablosu, 12 kenar görseli
# =====================================================================
SG, k_gel = degerlendir_kume(GEL, "GELİŞTİRME (seed=31, 520 kart; eşikler buradan -> İYİMSER)", "g2_f2_gel_karisiklik.png")

# (6) 3x3 RESIM / belirsiz / sayılı+as tablosu (GELİŞTİRME)
t3 = {g: [0, 0, 0] for g in ("sayili", "as", "resim")}
for x in k_gel:
    j = 2 if x["kenar_yog"] >= rb.ESIKLER_RUTBE["RESIM_KENAR_UST"] else (1 if x["kenar_yog"] >= rb.ESIKLER_RUTBE["RESIM_KENAR_ALT"] else 0)
    t3[x["grup"]][j] += 1
print("\n=== GELİŞTİRME 3x3 RESIM KARTI TABLOSU (Canny alt=0.08, ust=0.16) ===")
print("  gerçek \\ tahmin | sayılı+as | belirsiz | RESIM")
for g in ("sayili", "as", "resim"):
    print(f"  {g:15s} | {t3[g][0]:9d} | {t3[g][1]:8d} | {t3[g][2]:5d}")

# (4) GELİŞTİRME 40 As kartı detaylı tablo + A vs 2 / RESIM karışmaları
as_k = [x for x in k_gel if x["grup"] == "as"]
print("\n=== GELİŞTİRME 40 AS KARTI DETAYI ===")
print("  tahmin dağılımı:", dict(Counter(x["tahmin"] for x in as_k)))
print("  emin değil nedenleri:", dict(Counter(x["neden"] for x in as_k if x["tahmin"] == "rutbe emin degil")))
print("  gerçek '2' olup 'A' tahmin edilen:", sum(1 for x in k_gel if x["gercek"] == "2" and x["tahmin"] == "A"),
      "| gerçek 'RESIM' olup 'A' tahmin edilen:", sum(1 for x in k_gel if x["gercek"] == "RESIM" and x["tahmin"] == "A"))
print("  gerçek 'A' olup '2' tahmin edilen:", sum(1 for x in as_k if x["tahmin"] == "2"),
      "| gerçek 'A' olup 'RESIM' tahmin edilen:", sum(1 for x in as_k if x["tahmin"] == "RESIM"))

# (3) 12 kart: resmi doldurmayan (arka planlı/eğik/küçük) GELİŞTİRME örneklerinde resim kenarına mesafe
# Seçim: köşe pikselleri (4 köşe 10x10) beyaz olmayan (arka planlı/eğik) 12 rastgele GELİŞTİRME sayılı kartı
arka_planli = []
for yol, takim, rank in GEL:
    if rank not in ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"):
        continue
    im = ck.oku(yol)
    kose_v = np.mean([im[:10, :10].mean(), im[:10, -10:].mean(), im[-10:, :10].mean(), im[-10:, -10:].mean()])
    if kose_v < 200:
        arka_planli.append((yol, takim, rank))
sec12 = random.Random(37).sample(arka_planli, min(12, len(arka_planli)))
plt.figure(figsize=(16, 10))
for i, (yol, takim, rank) in enumerate(sec12):
    im = ck.oku(yol)
    _, ad = rb.rutbe_adaylari_bul(im)
    sec = ck.grup_sec(ad)
    temiz = rb.kose_ayikla(sec)
    cz = im.copy()
    cv2.drawContours(cz, sec, -1, (0, 0, 255), 2)     # kırmızı: kose_ayikla ile atılanlar
    cv2.drawContours(cz, temiz, -1, (0, 255, 0), 2)   # yeşil: kalanlar
    for c in sec:
        x, y, w, h = cv2.boundingRect(c)
        kd = min(x, y, 224 - (x + w), 224 - (y + h))
        cv2.putText(cz, f"d={kd}", (x, max(10, y - 2)), 0, 0.32, (255, 255, 0), 1)
    plt.subplot(3, 4, i + 1)
    plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
    plt.title(f"{rank} {takim} | sec:{len(sec)}->temiz:{len(temiz)}", fontsize=8)
    plt.axis("off")
plt.suptitle("Faz 2 (3): Resmi doldurmayan 12 GELİŞTİRME kartında RESİM KENARINA mesafe (d=px; yeşil=kalan, kırmızı=atılan)")
plt.savefig(os.path.join(CIKTI, "g2_f2_kenar_12kart.png"), dpi=110, bbox_inches="tight")
plt.close()

# =====================================================================
# (B) MEKANİZMA KONTROLÜ: playing-cards-master -001 (36 sayılı kart) — sadece (a) vs (c)
# =====================================================================
BAG_KLASOR = os.path.join(PROJE, "playing-cards-master", "img")
KOD_SAYI = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "0": 10}
gel001_say = []
for ad in sorted(os.listdir(BAG_KLASOR)):
    m = re.match(r"cards-\[([CDHS])([02-9])\]-001\.(jpg|jpeg|png)$", ad, re.I)
    if m:
        gel001_say.append((os.path.join(BAG_KLASOR, ad), KOD_SAYI[m.group(2)]))
print(f"\n=== MEKANİZMA KONTROLÜ: playing-cards-master -001 (sayılı, N={len(gel001_say)}) ===")
mek = {}
for m_ad in ("a_kapamasiz_3x3_ac", "c_eski_5x5_kapa"):
    es = neg = poz = yok = 0
    for yol, r_no in gel001_say:
        kes = ck.karti_kes_224(ck.oku(yol))[0]
        _, ad = rb.rutbe_adaylari_bul(kes, m_ad)
        sec = ck.grup_sec(ad)
        if not sec: yok += 1; continue
        d = len(sec) - r_no
        if d == 0: es += 1
        elif d < 0: neg += 1
        else: poz += 1
    mek[m_ad] = dict(N=len(gel001_say), d_0=es, d_neg=neg, d_poz=poz, yok=yok, oran=es / len(gel001_say))
    print(f"  {m_ad:22s} | d=0: {es:2d}/{len(gel001_say)} (%{100*es/len(gel001_say):5.2f}) | d<0: {neg:2d} | d>0: {poz:2d} | yok: {yok}")

# =====================================================================
# (C) KAPI KONTROLÜ: DOĞRULAMA-B (400) ve valid (260) — TEK SEFER
# =====================================================================
rb.esik_rutbe_kontrol()
SB, _ = degerlendir_kume(DOGB, "DOĞRULAMA-B (400 kart, TEK SEFER)", "g2_f2_dogb_karisiklik.png")
SV, _ = degerlendir_kume(valid, "VALID (260 kart, TEK SEFER)", "g2_f2_valid_karisiklik.png")

kapi_b = SB["sayili"]["dogruluk"] >= 0.75 and SB["sayili"]["kapsama"] >= 0.50
kapi_v = SV["sayili"]["dogruluk"] >= 0.75 and SV["sayili"]["kapsama"] >= 0.50
print("\n================ KAPI KONTROLÜ (sayılı: doğruluk >= %75 VE kapsama >= %50) ================")
print(f"  DOĞRULAMA-B: doğruluk %{100*SB['sayili']['dogruluk']:.2f}, kapsama %{100*SB['sayili']['kapsama']:.2f} -> {'GEÇTİ' if kapi_b else 'KALDI'}")
print(f"  VALID      : doğruluk %{100*SV['sayili']['dogruluk']:.2f}, kapsama %{100*SV['sayili']['kapsama']:.2f} -> {'GEÇTİ' if kapi_v else 'KALDI'}")
print(f"  GENEL KAPI : {'GEÇTİ (TEST ve f_deg onayı istenebilir)' if (kapi_b and kapi_v) else 'KALDI (en fazla 1 revizyon turu veya olumsuz sonuç)'}")

json.dump(dict(ESIKLER_RUTBE=rb.ESIKLER_RUTBE, resim_3x3_gel=t3, mekanizma_001=mek,
               GEL=SG, DOGRULAMA_B=SB, VALID=SV, kapi_gecti=bool(kapi_b and kapi_v)),
          open(os.path.join(CIKTI, "g2_f2_kapi_sonuc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Kaydedildi: ciktilar/g2_f2_kapi_sonuc.json")

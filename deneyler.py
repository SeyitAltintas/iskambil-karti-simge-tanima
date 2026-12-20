# %% [markdown]
# # İskambil Kartı Simge ve Rütbe Tanıma — Deneyler ve Değerlendirme
# Asıl algoritmalar **`cekirdek.py`** (takım + kart kesme) ve **`rutbe.py`** (rütbe: A, 2..10, RESIM) içindedir.
# Bu defter donmuş eşiklerle Kaggle VALID/TEST, bağımsız `playing-cards-master` (156) ve `kendi_kartlarim` (5)
# üzerinde hem takım hem rütbe hem de tam kart sonuçlarını üretir.

# %% Hücre 1: Kütüphaneler, yollar ve donmuş modüller
import os, glob, re, json, csv, pickle, random
from collections import Counter
import numpy as np
import cv2
import matplotlib.pyplot as plt

from cekirdek import (
    TAKIMLAR, OZ_ADLARI, ESIKLER, KART_BULMA,
    esik_kontrol, kart_bulma_kontrol, oku, kucult_dolgulu_224, rank_grubu,
    adaylari_bul, aday_filtrele, grup_sec, kart_ozellik, karar_ver, kart_tahmin,
    karti_kes_224,
)
import rutbe as rb

rb.esik_rutbe_kontrol()

PROJE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
VERI = os.path.join(PROJE, "archive")
CIKTI = os.path.join(PROJE, "ciktilar")
os.makedirs(CIKTI, exist_ok=True)
GRUPLAR = ("sayili", "as", "resim")
TAKIM_TR = {"hearts": "Kupa", "diamonds": "Karo", "spades": "Maça", "clubs": "Sinek"}


def kaydet(ad):
    hedef = os.path.join(CIKTI, "grafikler", "takim")
    os.makedirs(hedef, exist_ok=True)
    plt.savefig(os.path.join(hedef, ad), dpi=110, bbox_inches="tight")
    plt.close() if "agg" in plt.get_backend().lower() else plt.show()


# %% Hücre 2: Veri listeleri (Kaggle + playing-cards-master)
def kaggle_listele(bolum):
    kayitlar = []
    for klasor in sorted(os.listdir(os.path.join(VERI, bolum))):
        if "joker" in klasor:
            continue
        kelimeler = klasor.split()
        for yol in sorted(glob.glob(os.path.join(VERI, bolum, klasor, "*.jpg"))):
            kayitlar.append((yol, kelimeler[-1], kelimeler[0]))
    return kayitlar


train = kaggle_listele("train")
valid = kaggle_listele("valid")
test = kaggle_listele("test")
print(f"Kaggle -> train: {len(train)}, valid: {len(valid)}, test: {len(test)}")

HARF_TAKIM = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
KOD_RANK = {"A": "ace", "J": "jack", "Q": "queen", "K": "king", "0": "ten",
            **{str(i): ad for i, ad in zip(range(2, 10), ["two","three","four","five","six","seven","eight","nine"])}}
BAGIMSIZ_KLASOR = os.path.join(PROJE, "playing-cards-master", "img")
F_GEL, F_DEG = [], []
for ad in sorted(os.listdir(BAGIMSIZ_KLASOR)):
    m = re.match(r"cards-\[([A-Z0-9]+)\]-(\d+)\.(jpg|jpeg|png)$", ad, re.I)
    if not m or m.group(1).startswith("W"):
        continue
    kayit = (os.path.join(BAGIMSIZ_KLASOR, ad), HARF_TAKIM[m.group(1)[0]], KOD_RANK[m.group(1)[1:]])
    (F_GEL if m.group(2) == "001" else F_DEG).append(kayit)
print(f"playing-cards-master -> GELİŞTİRME: {len(F_GEL)}, DEĞERLENDİRME: {len(F_DEG)}")


# %% Hücre 3: Takım + Rütbe + Tam Kart değerlendirme yardımcıları
def kayit_hesapla(liste, kes_fn=None):
    R = dict(takim=[], grup=[], rank=[], rutbe_g=[], yol=[], var=[], n=[], alan_cv=[], sol_std=[], en_buyuk=[], F=[],
             r_tah=[], r_ned=[])
    for yol, takim, rank in liste:
        img = kes_fn(oku(yol)) if kes_fn else oku(yol)
        r = kart_ozellik(img) if img is not None else None
        r_tah, r_ned, _ = rb.rutbe_tahmin(img) if img is not None else ("rutbe emin degil", "kart yok", {})
        R["takim"].append(takim); R["grup"].append(rank_grubu(rank)); R["rank"].append(rank)
        R["rutbe_g"].append(rb.RANK_ETIKET[rank]); R["yol"].append(yol)
        R["r_tah"].append(r_tah); R["r_ned"].append(r_ned)
        if r is None:
            R["var"].append(False); R["n"].append(0); R["alan_cv"].append(0.0); R["sol_std"].append(0.0)
            R["en_buyuk"].append(False); R["F"].append([np.nan] * len(OZ_ADLARI))
        else:
            R["var"].append(True); R["n"].append(r["n"]); R["alan_cv"].append(r["alan_cv"])
            R["sol_std"].append(r["sol_std"]); R["en_buyuk"].append(r["en_buyuk"]); R["F"].append(list(r["f"]))
    return {k: np.array(v) for k, v in R.items()}


def tahmin_et(R):
    N = len(R["yol"])
    pred, kay = np.empty(N, object), np.empty(N, object)
    for i in range(N):
        pred[i], kay[i] = karar_ver(R["var"][i], R["n"][i], R["alan_cv"][i], R["sol_std"][i],
                                    R["en_buyuk"][i], dict(zip(OZ_ADLARI, R["F"][i])))
    return pred, kay


def rapor_yaz(R, ad, onek=None):
    pred_t, kay_t = tahmin_et(R)
    pred_r = R["r_tah"]
    gt, gr = R["takim"], R["rutbe_g"]
    N = len(gt)
    p = lambda k, n: "-" if n == 0 else f"{100*k/n:5.2f}% ({k}/{n})"

    # 1) Takım
    tk = pred_t != "emin degil"; td = tk & (pred_t == gt)
    # 2) Rütbe
    rk = pred_r != "rutbe emin degil"; rd = rk & (pred_r == gr)
    # 3) Tam kart
    ik = tk & rk; idog = ik & td & rd
    kismi = (td & ~rk) | (~tk & rd)

    print(f"\n===== {ad} (N={N}) =====")
    print(f"  TAKIM    GENEL  | kapsama {p(int(tk.sum()), N)} | doğruluk {p(int(td.sum()), int(tk.sum()))} | uçtan uca {p(int(td.sum()), N)}")
    for g in GRUPLAR:
        m = R["grup"] == g; km = tk & m; dm = td & m
        print(f"    takım  {g:6s} | kapsama {p(int(km.sum()), int(m.sum()))} | doğruluk {p(int(dm.sum()), int(km.sum()))} | uçtan uca {p(int(dm.sum()), int(m.sum()))}")
    print(f"  RÜTBE    GENEL  | kapsama {p(int(rk.sum()), N)} | doğruluk {p(int(rd.sum()), int(rk.sum()))} | uçtan uca {p(int(rd.sum()), N)}")
    for g in GRUPLAR:
        m = R["grup"] == g; km = rk & m; dm = rd & m
        print(f"    rütbe  {g:6s} | kapsama {p(int(km.sum()), int(m.sum()))} | doğruluk {p(int(dm.sum()), int(km.sum()))} | uçtan uca {p(int(dm.sum()), int(m.sum()))}")
    print(f"  TAM KART GENEL  | (i)kap {p(int(ik.sum()), N)} | (i)doğ {p(int(idog.sum()), int(ik.sum()))} | (ii)kısmi {p(int(kismi.sum()), N)} | (iii)uç {p(int(idog.sum()), N)}")

    if onek:
        M = np.zeros((4, 5), int)
        for g_i, pr_i in zip(gt, pred_t):
            M[TAKIMLAR.index(g_i), TAKIMLAR.index(pr_i) if pr_i != "emin degil" else 4] += 1
        plt.figure(figsize=(6.5, 4.5))
        plt.imshow(M, cmap="Blues")
        for i in range(4):
            for j in range(5):
                plt.text(j, i, str(M[i, j]), ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black")
        plt.xticks(range(5), TAKIMLAR + ["karar yok"], rotation=20); plt.yticks(range(4), TAKIMLAR)
        plt.title(f"{ad}: takım karışıklık matrisi"); kaydet(f"ozet_{onek}.png")
    return dict(N=N, t_karar=int(tk.sum()), t_dogru=int(td.sum()),
                r_karar=int(rk.sum()), r_dogru=int(rd.sum()),
                tam_karar=int(ik.sum()), tam_dogru=int(idog.sum()), kismi=int(kismi.sum()))


# %% Hücre 4: Kaggle VALID ve TEST (TEST önbellekten okunur; önbelleksiz için TEST_CALISTIR=1)
rb.esik_rutbe_kontrol()
RV = kayit_hesapla(valid)
SV_OZ = rapor_yaz(RV, "Kaggle VALID", "valid")

TEST_CACHE = os.path.join(CIKTI, "test_tam_kayitlari.pkl")
if os.path.exists(TEST_CACHE):
    RT = pickle.load(open(TEST_CACHE, "rb"))
elif os.environ.get("TEST_CALISTIR") == "1":
    RT = kayit_hesapla(test)
    pickle.dump(RT, open(TEST_CACHE, "wb"))
else:
    RT = None
if RT is not None:
    ST_OZ = rapor_yaz(RT, "Kaggle TEST (donuk eşikler)", "test")


# %% Hücre 5: Bağımsız telefon fotoğrafları (playing-cards-master, DEĞERLENDİRME 156 kart)
rb.esik_rutbe_kontrol()
F_DEG_CACHE = os.path.join(CIKTI, "f_deg_tam_kayitlari.pkl")
if os.path.exists(F_DEG_CACHE):
    RF_DEG = pickle.load(open(F_DEG_CACHE, "rb"))
elif os.environ.get("F_DEG_CALISTIR") == "1":
    RF_DEG = kayit_hesapla(F_DEG, kes_fn=lambda im: karti_kes_224(im)[0])
    pickle.dump(RF_DEG, open(F_DEG_CACHE, "wb"))
else:
    RF_DEG = None
if RF_DEG is not None:
    SF_OZ = rapor_yaz(RF_DEG, "Bağımsız DEĞERLENDİRME (156 telefon fotoğrafı)", "f_deg")


# %% Hücre 6: Kendi kartlarım (C:\Users\seyit\Desktop\kendi_kartlarim\)
rb.esik_rutbe_kontrol()
KENDI_KLASOR = r"C:\Users\seyit\Desktop\kendi_kartlarim"
if os.path.isdir(KENDI_KLASOR):
    kendi = []
    for t in TAKIMLAR:
        alt = os.path.join(KENDI_KLASOR, t)
        if os.path.isdir(alt):
            for ad in sorted(os.listdir(alt)):
                if ad.lower().endswith((".jpg", ".jpeg", ".png")):
                    im224 = kucult_dolgulu_224(oku(os.path.join(alt, ad)))
                    t_tah, t_kay = kart_tahmin(im224)
                    r_tah, r_ned, _ = rb.rutbe_tahmin(im224)
                    kendi.append((ad, t, t_tah, t_kay, r_tah, r_ned, im224))
    dogru = sum(1 for x in kendi if x[1] == x[2])
    print(f"\n===== KENDİ KARTLARIM (n={len(kendi)}, gözlem amaçlı) ===== takım doğru: {dogru}/{len(kendi)}")
    for ad, g, tt, tk, rt, rn, _ in kendi:
        print(f"  {ad:18s} gerçek={g:8s} -> takım={tt:10s} ({tk}) | rütbe={rt:16s} ({rn})")

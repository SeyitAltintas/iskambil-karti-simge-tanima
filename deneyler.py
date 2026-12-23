# %% [markdown]
# # İskambil Kartı Simge ve Rütbe Tanıma — Deneyler ve Değerlendirme
# Asıl algoritmalar **`cekirdek.py`** (takım + kart kesme) ve **`rutbe.py`** (rütbe: A, 2..10, RESIM) içindedir.

# %% Hücre 1: Kütüphaneler, yollar ve donmuş modüller
import os, glob, re, pickle
import numpy as np
from cekirdek import TAKIMLAR, oku, kucult_dolgulu_224, rank_grubu, kart_tahmin, karti_kes_224
import rutbe as rb

rb.esik_rutbe_kontrol()
PROJE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
VERI, CIKTI = os.path.join(PROJE, "archive"), os.path.join(PROJE, "ciktilar")
os.makedirs(CIKTI, exist_ok=True)
GRUPLAR = ("sayili", "as", "resim")


# %% Hücre 2: Veri listeleri (Kaggle + playing-cards-master)
def kaggle_listele(bolum):
    return [
        (yol, kl.split()[-1], kl.split()[0])
        for kl in sorted(os.listdir(os.path.join(VERI, bolum))) if "joker" not in kl
        for yol in sorted(glob.glob(os.path.join(VERI, bolum, kl, "*.jpg")))
    ]


train, valid, test = kaggle_listele("train"), kaggle_listele("valid"), kaggle_listele("test")
print(f"Kaggle -> train: {len(train)}, valid: {len(valid)}, test: {len(test)}")

HARF_TAKIM = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
KOD_RANK = {"A": "ace", "J": "jack", "Q": "queen", "K": "king", "0": "ten",
            **{str(i): ad for i, ad in zip(range(2, 10), ["two","three","four","five","six","seven","eight","nine"])}}
F_GEL, F_DEG = [], []
for ad in sorted(os.listdir(os.path.join(PROJE, "playing-cards-master", "img"))):
    m = re.match(r"cards-\[([A-Z0-9]+)\]-(\d+)\.(jpg|jpeg|png)$", ad, re.I)
    if m and not m.group(1).startswith("W"):
        kayit = (os.path.join(PROJE, "playing-cards-master", "img", ad), HARF_TAKIM[m.group(1)[0]], KOD_RANK[m.group(1)[1:]])
        (F_GEL if m.group(2) == "001" else F_DEG).append(kayit)
print(f"playing-cards-master -> GELİŞTİRME: {len(F_GEL)}, DEĞERLENDİRME: {len(F_DEG)}")


# %% Hücre 3: Takım + Rütbe + Tam Kart değerlendirme yardımcıları
def kayit_hesapla(liste, kes=False):
    R = []
    for yol, takim, rank in liste:
        img = karti_kes_224(oku(yol)) if kes else oku(yol)
        if img is not None:
            t_tah, _, r_tah, _, _ = rb.tam_kart_tahmin(img)
        else:
            t_tah, r_tah = "emin degil", "rutbe emin degil"
        R.append((takim, rank_grubu(rank), rb.RANK_ETIKET[rank], t_tah, r_tah))
    return np.array(R, dtype=object)


def onbellekli_hesapla(dosya, env_ad, liste, kes=False):
    yol = os.path.join(CIKTI, dosya)
    if os.path.exists(yol):
        with open(yol, "rb") as f:
            return pickle.load(f)
    if os.environ.get(env_ad) == "1":
        R = kayit_hesapla(liste, kes=kes)
        with open(yol, "wb") as f:
            pickle.dump(R, f)
        return R
    return None


def rapor_yaz(R, ad):
    gt, grp, gr, pt, pr = R.T
    N = len(gt)
    p = lambda k, n: "-" if n == 0 else f"{100*k/n:5.2f}% ({k}/{n})"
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
    return dict(N=N, t_karar=int(tk.sum()), t_dogru=int(td.sum()), r_karar=int(rk.sum()), r_dogru=int(rd.sum()),
                tam_karar=int(ik.sum()), tam_dogru=int(idog.sum()), kismi=int(kismi.sum()))


# %% Hücre 4: Kaggle VALID ve TEST
rb.esik_rutbe_kontrol()
SV_OZ = rapor_yaz(kayit_hesapla(valid), "Kaggle VALID")
RT = onbellekli_hesapla("test_tam_kayitlari.pkl", "TEST_CALISTIR", test)
if RT is not None:
    ST_OZ = rapor_yaz(RT, "Kaggle TEST (donuk eşikler)")


# %% Hücre 5: Bağımsız telefon fotoğrafları (playing-cards-master, DEĞERLENDİRME 156 kart)
rb.esik_rutbe_kontrol()
RF_DEG = onbellekli_hesapla("f_deg_tam_kayitlari.pkl", "F_DEG_CALISTIR", F_DEG, kes=True)
if RF_DEG is not None:
    SF_OZ = rapor_yaz(RF_DEG, "Bağımsız DEĞERLENDİRME (156 telefon fotoğrafı)")


# %% Hücre 6: Kendi kartlarım (C:\Users\seyit\Desktop\kendi_kartlarim\)
rb.esik_rutbe_kontrol()
KENDI_KLASOR = r"C:\Users\seyit\Desktop\kendi_kartlarim"
if os.path.isdir(KENDI_KLASOR):
    kendi = [
        (ad, t, *rb.tam_kart_tahmin(kucult_dolgulu_224(oku(os.path.join(KENDI_KLASOR, t, ad))))[:4])
        for t in TAKIMLAR if os.path.isdir(os.path.join(KENDI_KLASOR, t))
        for ad in sorted(os.listdir(os.path.join(KENDI_KLASOR, t))) if ad.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    print(f"\n===== KENDİ KARTLARIM (n={len(kendi)}, gözlem amaçlı) ===== takım doğru: {sum(x[1]==x[2] for x in kendi)}/{len(kendi)}")
    for ad, g, tt, tk, rt, rn in kendi:
        print(f"  {ad:18s} gerçek={g:8s} -> takım={tt:10s} ({tk}) | rütbe={rt:16s} ({rn})")

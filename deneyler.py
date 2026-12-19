# %% [markdown]
# # İskambil Kartı Simge Tanıma — Deneyler ve Değerlendirme
# Asıl görüntü işleme algoritması **`cekirdek.py`** (~240 satır) içindedir.
# Bu defter `cekirdek.py` dosyasını içe aktararak tüm değerlendirmeleri (Kaggle VALID/TEST,
# bağımsız `playing-cards-master` telefon fotoğrafları ve `kendi_kartlarim`) çalıştırır ve grafikleri üretir.

# %% Hücre 1: Kütüphaneler, yollar ve çekirdek içe aktarma
import os, glob, re, json, csv, pickle, random
from collections import Counter
import numpy as np
import cv2
import matplotlib.pyplot as plt

from cekirdek import (
    TAKIMLAR, OZ_ADLARI, ESIKLER, KART_BULMA,
    esik_kontrol, kart_bulma_kontrol, oku, kucult_dolgulu_224, rank_grubu,
    adaylari_bul, aday_filtrele, grup_sec, kart_ozellik, karar_ver, kart_tahmin,
    karti_kes_224, kenar_ahsap_orani,
)

PROJE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
VERI = os.path.join(PROJE, "archive")
CIKTI = os.path.join(PROJE, "ciktilar")
os.makedirs(CIKTI, exist_ok=True)
KIRMIZILAR = ("hearts", "diamonds")
GRUPLAR = ("sayili", "as", "resim")

esik_kontrol()
kart_bulma_kontrol()


def kaydet(ad):
    plt.savefig(os.path.join(CIKTI, ad), dpi=110, bbox_inches="tight")
    plt.close() if "agg" in plt.get_backend().lower() else plt.show()


# %% Hücre 2: Veri listelerini hazırla (Kaggle + playing-cards-master)
def kaggle_listele(bolum):
    kayitlar = []
    for klasor in sorted(os.listdir(os.path.join(VERI, bolum))):
        if "joker" in klasor:
            continue
        kelimeler = klasor.split()
        for yol in sorted(glob.glob(os.path.join(VERI, bolum, klasor, "*.jpg"))):
            kayitlar.append((yol, kelimeler[-1], kelimeler[0]))   # (yol, takim, rank)
    return kayitlar


train = kaggle_listele("train")
valid = kaggle_listele("valid")
test = kaggle_listele("test")
print(f"Kaggle -> train: {len(train)}, valid: {len(valid)}, test: {len(test)}")

# AYAR (480) ve çakışmayan DOĞRULAMA-B (400)
random.seed(11)
AYAR = sum([random.sample([k for k in train if k[1] == t], 120) for t in TAKIMLAR], [])
ayar_yollar = {k[0] for k in AYAR}
rb = random.Random(21)
DOGRULAMA_B = sum([rb.sample([k for k in train if k[1] == t and k[0] not in ayar_yollar], 100) for t in TAKIMLAR], [])
print(f"AYAR: {len(AYAR)}, DOĞRULAMA-B: {len(DOGRULAMA_B)} (çakışan: 0)")


# %% Hücre 3: Değerlendirme ve grafik yardımcıları
def kayit_hesapla(liste, kes_fn=None):
    R = dict(takim=[], grup=[], rank=[], yol=[], var=[], n=[], alan_cv=[], sol_std=[], en_buyuk=[], F=[])
    for item in liste:
        yol, takim, rank = item[0], item[1], item[2]
        img = kes_fn(oku(yol)) if kes_fn else oku(yol)
        r = kart_ozellik(img) if img is not None else None
        R["takim"].append(takim); R["grup"].append(rank_grubu(rank)); R["rank"].append(rank); R["yol"].append(yol)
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


def metrik(R, pred, m):
    dec = m & (pred != "emin degil"); dog = dec & (pred == R["takim"])
    N, K, D = int(m.sum()), int(dec.sum()), int(dog.sum())
    return dict(N=N, karar=K, dogru=D, kapsama=K / N if N else None,
                dogruluk=D / K if K else None, uctan_uca=D / N if N else None, guvenilmez=K < 30)


def karisiklik_ve_bar(R, pred, ad, onek):
    M = np.zeros((4, 5), int)
    for g, p in zip(R["takim"], pred):
        M[TAKIMLAR.index(g), TAKIMLAR.index(p) if p != "emin degil" else 4] += 1
    plt.figure(figsize=(13, 4.5))
    plt.subplot(1, 2, 1)
    plt.imshow(M, cmap="Blues")
    for i in range(4):
        for j in range(5):
            plt.text(j, i, str(M[i, j]), ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black")
    plt.xticks(range(5), TAKIMLAR + ["karar yok"], rotation=20); plt.yticks(range(4), TAKIMLAR)
    plt.xlabel("tahmin"); plt.ylabel("gerçek"); plt.title(f"{ad}: karışıklık matrisi")

    plt.subplot(1, 2, 2)
    x = np.arange(4); w = 0.38
    d1 = [100 * metrik(R, pred, R["takim"] == t)["dogruluk"] for t in TAKIMLAR]
    d2 = [100 * metrik(R, pred, R["takim"] == t)["uctan_uca"] for t in TAKIMLAR]
    plt.bar(x - w / 2, d1, w, label="karar verilenlerde", color="tab:green")
    plt.bar(x + w / 2, d2, w, label="uçtan uca", color="tab:gray")
    plt.xticks(x, TAKIMLAR); plt.ylim(0, 105); plt.ylabel("%"); plt.title(f"{ad}: takım doğruluğu"); plt.legend(fontsize=8)
    kaydet(f"ozet_{onek}.png")


def rapor_yaz(R, ad, onek=None):
    pred, kay = tahmin_et(R)
    tum = np.ones(len(pred), bool)
    p = lambda x: "-" if x is None else f"{100 * x:.2f}%"
    def s(etiket, mt):
        not_ = "  <-- GÜVENİLMEZ (n<30)" if mt["guvenilmez"] else ""
        print(f"  {etiket:16s} kart={mt['N']:3d} karar={mt['karar']:3d} doğru={mt['dogru']:3d} | "
              f"kapsama {p(mt['kapsama'])} | doğruluk {p(mt['dogruluk'])} | uçtan uca {p(mt['uctan_uca'])}{not_}")
    print(f"\n===== {ad} ===== (adaysız: {int((~R['var']).sum())}/{len(pred)})")
    s("GENEL", metrik(R, pred, tum))
    for g in GRUPLAR:
        s("grup: " + g, metrik(R, pred, R["grup"] == g))
    for k in (">=2 blob", "tek blob"):
        mk = (kay == k) & (pred != "emin degil")
        s("kaynak: " + k, metrik(R, pred, mk))
    print("  karar yok nedenleri:", dict(Counter(k for pr, k in zip(pred, kay) if pr == "emin degil")))
    if onek:
        karisiklik_ve_bar(R, pred, ad, onek)
    return pred, kay


# %% Hücre 4: Kaggle VALID ve TEST (TEST önbellekten okunur; ilk kez için TEST_CALISTIR=1)
esik_kontrol()
RV = kayit_hesapla(valid)
rapor_yaz(RV, "Kaggle VALID (ikinci kontrol)", "valid")

TEST_CACHE = os.path.join(CIKTI, "test_kayitlari.pkl")
if os.path.exists(TEST_CACHE):
    RT = pickle.load(open(TEST_CACHE, "rb"))
elif os.environ.get("TEST_CALISTIR") == "1":
    RT = kayit_hesapla(test)
    pickle.dump(RT, open(TEST_CACHE, "wb"))
else:
    RT = None
if RT is not None:
    rapor_yaz(RT, "Kaggle TEST (donuk eşikler, tek çalıştırma)", "test")


# %% Hücre 5: Bağımsız telefon fotoğrafları (playing-cards-master, DEĞERLENDİRME 156 kart)
esik_kontrol()
kart_bulma_kontrol()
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

F_DEG_CACHE = os.path.join(CIKTI, "f_deg_kayitlari.pkl")
if os.path.exists(F_DEG_CACHE):
    RF_DEG = pickle.load(open(F_DEG_CACHE, "rb"))
elif os.environ.get("F_DEG_CALISTIR") == "1":
    RF_DEG = kayit_hesapla(F_DEG, kes_fn=lambda im: karti_kes_224(im)[0])
    pickle.dump(RF_DEG, open(F_DEG_CACHE, "wb"))
else:
    RF_DEG = None
if RF_DEG is not None:
    rapor_yaz(RF_DEG, "Bağımsız DEĞERLENDİRME (156 telefon fotoğrafı)", "f_deg")


# %% Hücre 6: Kendi kartlarım (C:\Users\seyit\Desktop\kendi_kartlarim\)
esik_kontrol()
KENDI_KLASOR = r"C:\Users\seyit\Desktop\kendi_kartlarim"
if os.path.isdir(KENDI_KLASOR):
    kendi = []
    for t in TAKIMLAR:
        alt = os.path.join(KENDI_KLASOR, t)
        if os.path.isdir(alt):
            for ad in sorted(os.listdir(alt)):
                if ad.lower().endswith((".jpg", ".jpeg", ".png")):
                    im224 = kucult_dolgulu_224(oku(os.path.join(alt, ad)))
                    tah, kay = kart_tahmin(im224)
                    kendi.append((ad, t, tah, kay, im224))
    dogru = sum(1 for x in kendi if x[1] == x[2])
    print(f"\n===== KENDİ KARTLARIM (n={len(kendi)}, gözlem amaçlı) ===== doğru: {dogru}/{len(kendi)}")
    plt.figure(figsize=(3.4 * len(kendi), 4))
    for i, (ad, g, t, k, im224) in enumerate(kendi):
        print(f"  {ad:18s} gerçek={g:8s} -> tahmin={t:10s} ({k})")
        _, kt = adaylari_bul(im224); sec = grup_sec(aday_filtrele(kt))
        cz = im224.copy(); cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
        plt.subplot(1, len(kendi), i + 1); plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        plt.title(f"{ad}\nG:{g} -> T:{t}", fontsize=8); plt.axis("off")
    kaydet("g_kendi_kartlarim.png")


# %% [markdown]
# ## Sınırlar ve Bilinen Hatalar (Özet)
# 1. **Sabit köşe ROI'sinden vazgeçildi** (`ciktilar/a2_roi_20kart.png`): eğik/arka planlı kartlarda ıskalıyor.
# 2. **Resim kartları (J, Q, K) en zayıf grup** (%68–%71): figür desenleri pip grubu gibi seçilebiliyor.
# 3. **Tek blob (as) kuralı:** mutlak alan sınırı desteye göre değişiyor (`n<30`, güvenilmez).
# 4. **Kapsama–doğruluk ödünleşimi:** karar verilen sayılı kartlarda doğruluk yüksek (%90–%100), ama kartların %27–%35'i `"emin degil"`.
# 5. **Standart dışı renk/dokular:** siyah zeminde beyaz/mavi/altın pip'ler ve aşırı dokulu kartlar hata üretir.
# 6. **Düşük çözünürlükte maça–sinek örtüşmesi** ve telefon fotoğraflarında karmaşık zeminlerde hafif köşe kayması.

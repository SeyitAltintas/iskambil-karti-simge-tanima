"""
AŞAMA g2 — FAZ 1: RÜTBE TANIMA TEŞHİSİ (kural/eşik geliştirme YOK)
Sadece mevcut donuk cekirdek.py + ciktilar CSV/JSON'ları üzerinde ölçüm ve görselleştirme yapar.
cekirdek.py, ESIKLER ve KART_BULMA'ya DOKUNMAZ.
"""
import os, glob, csv, json, random, re
from collections import Counter, defaultdict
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


def csv_oku(ad):
    with open(os.path.join(CIKTI, ad), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# 1) AYAR (480, seed=11) kayıtlarını donuk cekirdek ile hesapla
train = []
for kl in sorted(os.listdir(os.path.join(PROJE, "archive", "train"))):
    if "joker" in kl:
        continue
    w = kl.split()
    for y in sorted(glob.glob(os.path.join(PROJE, "archive", "train", kl, "*.jpg"))):
        train.append((y, w[-1], w[0]))
random.seed(11)
AYAR = sum([random.sample([k for k in train if k[1] == t], 120) for t in ck.TAKIMLAR], [])

ayar_rows = []
for idx, (yol, takim, rank) in enumerate(AYAR):
    r = ck.kart_ozellik(ck.oku(yol))
    if r is None:
        tah, kay, nb, acv, sstd = "emin degil", "aday yok", 0, 0.0, 0.0
    else:
        tah, kay = ck.karar_ver(True, r["n"], r["alan_cv"], r["sol_std"], r["en_buyuk"], dict(zip(ck.OZ_ADLARI, r["f"])))
        nb, acv, sstd = int(r["n"]), float(r["alan_cv"]), float(r["sol_std"])
    ayar_rows.append(dict(indeks=str(idx), yol=yol, gercek=takim, rank=rank, grup=ck.rank_grubu(rank),
                          tahmin=tah, kaynak_veya_neden=kay, n_blob=str(nb), alan_cv=str(acv), sol_std=str(sstd)))

KUMELER = {
    "AYAR": ayar_rows,
    "TEST": csv_oku("kartlar_test.csv"),
    "f_deg": csv_oku("kartlar_f_deg.csv"),
}

OUT = {}

# =====================================================================
# (1) d = n_blob - gerçek rütbe dağılımı (karar verilen sayılı kartlar)
# =====================================================================
print("=== (1) d = n_blob - gerçek rütbe (karar verilen sayılı kartlar) ===")
OUT["d_dagilimi"] = {}
plt.figure(figsize=(15, 4.2))
for i, (ad, rows) in enumerate(KUMELER.items()):
    say = [r for r in rows if r["grup"] == "sayili" and r["tahmin"] != "emin degil"]
    ds = [int(r["n_blob"]) - RANK_SAYI[r["rank"]] for r in say]
    n = len(ds)
    neg = sum(1 for x in ds if x < 0)
    sif = sum(1 for x in ds if x == 0)
    poz = sum(1 for x in ds if x > 0)
    cnt = dict(sorted(Counter(ds).items()))
    OUT["d_dagilimi"][ad] = dict(n=n, d_neg=neg, d_0=sif, d_poz=poz,
                                 oran_neg=neg / n, oran_0=sif / n, oran_poz=poz / n,
                                 ortalama_d=float(np.mean(ds)), dagilim=cnt)
    print(f"  {ad:6s} n={n:3d} | d<0: {neg:3d} ({100*neg/n:5.2f}%) | d=0: {sif:3d} ({100*sif/n:5.2f}%) | d>0: {poz:3d} ({100*poz/n:5.2f}%) | ort d={np.mean(ds):+.2f} | {cnt}")
    plt.subplot(1, 3, i + 1)
    xs = sorted(cnt.keys())
    plt.bar(xs, [cnt[x] for x in xs], color=["tab:red" if x < 0 else ("tab:green" if x == 0 else "tab:orange") for x in xs])
    plt.axvline(0, color="k", ls="--", lw=0.8)
    plt.title(f"{ad} (n={n}): d=0 %{100*sif/n:.1f}, d<0 %{100*neg/n:.1f}, d>0 %{100*poz/n:.1f}", fontsize=9)
    plt.xlabel("d = n_blob - gerçek rütbe"); plt.ylabel("kart sayısı")
plt.suptitle("Faz 1 (1): Karar verilen sayılı kartlarda d = n_blob - gerçek rütbe dağılımı")
plt.savefig(os.path.join(CIKTI, "g2_f1_d_dagilimi.png"), dpi=110, bbox_inches="tight")
plt.close()

# =====================================================================
# (2) Rütbe bazında (2..10) n_blob==rütbe oranı ve ortalama d
# =====================================================================
print("\n=== (2) Rütbe bazında (2..10) n_blob == rütbe ve ortalama d ===")
OUT["rutbe_bazinda"] = {}
print(f"{'rütbe':5s} | {'AYAR (es/n, ort d)':24s} | {'TEST (es/n, ort d)':24s} | {'f_deg (es/n, ort d)':24s}")
for r_ad, r_no in sorted(RANK_SAYI.items(), key=lambda x: x[1]):
    OUT["rutbe_bazinda"][str(r_no)] = {}
    parca = []
    for ad, rows in KUMELER.items():
        alt = [r for r in rows if r["rank"] == r_ad and r["tahmin"] != "emin degil"]
        ds = [int(r["n_blob"]) - r_no for r in alt]
        es = sum(1 for x in ds if x == 0)
        n = len(ds)
        ort = float(np.mean(ds)) if n else None
        OUT["rutbe_bazinda"][str(r_no)][ad] = dict(eslesen=es, n=n, oran=(es / n if n else None), ortalama_d=ort)
        parca.append(f"{es:2d}/{n:2d} ({100*es/n:5.1f}%) d={ort:+.2f}" if n else "  0/ 0 (-)      ")
    print(f"{r_no:5d} | {parca[0]:24s} | {parca[1]:24s} | {parca[2]:24s}")


# Yardımcı: küme + satırdan 224x224 görseli al
def goruntu_224(ad, r):
    im = ck.oku(r["yol"])
    return ck.karti_kes_224(im)[0] if ad == "f_deg" else im


# =====================================================================
# (3) ve (4) d>0 ve d<0 için 24'er rastgele kart görseli + detay JSON
# =====================================================================
poz_havuz, neg_havuz = [], []
for ad, rows in KUMELER.items():
    for r in rows:
        if r["grup"] == "sayili" and r["tahmin"] != "emin degil":
            d = int(r["n_blob"]) - RANK_SAYI[r["rank"]]
            if d > 0:
                poz_havuz.append((ad, r, d))
            elif d < 0:
                neg_havuz.append((ad, r, d))
print(f"\nHavuz büyüklükleri: d>0 toplam={len(poz_havuz)}, d<0 toplam={len(neg_havuz)}")

rng = random.Random(41)
sec_poz = rng.sample(poz_havuz, min(24, len(poz_havuz)))
sec_neg = rng.sample(neg_havuz, min(24, len(neg_havuz)))


def galeri_ciz(secim, dosya, baslik):
    bilgi = []
    sat = int(np.ceil(len(secim) / 6))
    plt.figure(figsize=(18, 3.2 * sat + 0.6))
    for i, (ad, r, d) in enumerate(secim):
        im = goruntu_224(ad, r)
        _, kt = ck.adaylari_bul(im)
        adaylar = ck.aday_filtrele(kt)
        sec = ck.grup_sec(adaylar)
        cz = im.copy()
        cv2.drawContours(cz, kt, -1, (255, 160, 0), 1)       # mavi: tüm ham konturlar
        cv2.drawContours(cz, adaylar, -1, (0, 255, 255), 1)  # sarı: filtreden geçen
        cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)        # yeşil: seçilen grup
        alanlar = [int(round(cv2.contourArea(c))) for c in sec]
        for c, a in zip(sec, alanlar):
            m = cv2.moments(c)
            if m["m00"] > 0:
                cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
                cv2.putText(cz, str(a), (max(0, cx - 14), max(10, cy)), 0, 0.30, (255, 255, 255), 2)
                cv2.putText(cz, str(a), (max(0, cx - 14), max(10, cy)), 0, 0.30, (0, 0, 0), 1)
        plt.subplot(sat, 6, i + 1)
        plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        r_no = RANK_SAYI[r["rank"]]
        plt.title(f"#{i+1} [{ad}] {r_no} {r['gercek'][:1].upper()}\nn={r['n_blob']} (d={d:+d}) aday:{len(adaylar)}", fontsize=7.5)
        plt.axis("off")
        bilgi.append(dict(no=i + 1, kume=ad, indeks=r["indeks"], rank=r_no, takim=r["gercek"],
                          n_blob=int(r["n_blob"]), d=d, n_ham=len(kt), n_aday=len(adaylar),
                          secilen_alanlar=sorted(alanlar), dosya=os.path.basename(r["yol"])))
    plt.suptitle(baslik)
    plt.savefig(os.path.join(CIKTI, dosya), dpi=110, bbox_inches="tight")
    plt.close()
    return bilgi


OUT["d_pozitif_24"] = galeri_ciz(sec_poz, "g2_f1_d_pozitif_24.png",
                                 "Faz 1 (3): d > 0 olan 24 rastgele kart (yeşil=seçilen grup+alan, sarı=diğer adaylar, mavi=ham)")
OUT["d_negatif_24"] = galeri_ciz(sec_neg, "g2_f1_d_negatif_24.png",
                                 "Faz 1 (4): d < 0 olan 24 rastgele kart (yeşil=seçilen grup+alan, sarı=diğer adaylar, mavi=ham)")

# =====================================================================
# (5) Köşe simgesi vs ana pip: alan oranı ve kenara uzaklık histogramları (AYAR + f_deg, eşik SEÇMEDEN)
# =====================================================================
kose_oran, merkez_oran, kose_kenar, merkez_kenar = [], [], [], []
for ad in ("AYAR", "f_deg"):
    for r in KUMELER[ad]:
        if r["grup"] != "sayili":
            continue
        im = goruntu_224(ad, r)
        if im is None:
            continue
        _, kt = ck.adaylari_bul(im)
        adaylar = ck.aday_filtrele(kt)
        if len(adaylar) < 2:
            continue
        alanlar = [cv2.contourArea(c) for c in adaylar]
        ref_alan = max(alanlar)   # referans: karttaki en büyük aday blob
        for c, a in zip(adaylar, alanlar):
            x, y, w, h = cv2.boundingRect(c)
            cx, cy = x + w / 2.0, y + h / 2.0
            # Kenara en yakın kenar mesafesi (224x224 üzerinde)
            kenar_d = min(x, y, 224 - (x + w), 224 - (y + h))
            # Kaba köşe bölgesi tanımı (sadece görselleştirme için): sol-üst veya sağ-alt x kenarına çok yakın
            kosede = (cx < 38 and cy < 85) or (cx > 186 and cy > 139) or (cx > 186 and cy < 85) or (cx < 38 and cy > 139)
            if kosede:
                kose_oran.append(a / ref_alan); kose_kenar.append(kenar_d)
            else:
                merkez_oran.append(a / ref_alan); merkez_kenar.append(kenar_d)

plt.figure(figsize=(13, 4.4))
plt.subplot(1, 2, 1)
plt.hist(merkez_oran, bins=25, range=(0, 1), alpha=0.55, color="tab:blue", label=f"merkez bölge adayları (n={len(merkez_oran)})")
plt.hist(kose_oran, bins=25, range=(0, 1), alpha=0.55, color="tab:red", label=f"köşe bölgesi adayları (n={len(kose_oran)})")
plt.xlabel("blob alanı / karttaki en büyük aday alanı"); plt.ylabel("adet")
plt.title("Alan oranı dağılımı (AYAR + f_deg sayılı kartlar)"); plt.legend(fontsize=8)
plt.subplot(1, 2, 2)
plt.hist(merkez_kenar, bins=25, range=(0, 100), alpha=0.55, color="tab:blue", label="merkez bölge")
plt.hist(kose_kenar, bins=25, range=(0, 100), alpha=0.55, color="tab:red", label="köşe bölgesi")
plt.xlabel("bbox'ın en yakın kart kenarına mesafesi (px)"); plt.ylabel("adet")
plt.title("Kenara yakınlık dağılımı (eşik seçilmedi)"); plt.legend(fontsize=8)
plt.suptitle("Faz 1 (5): Köşe simgesi vs ana pip ayrılabilirliği")
plt.savefig(os.path.join(CIKTI, "g2_f1_kose_vs_pip.png"), dpi=110, bbox_inches="tight")
plt.close()
OUT["kose_vs_pip"] = dict(
    kose_n=len(kose_oran), merkez_n=len(merkez_oran),
    kose_alan_oran_medyan=float(np.median(kose_oran)), merkez_alan_oran_medyan=float(np.median(merkez_oran)),
    kose_kenar_px_medyan=float(np.median(kose_kenar)), merkez_kenar_px_medyan=float(np.median(merkez_kenar)),
)
print(f"\n=== (5) Köşe vs Merkez (AYAR+f_deg sayılı) ===")
print("  köşe alan oranı medyan:", round(OUT["kose_vs_pip"]["kose_alan_oran_medyan"], 3),
      "| merkez:", round(OUT["kose_vs_pip"]["merkez_alan_oran_medyan"], 3))
print("  köşe kenar mesafesi medyan (px):", round(OUT["kose_vs_pip"]["kose_kenar_px_medyan"], 1),
      "| merkez:", round(OUT["kose_vs_pip"]["merkez_kenar_px_medyan"], 1))

# =====================================================================
# (6) Bağımsız sette spades'in "grup tutarsiz" 19 kartı
# =====================================================================
sp19 = [r for r in KUMELER["f_deg"] if r["gercek"] == "spades" and r["kaynak_veya_neden"] == "grup tutarsiz"]
print(f"\n=== (6) Bağımsız set spades 'grup tutarsiz' kartları: n={len(sp19)} ===")
sp19_bilgi = []
plt.figure(figsize=(17, 13))
for i, r in enumerate(sp19):
    im = goruntu_224("f_deg", r)
    _, kt = ck.adaylari_bul(im)
    adaylar = ck.aday_filtrele(kt)
    sec = ck.grup_sec(adaylar)
    alanlar = sorted([int(round(cv2.contourArea(c))) for c in sec])
    r_no = RANK_SAYI.get(r["rank"])
    d = (int(r["n_blob"]) - r_no) if r_no is not None else None
    cz = im.copy()
    cv2.drawContours(cz, adaylar, -1, (0, 255, 255), 1)
    cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
    plt.subplot(4, 5, i + 1)
    plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
    kod = re.search(r"cards-\[([A-Z0-9]+)\]-(\d+)", r["yol"]).group(0)
    plt.title(f"{kod[7:13]} ({r['rank']})\nn={r['n_blob']} d={d} cv={float(r['alan_cv']):.2f} s={float(r['sol_std']):.3f}", fontsize=7.5)
    plt.axis("off")
    sp19_bilgi.append(dict(indeks=r["indeks"], dosya=os.path.basename(r["yol"]), rank=r["rank"], grup=r["grup"],
                           n_blob=int(r["n_blob"]), d=d, alan_cv=float(r["alan_cv"]), sol_std=float(r["sol_std"]),
                           secilen_alanlar=alanlar))
    print(f"  #{r['indeks']:>3s} {os.path.basename(r['yol']):20s} rank={r['rank']:6s} n={r['n_blob']:>2s} d={str(d):>4s} "
          f"cv={float(r['alan_cv']):.3f} sol_std={float(r['sol_std']):.4f} alanlar={alanlar}")
plt.suptitle("Faz 1 (6): Bağımsız set spades 'grup tutarsiz' 19 kart (yeşil=seçilen grup, sarı=diğer adaylar)")
plt.savefig(os.path.join(CIKTI, "g2_f1_fdeg_spades_19.png"), dpi=110, bbox_inches="tight")
plt.close()
OUT["fdeg_spades_19"] = sp19_bilgi

# =====================================================================
# (8) Kendi kartlarım: 3 önişleme (dolgulu, kart-bul+gerdir, doğrudan 224x224 gerdir)
# =====================================================================
KLASOR = r"C:\Users\seyit\Desktop\kendi_kartlarim"
kendi3 = []
for t in ck.TAKIMLAR:
    alt = os.path.join(KLASOR, t)
    for ad in sorted(os.listdir(alt)):
        if not ad.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = ck.oku(os.path.join(alt, ad))
        im_dolgu = ck.kucult_dolgulu_224(img)
        kes, _, _, ynt, _ = ck.karti_kes_224(img)
        im_dogru = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        sat = dict(dosya=ad, gercek=t)
        for anahtar, im in (("dolgulu", im_dolgu), ("kart_bul_gerdir", kes), ("dogrudan_gerdir", im_dogru)):
            if im is None:
                sat[anahtar] = dict(tahmin="kart bulunamadi", kaynak=ynt, n_blob=None)
            else:
                tah, kay = ck.kart_tahmin(im)
                ro = ck.kart_ozellik(im)
                sat[anahtar] = dict(tahmin=tah, kaynak=kay, n_blob=(int(ro["n"]) if ro else 0))
        sat["_ims"] = (im_dolgu, kes, im_dogru)
        kendi3.append(sat)

print("\n=== (8) KENDİ KARTLARIM: 3 ÖNİŞLEME KARŞILAŞTIRMASI (n=5 <30, GÜVENİLMEZ) ===")
for k in kendi3:
    print(f"  {k['dosya']:16s} ({k['gercek']:8s}) | dolgu: {k['dolgulu']['tahmin']:9s} (n={k['dolgulu']['n_blob']}) "
          f"| kes+gerdir: {k['kart_bul_gerdir']['tahmin']:15s} (n={k['kart_bul_gerdir']['n_blob']}) "
          f"| doğrudan: {k['dogrudan_gerdir']['tahmin']:9s} (n={k['dogrudan_gerdir']['n_blob']})")
for anahtar in ("dolgulu", "kart_bul_gerdir", "dogrudan_gerdir"):
    kar = sum(1 for k in kendi3 if k[anahtar]["tahmin"] not in ("emin degil", "kart bulunamadi"))
    dog = sum(1 for k in kendi3 if k[anahtar]["tahmin"] == k["gercek"])
    print(f"  [{anahtar:16s}] karar {kar}/{len(kendi3)} | karar verilenlerde doğru {dog}/{kar} | uçtan uca {dog}/{len(kendi3)}")

N = len(kendi3)
plt.figure(figsize=(3.4 * N, 10.5))
for i, s in enumerate(kendi3):
    for row_i, (anahtar, im) in enumerate((("dolgulu", s["_ims"][0]), ("kart_bul_gerdir", s["_ims"][1]), ("dogrudan_gerdir", s["_ims"][2]))):
        plt.subplot(3, N, row_i * N + i + 1)
        if im is not None:
            cz = im.copy()
            _, kt = ck.adaylari_bul(im)
            cv2.drawContours(cz, ck.grup_sec(ck.aday_filtrele(kt)), -1, (0, 255, 0), 2)
            plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        plt.title(f"{s['dosya']} [{anahtar}]\nG:{s['gercek']} -> T:{s[anahtar]['tahmin']} (n={s[anahtar]['n_blob']})", fontsize=7.5)
        plt.axis("off")
plt.suptitle("Faz 1 (8): Kendi kartlarım — 3 önişleme (dolgulu | kart-bul+gerdir | doğrudan 224x224 gerdir)")
plt.savefig(os.path.join(CIKTI, "g_kendi_kartlarim_uc_onisleme.png"), dpi=110, bbox_inches="tight")
plt.close()

OUT["kendi_kartlarim_uc_onisleme"] = [{k: v for k, v in s.items() if k != "_ims"} for s in kendi3]
json.dump(OUT, open(os.path.join(CIKTI, "g2_faz1_teshis.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(OUT["kendi_kartlarim_uc_onisleme"], open(os.path.join(CIKTI, "sonuc_kendi_kartlarim_uc_onisleme.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nKaydedildi: ciktilar/g2_faz1_teshis.json ve tüm Faz 1 grafikleri.")

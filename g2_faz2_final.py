"""
AŞAMA g2 — FAZ 2 FİNAL DEĞERLENDİRME: Kaggle TEST (260) ve bağımsız f_deg (156) — TEK SEFER.
ESIKLER, KART_BULMA ve ESIKLER_RUTBE (v2) DONMUŞTUR; hiçbir değişiklik yapılmaz.
Çıktılar:
  - ciktilar/g2_f2_final_sonuc.json
  - ciktilar/kartlar_rutbe_test.csv, ciktilar/kartlar_rutbe_f_deg.csv
  - ciktilar/g2_f2_test_karisiklik.png, ciktilar/g2_f2_fdeg_karisiklik.png
  - ciktilar/g2_f2_test_rutbe_bar.png, ciktilar/g2_f2_fdeg_rutbe_bar.png
  - ciktilar/g2_f2_demo_20kart.png, ciktilar/g2_f2_yanlis_6kart.png
"""
import os, csv, json, re, random, pickle
from collections import Counter, defaultdict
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
TAKIM_TR = {"hearts": "Kupa", "diamonds": "Karo", "spades": "Maça", "clubs": "Sinek"}


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [m - h, m + h]


def metrik_w(k, n):
    lo, hi = wilson(k, n)
    return dict(k=int(k), n=int(n), oran=(k / n if n else None), wilson=[lo, hi], guvenilmez=bool(n < 30))


def tr_etiket(takim, rutbe):
    # Türkçe tam kart yazımı: "Kupa 7", "Sinek As", "Maça (resim kartı)", "Karo emin değil"
    t_tr = TAKIM_TR.get(takim, "Takım emin değil")
    if rutbe == "A":
        r_tr = "As"
    elif rutbe == "RESIM":
        r_tr = "(resim kartı)"
    elif rutbe == "rutbe emin degil":
        r_tr = "emin değil"
    else:
        r_tr = rutbe
    if takim == "emin degil" and rutbe == "rutbe emin degil":
        return "Emin değil"
    return f"{t_tr} {r_tr}"


def csv_oku(ad):
    with open(os.path.join(CIKTI, ad), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


gorulen = json.load(open(os.path.join(CIKTI, "g2_faz1_gorulen.json"), encoding="utf-8"))
GOR_TEST = set(gorulen["TEST_indeksler"])
GOR_FDEG = set(gorulen["f_deg_indeksler"])


# =====================================================================
# 1) TEST (260) ve f_deg (156) üzerinde TEK SEFER çalıştır (önbellekli)
# =====================================================================
def calistir_bir_kez(csv_ad, fdeg_mi, cache_ad):
    cache_yol = os.path.join(CIKTI, cache_ad)
    if os.path.exists(cache_yol):
        print(f"Önbellekten okundu: {cache_ad}")
        return pickle.load(open(cache_yol, "rb"))
    rows = csv_oku(csv_ad)
    sonuc = []
    for r in rows:
        im = ck.oku(r["yol"])
        if fdeg_mi:
            im = ck.karti_kes_224(im)[0]
        r_tah, r_ned, det = rb.rutbe_tahmin(im)
        # Mekanizma kontrolü için (f_deg): (a) kapamasız 3x3 vs (c) eski 5x5 n_blob sayısı
        n_a = n_c = None
        if fdeg_mi and r["grup"] == "sayili":
            _, ada = rb.rutbe_adaylari_bul(im, "a_kapamasiz_3x3_ac")
            _, adc = rb.rutbe_adaylari_bul(im, "c_eski_5x5_kapa")
            n_a = len(ck.grup_sec(ada))
            n_c = len(ck.grup_sec(adc))
        sonuc.append(dict(
            indeks=int(r["indeks"]), yol=r["yol"], dosya=os.path.basename(r["yol"]),
            gercek_takim=r["gercek"], rank=r["rank"], gercek_rutbe=rb.RANK_ETIKET[r["rank"]],
            grup=r["grup"],
            tahmin_takim=r["tahmin"], takim_kaynak=r["kaynak_veya_neden"],
            tahmin_rutbe=r_tah, rutbe_neden=r_ned,
            n_rutbe=int(det["n"]), kenar_yog=float(det["kenar_yog"]),
            med_alan=float(det["med_alan"]), alan_cv=float(det["alan_cv"]),
            n_a_morf=n_a, n_c_morf=n_c,
        ))
    pickle.dump(sonuc, open(cache_yol, "wb"))
    print(f"Tek sefer çalıştırıldı ve kaydedildi: {cache_ad} ({len(sonuc)} kart)")
    return sonuc


res_test = calistir_bir_kez("kartlar_test.csv", False, "g2_f2_test_cache.pkl")
res_fdeg = calistir_bir_kez("kartlar_f_deg.csv", True, "g2_f2_fdeg_cache.pkl")


# CSV kaydet
def csv_yaz(kayitlar, ad):
    alanlar = ["indeks", "dosya", "gercek_takim", "gercek_rutbe", "grup",
               "tahmin_takim", "takim_kaynak", "tahmin_rutbe", "rutbe_neden",
               "n_rutbe", "kenar_yog", "med_alan", "alan_cv"]
    with open(os.path.join(CIKTI, ad), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader(); w.writerows(kayitlar)


csv_yaz(res_test, "kartlar_rutbe_test.csv")
csv_yaz(res_fdeg, "kartlar_rutbe_f_deg.csv")


# =====================================================================
# 2) Rütbe + Tam Kart metrik fonksiyonları
# =====================================================================
def rutbe_ozet(alt):
    N = len(alt)
    kar = [x for x in alt if x["tahmin_rutbe"] != "rutbe emin degil"]
    dog = [x for x in kar if x["tahmin_rutbe"] == x["gercek_rutbe"]]
    pm1 = sum(1 for x in kar if x["grup"] == "sayili" and x["tahmin_rutbe"] in SAYILI_S
              and abs(int(x["tahmin_rutbe"]) - int(x["gercek_rutbe"])) <= 1)
    say_kar_n = sum(1 for x in kar if x["grup"] == "sayili")
    return dict(
        kapsama=metrik_w(len(kar), N),
        dogruluk=metrik_w(len(dog), len(kar)),
        uctan_uca=metrik_w(len(dog), N),
        sayili_pm1=metrik_w(pm1, say_kar_n) if say_kar_n else None,
    )


def tam_kart_ozet(alt):
    N = len(alt)
    ikisi_karar = [x for x in alt if x["tahmin_takim"] != "emin degil" and x["tahmin_rutbe"] != "rutbe emin degil"]
    ikisi_dogru = [x for x in ikisi_karar if x["tahmin_takim"] == x["gercek_takim"] and x["tahmin_rutbe"] == x["gercek_rutbe"]]
    kismi = [x for x in alt if
             (x["tahmin_takim"] == x["gercek_takim"] and x["tahmin_rutbe"] == "rutbe emin degil") or
             (x["tahmin_takim"] == "emin degil" and x["tahmin_rutbe"] == x["gercek_rutbe"])]
    return dict(
        i_ikisi_karar_kapsama=metrik_w(len(ikisi_karar), N),
        i_ikisi_dogru_kararda=metrik_w(len(ikisi_dogru), len(ikisi_karar)),
        ii_kismi_dogru=metrik_w(len(kismi), N),
        iii_uctan_uca=metrik_w(len(ikisi_dogru), N),
    )


def bolum_rapor(kayitlar, gor_set, ad, onek):
    gorulmemis = [x for x in kayitlar if x["indeks"] not in gor_set]
    rap = {}
    for bol_ad, alt in (("tumu", kayitlar), ("gorulmemis", gorulmemis)):
        rap[bol_ad] = dict(
            N=len(alt),
            rutbe=dict(
                genel=rutbe_ozet(alt),
                sayili=rutbe_ozet([x for x in alt if x["grup"] == "sayili"]),
                as_=rutbe_ozet([x for x in alt if x["grup"] == "as"]),
                resim=rutbe_ozet([x for x in alt if x["grup"] == "resim"]),
                sinif={s: rutbe_ozet([x for x in alt if x["gercek_rutbe"] == s]) for s in SINIFLAR},
            ),
            tam_kart=dict(
                genel=tam_kart_ozet(alt),
                sayili=tam_kart_ozet([x for x in alt if x["grup"] == "sayili"]),
                as_=tam_kart_ozet([x for x in alt if x["grup"] == "as"]),
                resim=tam_kart_ozet([x for x in alt if x["grup"] == "resim"]),
            ),
            nedenler=dict(Counter(x["rutbe_neden"] for x in alt if x["tahmin_rutbe"] == "rutbe emin degil")),
        )

    # Karışıklık matrisi + sınıf bazında bar (ana sonuç = tümü, başlıkta görülmemiş sayısı da belirtilir)
    M = np.zeros((len(SINIFLAR), len(SINIFLAR) + 1), int)
    for x in kayitlar:
        i = SINIFLAR.index(x["gercek_rutbe"])
        j = SINIFLAR.index(x["tahmin_rutbe"]) if x["tahmin_rutbe"] in SINIFLAR else len(SINIFLAR)
        M[i, j] += 1
    rap["karisiklik_tumu"] = dict(satirlar=SINIFLAR, sutunlar=SINIFLAR + ["karar yok"], matris=M.tolist())

    plt.figure(figsize=(10.5, 7.2))
    plt.imshow(M, cmap="Blues")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] > 0:
                plt.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                         color="white" if M[i, j] > M.max() / 2 else "black")
    plt.xticks(range(len(SINIFLAR) + 1), SINIFLAR + ["karar yok"], rotation=30)
    plt.yticks(range(len(SINIFLAR)), SINIFLAR)
    plt.xlabel("tahmin"); plt.ylabel("gerçek"); plt.title(f"{ad}: 11 sınıflı rütbe karışıklık matrisi (N={len(kayitlar)})")
    plt.savefig(os.path.join(CIKTI, f"g2_f2_{onek}_karisiklik.png"), dpi=110, bbox_inches="tight")
    plt.close()

    # Rütbe bazında bar (karar verilenlerde ve uçtan uca)
    x_pos = np.arange(len(SINIFLAR)); w = 0.38
    d1 = [100 * (rap["tumu"]["rutbe"]["sinif"][s]["dogruluk"]["oran"] or 0) for s in SINIFLAR]
    d2 = [100 * (rap["tumu"]["rutbe"]["sinif"][s]["uctan_uca"]["oran"] or 0) for s in SINIFLAR]
    plt.figure(figsize=(11, 4.4))
    plt.bar(x_pos - w / 2, d1, w, label="karar verilenlerde doğruluk", color="tab:green")
    plt.bar(x_pos + w / 2, d2, w, label="uçtan uca doğruluk", color="tab:gray")
    for i in range(len(SINIFLAR)):
        m = rap["tumu"]["rutbe"]["sinif"][SINIFLAR[i]]
        plt.text(x_pos[i] - w / 2, d1[i] + 1, f"{d1[i]:.0f}", ha="center", fontsize=7)
        plt.text(x_pos[i], 3, f"{m['dogruluk']['n']}/{m['kapsama']['n']}", ha="center", fontsize=6.5, color="white")
    plt.xticks(x_pos, SINIFLAR); plt.ylim(0, 108); plt.ylabel("%")
    plt.title(f"{ad}: rütbe bazında doğruluk (alt sayı: karar/kart)"); plt.legend(fontsize=8)
    plt.savefig(os.path.join(CIKTI, f"g2_f2_{onek}_rutbe_bar.png"), dpi=110, bbox_inches="tight")
    plt.close()
    return rap


R_TEST = bolum_rapor(res_test, GOR_TEST, "Kaggle TEST", "test")
R_FDEG = bolum_rapor(res_fdeg, GOR_FDEG, "Bağımsız f_deg", "fdeg")


# =====================================================================
# 3) f_deg KART DÜZEYİ (52 kart, 2-4 fotoğraf çoğunluk oyu) — rütbe ve tam kart
# =====================================================================
kart_grup = defaultdict(list)
for x in res_fdeg:
    kod = re.search(r"cards-\[([A-Z0-9]+)\]-(\d+)", x["dosya"]).group(1)
    kart_grup[kod].append(x)

kr_kar = kr_dog = tk_kar = tk_dog = tk_kismi = 0
for kod, rows in sorted(kart_grup.items()):
    gt, gr = rows[0]["gercek_takim"], rows[0]["gercek_rutbe"]
    # Takım çoğunluk oyu
    tt = [x["tahmin_takim"] for x in rows if x["tahmin_takim"] != "emin degil"]
    ct = Counter(tt).most_common()
    t_oy = ct[0][0] if (ct and (len(ct) == 1 or ct[0][1] > ct[1][1])) else "emin degil"
    # Rütbe çoğunluk oyu
    tr = [x["tahmin_rutbe"] for x in rows if x["tahmin_rutbe"] != "rutbe emin degil"]
    cr = Counter(tr).most_common()
    r_oy = cr[0][0] if (cr and (len(cr) == 1 or cr[0][1] > cr[1][1])) else "rutbe emin degil"
    if r_oy != "rutbe emin degil":
        kr_kar += 1; kr_dog += int(r_oy == gr)
    if t_oy != "emin degil" and r_oy != "rutbe emin degil":
        tk_kar += 1; tk_dog += int(t_oy == gt and r_oy == gr)
    elif (t_oy == gt and r_oy == "rutbe emin degil") or (t_oy == "emin degil" and r_oy == gr):
        tk_kismi += 1

N_K = len(kart_grup)
FDEG_KART = dict(
    N=N_K,
    rutbe=dict(kapsama=metrik_w(kr_kar, N_K), dogruluk=metrik_w(kr_dog, kr_kar), uctan_uca=metrik_w(kr_dog, N_K)),
    tam_kart=dict(i_kapsama=metrik_w(tk_kar, N_K), i_dogruluk=metrik_w(tk_dog, tk_kar),
                  ii_kismi=metrik_w(tk_kismi, N_K), iii_uctan_uca=metrik_w(tk_dog, N_K)),
)


# =====================================================================
# 4) HATA ANALİZİ (sayılarla)
# =====================================================================
def hata_analizi(kayitlar, ad):
    say_resim = [x for x in kayitlar if x["grup"] == "sayili" and x["tahmin_rutbe"] == "RESIM"]
    a23_yok = {}
    for s in ("A", "2", "3"):
        alt = [x for x in kayitlar if x["gercek_rutbe"] == s]
        yok = [x for x in alt if x["tahmin_rutbe"] == "rutbe emin degil"]
        a23_yok[s] = dict(kart=len(alt), yok=len(yok), nedenler=dict(Counter(x["rutbe_neden"] for x in yok)))
    karisma = Counter((x["gercek_rutbe"], x["tahmin_rutbe"]) for x in kayitlar
                      if x["tahmin_rutbe"] != "rutbe emin degil" and x["tahmin_rutbe"] != x["gercek_rutbe"])
    return dict(
        ad=ad,
        sayili_yanlis_RESIM=dict(adet=len(say_resim),
                                 medyan_kenar_yog=(float(np.median([x["kenar_yog"] for x in say_resim])) if say_resim else None)),
        a23_karar_yok=a23_yok,
        en_sik_karismalar=[(f"{k[0]}->{k[1]}", v) for k, v in karisma.most_common(10)],
    )


HATA = dict(TEST=hata_analizi(res_test, "TEST"), f_deg=hata_analizi(res_fdeg, "f_deg"))

# f_deg mekanizma kontrolü tekrarı (sayılı 108 kartta (a) kapamasız 3x3 vs (c) eski 5x5)
RANK_SAYI = {str(i): i for i in range(2, 11)}
f_say = [x for x in res_fdeg if x["grup"] == "sayili"]
es_a = sum(1 for x in f_say if x["n_a_morf"] == RANK_SAYI[x["gercek_rutbe"]])
es_c = sum(1 for x in f_say if x["n_c_morf"] == RANK_SAYI[x["gercek_rutbe"]])
FDEG_MEK = dict(N=len(f_say), a_kapamasiz_3x3=es_a, c_eski_5x5=es_c,
                oran_a=es_a / len(f_say), oran_c=es_c / len(f_say))


# =====================================================================
# 5) DEMO: 20 rastgele kart (sabit seed, cherry-pick YOK) + 6 yanlış paneli
# =====================================================================
# 10 TEST + 10 f_deg (tamamen rastgele, seed=77)
rng = random.Random(77)
demo20 = [("TEST", x) for x in rng.sample(res_test, 10)] + [("f_deg", x) for x in rng.sample(res_fdeg, 10)]
plt.figure(figsize=(16, 13))
for i, (km, x) in enumerate(demo20):
    im = ck.oku(x["yol"])
    if km == "f_deg":
        im = ck.karti_kes_224(im)[0]
    _, ad = rb.rutbe_adaylari_bul(im)
    sec = rb.kose_ayikla(ck.grup_sec(ad))
    cz = im.copy()
    cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
    t_ok = x["tahmin_takim"] == x["gercek_takim"]
    r_ok = x["tahmin_rutbe"] == x["gercek_rutbe"]
    durum = "TAM" if (t_ok and r_ok) else ("YOK" if (x["tahmin_takim"] == "emin degil" or x["tahmin_rutbe"] == "rutbe emin degil") else "YANLIŞ")
    renk_t = "green" if durum == "TAM" else ("darkorange" if durum == "YOK" else "red")
    plt.subplot(4, 5, i + 1)
    plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
    plt.title(f"[{km}] {tr_etiket(x['tahmin_takim'], x['tahmin_rutbe'])}\nG:{TAKIM_TR[x['gercek_takim']]} {x['gercek_rutbe']} | n={x['n_rutbe']} ({durum})",
              fontsize=7.5, color=renk_t)
    plt.axis("off")
plt.suptitle("Faz 2 Demo: 20 rastgele kart (10 TEST + 10 f_deg, seed=77, cherry-pick yok; yeşil=TAM, turuncu=emin değil, kırmızı=YANLIŞ)")
plt.savefig(os.path.join(CIKTI, "g2_f2_demo_20kart.png"), dpi=110, bbox_inches="tight")
plt.close()

# 6 yanlış rütbe örneği ayrı panelde (TEST'ten rastgele 6 yanlış rütbe kararı, seed=79)
yanlis_r = [x for x in res_test if x["tahmin_rutbe"] != "rutbe emin degil" and x["tahmin_rutbe"] != x["gercek_rutbe"]]
sec6 = random.Random(79).sample(yanlis_r, min(6, len(yanlis_r)))
plt.figure(figsize=(15, 7.2))
for i, x in enumerate(sec6):
    im = ck.oku(x["yol"])
    _, ad = rb.rutbe_adaylari_bul(im)
    sec = rb.kose_ayikla(ck.grup_sec(ad))
    cz = im.copy()
    cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)
    plt.subplot(2, 3, i + 1)
    plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
    plt.title(f"TEST #{x['indeks']} G:{TAKIM_TR[x['gercek_takim']]} {x['gercek_rutbe']} -> T:{x['tahmin_rutbe']}\n"
              f"n={x['n_rutbe']} kenar={x['kenar_yog']:.3f} cv={x['alan_cv']:.2f} ({x['rutbe_neden']})", fontsize=8)
    plt.axis("off")
plt.suptitle("Faz 2: TEST'te yanlış rütbe tahmini alan 6 rastgele örnek (seed=79)")
plt.savefig(os.path.join(CIKTI, "g2_f2_yanlis_6kart.png"), dpi=110, bbox_inches="tight")
plt.close()

# =====================================================================
# 6) Ekrana özet + JSON kaydet
# =====================================================================
def fmt(m):
    if m is None or m["n"] == 0: return "-"
    return f"{100*m['oran']:5.2f}% [{100*m['wilson'][0]:4.1f}-{100*m['wilson'][1]:4.1f}] ({m['k']}/{m['n']}){'*' if m['guvenilmez'] else ''}"


for ad, R in (("Kaggle TEST", R_TEST), ("Bağımsız f_deg", R_FDEG)):
    print(f"\n================ {ad} ================")
    for bol in ("tumu", "gorulmemis"):
        b = R[bol]
        print(f"  --- {bol.upper()} (N={b['N']}) ---")
        for g in ("genel", "sayili", "as_", "resim"):
            r = b["rutbe"][g]
            print(f"    RÜTBE {g:7s} | kap {fmt(r['kapsama']):28s} | dog {fmt(r['dogruluk']):28s} | uct {fmt(r['uctan_uca'])}")
        print(f"    RÜTBE sayılı ±1: {fmt(b['rutbe']['sayili']['sayili_pm1'])}")
        for g in ("genel", "sayili", "as_", "resim"):
            tk = b["tam_kart"][g]
            print(f"    TAM   {g:7s} | (i)kap {fmt(tk['i_ikisi_karar_kapsama']):26s} | (i)dog {fmt(tk['i_ikisi_dogru_kararda']):26s} | (ii)kismi {fmt(tk['ii_kismi_dogru']):24s} | (iii)uct {fmt(tk['iii_uctan_uca'])}")

print(f"\n=== f_deg KART DÜZEYİ (N={FDEG_KART['N']} kart) ===")
print("  RÜTBE   :", fmt(FDEG_KART["rutbe"]["kapsama"]), "|", fmt(FDEG_KART["rutbe"]["dogruluk"]), "|", fmt(FDEG_KART["rutbe"]["uctan_uca"]))
print("  TAM KART: (i)kap", fmt(FDEG_KART["tam_kart"]["i_kapsama"]), "| (i)dog", fmt(FDEG_KART["tam_kart"]["i_dogruluk"]),
      "| (ii)kismi", fmt(FDEG_KART["tam_kart"]["ii_kismi"]), "| (iii)uct", fmt(FDEG_KART["tam_kart"]["iii_uctan_uca"]))

print(f"\n=== f_deg MEKANİZMA TEKRARI (sayılı N={FDEG_MEK['N']}) ===")
print(f"  (a) kapamasız 3x3: {FDEG_MEK['a_kapamasiz_3x3']}/{FDEG_MEK['N']} (%{100*FDEG_MEK['oran_a']:.2f}) | (c) eski 5x5: {FDEG_MEK['c_eski_5x5']}/{FDEG_MEK['N']} (%{100*FDEG_MEK['oran_c']:.2f})")

print("\n=== HATA ANALİZİ ===")
for k, v in HATA.items():
    print(f"  [{k}] sayılı->RESIM: {v['sayili_yanlis_RESIM']} | en sık karışmalar: {v['en_sik_karismalar'][:6]}")
    print(f"       A/2/3 karar yok: {v['a23_karar_yok']}")

SON = dict(TEST=R_TEST, f_deg=R_FDEG, f_deg_kart_duzeyi=FDEG_KART, f_deg_mekanizma=FDEG_MEK, hata_analizi=HATA)
json.dump(SON, open(os.path.join(CIKTI, "g2_f2_final_sonuc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nKaydedildi: ciktilar/g2_f2_final_sonuc.json ve tüm CSV/PNG dosyaları.")

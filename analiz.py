"""
Sonuç analizi (kodu/pipeline'ı DEĞİŞTİRMEZ): ciktilar/ altındaki kartlar_*.csv dosyalarını okuyup
(a) karar verilmeme nedeni tablosu, (b) hearts hata listesi, (c) kart düzeyi sonuç (bağımsız set),
(d) Wilson %95 güven aralıkları, (e) pip sayısı n ile gerçek rütbe eşleşmesi hesaplar.
Çıktı: ciktilar/analiz_sonuclari.json ve ciktilar/analiz_*.csv
Kullanım: python analiz.py
"""
import csv, json, os, re
from collections import Counter, defaultdict

CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar")
TAKIMLAR = ["hearts", "diamonds", "spades", "clubs"]
GRUPLAR = ["sayili", "as", "resim"]
NEDENLER = ["aday yok", "grup tutarsiz", "tek blob (sart saglanmadi)"]
RANK_SAYI = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
KUMELER = {"valid": "kartlar_valid.csv", "test": "kartlar_test.csv", "f_deg": "kartlar_f_deg.csv"}


def oku(ad):
    with open(os.path.join(CIKTI, ad), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (m - h, m + h)


def ci_satiri(ad, k, n):
    lo, hi = wilson(k, n)
    return dict(ad=ad, k=k, n=n, oran=(k / n if n else None), lo=lo, hi=hi, guvenilmez=n < 30)


def karar_var(r):
    return r["tahmin"] != "emin degil"


def dogru(r):
    return r["tahmin"] == r["gercek"]


D = {k: oku(v) for k, v in KUMELER.items()}
SONUC = {}

# ---------------------------------------------------------------- (a) neden tablosu
print("=== (a) KARAR VERİLMEME NEDENİ: takım x neden ===")
SONUC["a_neden_tablosu"] = {}
for ad, rows in D.items():
    tablo = {}
    for t in TAKIMLAR:
        rt = [r for r in rows if r["gercek"] == t]
        yok = [r for r in rt if not karar_var(r)]
        c = Counter(r["kaynak_veya_neden"] for r in yok)
        tablo[t] = dict(kart=len(rt), karar_yok=len(yok), kapsama=(len(rt) - len(yok)) / len(rt),
                        **{n: c.get(n, 0) for n in NEDENLER})
    SONUC["a_neden_tablosu"][ad] = tablo
    print(f"\n[{ad}]  {'takım':9s} kart karar_yok kapsama | " + " | ".join(NEDENLER))
    for t in TAKIMLAR:
        x = tablo[t]
        print(f"        {t:9s} {x['kart']:4d} {x['karar_yok']:9d} {100*x['kapsama']:6.2f}% | " + " | ".join(f"{x[n]:3d}" for n in NEDENLER))
    with open(os.path.join(CIKTI, f"analiz_neden_{ad}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["takim", "kart", "karar_yok", "kapsama"] + NEDENLER)
        for t in TAKIMLAR:
            x = tablo[t]; w.writerow([t, x["kart"], x["karar_yok"], x["kapsama"]] + [x[n] for n in NEDENLER])

# spades (bağımsız) için betimleyici karşılaştırma (neden çıkarımı YAPMAZ, sadece ölçülen değerler)
print("\n[f_deg spades] karar verilen / verilmeyen kartların rank grubu ve ölçülen güven değerleri:")
sp = [r for r in D["f_deg"] if r["gercek"] == "spades"]
bet = {}
for etiket, alt in (("karar_verilen", [r for r in sp if karar_var(r)]), ("karar_verilmeyen", [r for r in sp if not karar_var(r)])):
    cg = Counter(r["grup"] for r in alt)
    ac = sorted(float(r["alan_cv"]) for r in alt if int(r["n_blob"]) >= 2)
    ss = sorted(float(r["sol_std"]) for r in alt if int(r["n_blob"]) >= 2)
    med = lambda v: (v[len(v) // 2] if v else None)
    bet[etiket] = dict(n=len(alt), grup=dict(cg), n_blob_dagilimi=dict(Counter(int(r["n_blob"]) for r in alt)),
                       medyan_alan_cv=med(ac), medyan_sol_std=med(ss))
    print(f"  {etiket:17s} n={len(alt):2d} grup={dict(cg)} n_blob={dict(sorted(Counter(int(r['n_blob']) for r in alt).items()))} "
          f"medyan alan_cv={med(ac)} sol_std={med(ss)}")
SONUC["a_f_deg_spades_betimleyici"] = bet

# ---------------------------------------------------------------- (b) hearts / Kaggle TEST
print("\n=== (b) KAGGLE TEST: hearts ===")
T = D["test"]
etiket = json.load(open(os.path.join(CIKTI, "hata_etiket_test.json"), encoding="utf-8"))
mat = {t: Counter(r["tahmin"] for r in T if r["gercek"] == t) for t in TAKIMLAR}
print("karışıklık satırları (gerçek -> tahmin sayıları):")
for t in TAKIMLAR:
    print(f"  {t:9s}", dict(mat[t]))
yanlis_h = [r for r in T if r["gercek"] == "hearts" and karar_var(r) and not dogru(r)]
liste = []
for r in yanlis_h:
    e = etiket.get(r["indeks"], {})
    liste.append(dict(indeks=int(r["indeks"]), rank=r["rank"], grup=r["grup"], tahmin=r["tahmin"], n_blob=int(r["n_blob"]),
                      elle_kategori=e.get("kategori"), neden=e.get("neden")))
    print(f"  #{r['indeks']:>3s} {r['rank']:6s} ({r['grup']:6s}) -> {r['tahmin']:9s} n_blob={r['n_blob']:>2s} | {e.get('kategori')} | {e.get('neden')}")
tum_yanlis = Counter(r["gercek"] for r in T if karar_var(r) and not dogru(r))
print("takım başına yanlış karar sayısı:", dict(tum_yanlis))
hg = Counter(r["grup"] for r in yanlis_h)
print("hearts yanlışlarının rank grubu:", dict(hg), "| renk hatası (kırmızı->siyah):",
      sum(1 for r in yanlis_h if r["tahmin"] in ("spades", "clubs")), "| çift içi (hearts->diamonds):",
      sum(1 for r in yanlis_h if r["tahmin"] == "diamonds"))
print("hearts karar verilmeyen:", sum(1 for r in T if r["gercek"] == "hearts" and not karar_var(r)),
      "| nedenleri:", dict(Counter(r["kaynak_veya_neden"] for r in T if r["gercek"] == "hearts" and not karar_var(r))))
print("hearts rank grubu dağılımı (65 kart):", dict(Counter(r["grup"] for r in T if r["gercek"] == "hearts")),
      "| diğer takımlar:", {t: dict(Counter(r["grup"] for r in T if r["gercek"] == t)) for t in TAKIMLAR[1:]})
SONUC["b_hearts_test"] = dict(karisiklik=mat["hearts"], yanlis_listesi=liste, takim_yanlis_sayilari=dict(tum_yanlis))

# ---------------------------------------------------------------- (c) kart düzeyi (bağımsız set)
print("\n=== (c) BAĞIMSIZ SET: KART DÜZEYİ ===")
kartlar = defaultdict(list)
for r in D["f_deg"]:
    kod = re.search(r"cards-\[([A-Z0-9]+)\]-(\d+)", r["yol"]).group(1)
    kartlar[kod].append(r)
n_kart = len(kartlar)
fotolar = Counter(len(v) for v in kartlar.values())
print(f"farklı kart: {n_kart}, kart başına DEĞERLENDİRME fotoğrafı dağılımı: {dict(sorted(fotolar.items()))}")
karar_k = dogru_k = tutarli = cok_foto = beraberlik = 0
satirlar = []
for kod, rows in sorted(kartlar.items()):
    gercek = rows[0]["gercek"]
    tah = [r["tahmin"] for r in rows if karar_var(r)]
    if not tah:
        satirlar.append((kod, gercek, "karar yok", len(rows), 0)); continue
    c = Counter(tah).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        beraberlik += 1
        satirlar.append((kod, gercek, "beraberlik", len(rows), len(tah))); continue
    oy = c[0][0]
    karar_k += 1; dogru_k += int(oy == gercek)
    if len(tah) >= 2:
        cok_foto += 1; tutarli += int(len(set(tah)) == 1)
    satirlar.append((kod, gercek, oy, len(rows), len(tah)))
print(f"kart düzeyi karar (çoğunluk oyu, beraberlik=karar yok): {karar_k}/{n_kart} (beraberlik: {beraberlik})")
print(f"kart düzeyi karar verilenlerde doğruluk: {dogru_k}/{karar_k}; uçtan uca: {dogru_k}/{n_kart}")
print(f"en az 2 fotoğrafında karar çıkan kartlarda tutarlılık (tüm kararlar aynı): {tutarli}/{cok_foto}")
yanlis_kart = [s for s in satirlar if s[2] not in ("karar yok", "beraberlik") and s[2] != s[1]]
print("kart düzeyinde yanlış:", [(s[0], s[1], s[2]) for s in yanlis_kart])
SONUC["c_kart_duzeyi"] = dict(kart=n_kart, foto_dagilimi=dict(fotolar), karar=karar_k, beraberlik=beraberlik, dogru=dogru_k,
                              tutarli=tutarli, cok_fotoli_karar=cok_foto, yanlis=[list(s) for s in yanlis_kart])
with open(os.path.join(CIKTI, "analiz_kart_duzeyi_f_deg.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["kart_kodu", "gercek", "kart_karari", "foto_sayisi", "karar_verilen_foto"]); w.writerows(satirlar)

# ---------------------------------------------------------------- (d) Wilson aralıkları
print("\n=== (d) WILSON %95 GÜVEN ARALIKLARI ===")
CI = []
for ad, rows in D.items():
    def ekle(etiket, alt):
        N = len(alt); K = sum(1 for r in alt if karar_var(r)); Dg = sum(1 for r in alt if karar_var(r) and dogru(r))
        CI.append(dict(kume=ad, grup=etiket, kapsama=ci_satiri("kapsama", K, N), dogruluk=ci_satiri("dogruluk", Dg, K),
                       uctan_uca=ci_satiri("uctan_uca", Dg, N)))
    ekle("GENEL", rows)
    for g in GRUPLAR:
        ekle("grup:" + g, [r for r in rows if r["grup"] == g])
    for kay in (">=2 blob", "tek blob"):
        alt = [r for r in rows if r["kaynak_veya_neden"] == kay]       # karar verilen kartlar
        N = len(rows); K = len(alt); Dg = sum(1 for r in alt if dogru(r))
        CI.append(dict(kume=ad, grup="kaynak:" + kay, kapsama=ci_satiri("kapsama", K, N), dogruluk=ci_satiri("dogruluk", Dg, K),
                       uctan_uca=ci_satiri("uctan_uca", Dg, N)))
    for t in TAKIMLAR:
        ekle("takim:" + t, [r for r in rows if r["gercek"] == t])
# kart düzeyi
CI.append(dict(kume="f_deg_kart_duzeyi", grup="GENEL(52 kart)", kapsama=ci_satiri("kapsama", karar_k, n_kart),
               dogruluk=ci_satiri("dogruluk", dogru_k, karar_k), uctan_uca=ci_satiri("uctan_uca", dogru_k, n_kart)))


def fmt(x):
    if x["n"] == 0:
        return "   -   "
    return f"{100*x['oran']:6.2f}% [{100*x['lo']:5.1f}-{100*x['hi']:5.1f}] ({x['k']}/{x['n']}){'*' if x['guvenilmez'] else ' '}"


print("(* = n<30, GÜVENİLMEZ)")
for c in CI:
    print(f"{c['kume']:18s} {c['grup']:22s} kapsama {fmt(c['kapsama']):38s} doğruluk {fmt(c['dogruluk']):38s} uçtan uca {fmt(c['uctan_uca'])}")
SONUC["d_wilson"] = CI
with open(os.path.join(CIKTI, "analiz_guven_araliklari.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["kume", "grup", "olcut", "k", "n", "oran", "wilson_alt", "wilson_ust", "guvenilmez_n<30"])
    for c in CI:
        for olcut in ("kapsama", "dogruluk", "uctan_uca"):
            x = c[olcut]; w.writerow([c["kume"], c["grup"], olcut, x["k"], x["n"], x["oran"], x["lo"], x["hi"], x["guvenilmez"]])

# ---------------------------------------------------------------- (e) pip sayısı n ile rütbe eşleşmesi
print("\n=== (e) SAYILI KARTLARDA pip sayısı (n_blob) == gerçek rütbe? (sadece karar verilen kartlar) ===")
SONUC["e_pip_sayisi"] = {}
for ad in ("test", "f_deg"):
    alt = [r for r in D[ad] if r["grup"] == "sayili" and karar_var(r)]
    es = sum(1 for r in alt if int(r["n_blob"]) == RANK_SAYI[r["rank"]])
    fark = Counter(int(r["n_blob"]) - RANK_SAYI[r["rank"]] for r in alt)
    lo, hi = wilson(es, len(alt))
    print(f"[{ad}] eşleşen {es}/{len(alt)} = {100*es/len(alt):.2f}% (Wilson {100*lo:.1f}-{100*hi:.1f}) | (n_blob - gerçek rütbe) dağılımı: {dict(sorted(fark.items()))}")
    SONUC["e_pip_sayisi"][ad] = dict(eslesen=es, toplam=len(alt), oran=es / len(alt), wilson=[lo, hi], fark_dagilimi=dict(sorted(fark.items())))

json.dump(SONUC, open(os.path.join(CIKTI, "analiz_sonuclari.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nKaydedildi: ciktilar/analiz_sonuclari.json, analiz_*.csv")

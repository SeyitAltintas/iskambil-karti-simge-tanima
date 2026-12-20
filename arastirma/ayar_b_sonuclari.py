"""
AYAR (480) ve DOĞRULAMA-B (400) kümeleri için sonuçları dosyaya kaydeder (rapor için kaynak dosya):
  ciktilar/sonuc_ayar_dogrulama_b.json
İçerik: (1) AYAR/B kapsama-doğruluk-uçtan uca (+Wilson), (2) AYAR'da özellik ayırma tablosu (eşik seçiminin dayanağı),
        (3) DOĞRULAMA-B kapsama-doğruluk eğrisi (güven ölçeği; çalışma noktası seçimi).
cekirdek.py'yi DEĞİŞTİRMEZ; eğri için ESIKLER'i bellekte geçici oynatır ve sonunda geri yükler.
"""
import os, glob, json, random
import numpy as np
import cekirdek as ck

ck.esik_kontrol()
PROJE = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(PROJE, "ciktilar")
T = ck.TAKIMLAR


def liste(bolum):
    out = []
    for kl in sorted(os.listdir(os.path.join(PROJE, "archive", bolum))):
        if "joker" in kl:
            continue
        w = kl.split()
        out += [(y, w[-1], w[0]) for y in sorted(glob.glob(os.path.join(PROJE, "archive", bolum, kl, "*.jpg")))]
    return out


train = liste("train")
random.seed(11)
AYAR = sum([random.sample([k for k in train if k[1] == t], 120) for t in T], [])
ay = {k[0] for k in AYAR}
rb = random.Random(21)
DOGB = sum([rb.sample([k for k in train if k[1] == t and k[0] not in ay], 100) for t in T], [])
assert not ay & {k[0] for k in DOGB}


def kayit(lst):
    R = []
    for yol, takim, rank in lst:
        r = ck.kart_ozellik(ck.oku(yol))
        R.append(dict(takim=takim, grup=ck.rank_grubu(rank), r=r))
    return R


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [m - h, m + h]


def tahmin(x):
    if x["r"] is None:
        return "emin degil", "aday yok"
    r = x["r"]
    return ck.karar_ver(True, r["n"], r["alan_cv"], r["sol_std"], r["en_buyuk"], dict(zip(ck.OZ_ADLARI, r["f"])))


def olc(R, filtre=lambda x: True):
    alt = [x for x in R if filtre(x)]
    N = len(alt); P = [tahmin(x)[0] for x in alt]
    K = sum(1 for p in P if p != "emin degil"); D = sum(1 for p, x in zip(P, alt) if p == x["takim"])
    return dict(N=N, karar=K, dogru=D, kapsama=K / N if N else None, dogruluk=D / K if K else None, uctan_uca=D / N if N else None,
                wilson_kapsama=wilson(K, N), wilson_dogruluk=wilson(D, K), wilson_uctan_uca=wilson(D, N), guvenilmez_karar_n_lt_30=K < 30)


RA, RB = kayit(AYAR), kayit(DOGB)
SON = dict(AYAR={"genel": olc(RA), **{g: olc(RA, lambda x, g=g: x["grup"] == g) for g in ("sayili", "as", "resim")},
                 "adaysiz": sum(1 for x in RA if x["r"] is None)},
           DOGRULAMA_B={"genel": olc(RB), **{g: olc(RB, lambda x, g=g: x["grup"] == g) for g in ("sayili", "as", "resim")},
                        "adaysiz": sum(1 for x in RB if x["r"] is None)})
for ad in ("AYAR", "DOGRULAMA_B"):
    g = SON[ad]["genel"]
    print(f"{ad}: kart={g['N']} adaysız={SON[ad]['adaysiz']} karar={g['karar']} doğru={g['dogru']} kapsama={100*g['kapsama']:.2f}% doğruluk={100*g['dogruluk']:.2f}% uçtan uca={100*g['uctan_uca']:.2f}%")

# (2) AYAR'da özellik ayırma tablosu (dengeli doğruluk, en iyi tek eşik); n>=2 grubu olan kartlar
ok = [x for x in RA if x["r"] is not None and x["r"]["n"] >= 2]
F = {a: np.array([x["r"]["f"][i] for x in ok]) for i, a in enumerate(ck.OZ_ADLARI)}
tk = np.array([x["takim"] for x in ok])
AYIRMA = {}
for t1, t2 in (("clubs", "spades"), ("diamonds", "hearts")):
    m = np.isin(tk, [t1, t2]); tablo = []
    for ad in ck.OZ_ADLARI:
        if ad in ("alan", "kirmizi_oran", "S_ort", "V_ort"):
            continue
        v = F[ad]; en = (0, 0, "")
        for th in np.unique(v[m]):
            a = np.mean(v[m & (tk == t1)] <= th); b = np.mean(v[m & (tk == t2)] > th)
            for yon, bal in (("<=", (a + b) / 2), (">", 1 - (a + b) / 2)):
                if bal > en[0]:
                    en = (bal, float(th), yon)
        tablo.append(dict(ozellik=ad, dengeli_dogruluk=en[0], esik=en[1], kural=f"{t1} {en[2]} esik"))
    AYIRMA[f"{t1}_vs_{t2}"] = dict(n_kart=int(m.sum()), tablo=sorted(tablo, key=lambda z: -z["dengeli_dogruluk"]))
SON["ayirma_tablosu_AYAR"] = AYIRMA
for k, v in AYIRMA.items():
    print(k, "n=", v["n_kart"], [(z["ozellik"], round(z["dengeli_dogruluk"], 3)) for z in v["tablo"][:4]])

# (3) DOĞRULAMA-B kapsama-doğruluk eğrisi (güven ölçeği 0.15/0.04 taban x ölçek; tek blob açık/kapalı)
E = ck.ESIKLER; eski = dict(E)
EGRI = []
for tek in (False, True):
    for s in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 100.0):
        E["GRUP_ALAN_CV"], E["GRUP_SOL_STD"], E["TEK_BLOB_KABUL"] = 0.15 * s, 0.04 * s, tek
        g = olc(RB)
        EGRI.append(dict(olcek=s, tek_blob=tek, kapsama=g["kapsama"], dogruluk=g["dogruluk"], uctan_uca=g["uctan_uca"]))
E.update(eski); ck.esik_kontrol()
SON["kapsama_dogruluk_egrisi_DOGRULAMA_B"] = EGRI
secili = [e for e in EGRI if e["olcek"] == 1.5 and e["tek_blob"]][0]
print("seçilen çalışma noktası (ölçek 1.5, tek blob açık):", {k: round(v, 4) if isinstance(v, float) else v for k, v in secili.items()})

json.dump(SON, open(os.path.join(CIKTI, "sonuc_ayar_dogrulama_b.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Kaydedildi: ciktilar/sonuc_ayar_dogrulama_b.json")

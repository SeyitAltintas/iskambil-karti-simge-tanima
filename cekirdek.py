"""
İskambil Kartı Simge Tanıma — Çekirdek Algoritma (Klasik Görüntü İşleme)
========================================================================
Derin öğrenme, sklearn veya hazır sınıflandırıcı YOKTUR.
Kullanılan yöntemler: HSV, Otsu eşikleme, morfoloji, kontur (RETR_CCOMP),
convexHull, convexityDefects, approxPolyDP, minAreaRect, Hu momentleri,
radyal mesafe profili ve perspektif dönüşümü (warpPerspective).

Tek kart denemek için terminalden:
    python cekirdek.py "C:\\Users\\seyit\\Desktop\\kendi_kartlarim\\clubs\\clubs_1.jpg"
Masa üstü telefon fotoğrafı için (--kes önce kartı bulup 224x224'e keser):
    python cekirdek.py "playing-cards-master\\img\\cards-[H7]-002.jpg" --kes
"""
import sys
import numpy as np
import cv2

TAKIMLAR = ["hearts", "diamonds", "spades", "clubs"]
RESIM_KARTLARI = ["jack", "queen", "king"]
OZ_ADLARI = [
    "alan", "solidity", "dairesellik", "kose", "kusur_say", "kusur_max", "oran",
    "hu1", "hu2", "kirmizi_oran", "S_ort", "V_ort",
    "tepe_say", "tepe_oran", "daire_oran", "cevre_oran", "dikdortgen", "hu3",
]

# =====================================================================
# 1) DONDURULMUŞ EŞİKLER (AYAR + DOĞRULAMA-B'den seçildi, testte değişmez)
# =====================================================================
ESIKLER = dict(
    # Maske eşikleri (HSV)
    KIRMIZI_H1=10, KIRMIZI_H2=170, KIRMIZI_S=110, KIRMIZI_V=60,
    KOYU_V=80, KOYU_V_MAX=140, KOYU_ORAN=0.6, ZEMIN_ALAN_ORAN=0.25,
    # Aday filtreleme ve grup seçimi
    ALAN_MIN=40, ALAN_MAX=12000, EN_BOY_MAX=2.2, SOLIDITY_MIN=0.70,
    KENAR_PAYI=1, ALAN_TOLERANS=0.35, DEFECT_DERIN=0.06,
    # Renk ve şekil karar eşikleri
    RENK_KIRMIZI_ORAN=0.5,
    DM_HU3=3.33, DM_TEPE=3.0, DM_DIKDORTGEN=0.759, DM_MIN_OY=1,
    SC_KUSUR_SAY=3.5, SC_CEVRE_ORAN=1.131, SC_KOSE=11, SC_MIN_OY=2,
    # Güven kuralı (>=2 blob ve tek blob as şartı)
    GRUP_MIN_BLOB=2, GRUP_ALAN_CV=0.225, GRUP_SOL_STD=0.06,
    TEK_BLOB_KABUL=True, TEK_ALAN_MIN=2500, TEK_SOL_MIN=0.80,
)
ESIKLER_DONDURULDU = dict(ESIKLER)

KART_BULMA = dict(
    UZUN_KENAR=1000, BEYAZLIK_K_S=2.0,
    ALAN_MIN_ORAN=0.05, ALAN_MAX_ORAN=0.75, MORF_KAPAMA_1=15, MORF_ACMA_1=7,
    EPS_LIST=(0.02, 0.03, 0.04, 0.05, 0.06),
    IKI_GECIS=True, IKI_GECIS_AHSAP_ESIK=0.05,
    ALAN_MIN_ORAN_2=0.40, ALAN_MAX_ORAN_2=0.98, MORF_KAPAMA_2=7, MORF_ACMA_2=3,
    KENAR_SERIT_PX=6, WARP_MOD="kare",
)
KART_BULMA_DONDURULDU = dict(KART_BULMA)


def esik_kontrol():
    assert ESIKLER == ESIKLER_DONDURULDU, "ESIKLER değiştirilmiş!"


def kart_bulma_kontrol():
    assert KART_BULMA == KART_BULMA_DONDURULDU, "KART_BULMA değiştirilmiş!"


# =====================================================================
# 2) RESİM OKUMA VE BOYUTLANDIRMA
# =====================================================================
def oku(yol):
    # Windows'ta Türkçe karakterli yolları sorunsuz okumak için imdecode kullanılır
    return cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)


def kucult_dolgulu_224(img):
    # En/boy oranını bozmadan 224x224 beyaz tuvale ortalar (kendi fotoğraflarım için)
    h, w = img.shape[:2]
    olcek = 224.0 / max(h, w)
    nw, nh = int(round(w * olcek)), int(round(h * olcek))
    kucuk = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    tuval = np.full((224, 224, 3), 255, dtype=np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    tuval[y0:y0 + nh, x0:x0 + nw] = kucuk
    return tuval


def rank_grubu(rank):
    if rank == "ace":
        return "as"
    return "resim" if rank in RESIM_KARTLARI else "sayili"


# =====================================================================
# 3) ADAY SİMGE (BLOB) BULMA, FİLTRELEME VE GRUP SEÇİMİ
# =====================================================================
def adaylari_bul(img):
    E = ESIKLER
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    kirmizi = (((h <= E["KIRMIZI_H1"]) | (h >= E["KIRMIZI_H2"])) & (s >= E["KIRMIZI_S"]) & (v >= E["KIRMIZI_V"])).astype(np.uint8) * 255
    koyu_esik = int(np.clip(E["KOYU_ORAN"] * np.median(v), E["KOYU_V"], E["KOYU_V_MAX"]))
    koyu = (v <= koyu_esik).astype(np.uint8) * 255
    maske = cv2.bitwise_or(kirmizi, koyu)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    konturlar, hier = cv2.findContours(maske, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    sonuc = []
    if hier is not None:
        for i, c in enumerate(konturlar):
            if hier[0][i][3] == -1:  # dış kontur
                sonuc.append(c)
                # Kenara değen büyük bölge = koyu/kırmızı zemin -> içindeki delikler simgedir
                x, y, w, hh = cv2.boundingRect(c)
                kenarda = x <= 1 or y <= 1 or x + w >= 223 or y + hh >= 223
                if kenarda and cv2.contourArea(c) > E["ZEMIN_ALAN_ORAN"] * img.shape[0] * img.shape[1]:
                    sonuc += [konturlar[j] for j in range(len(konturlar)) if hier[0][j][3] == i]
    return maske, sonuc


def aday_filtrele(konturlar, boyut=224):
    E = ESIKLER
    adaylar = []
    for c in konturlar:
        alan = cv2.contourArea(c)
        x, y, w, hh = cv2.boundingRect(c)
        if not (E["ALAN_MIN"] <= alan <= E["ALAN_MAX"]):
            continue
        if x <= E["KENAR_PAYI"] or y <= E["KENAR_PAYI"] or x + w >= boyut - E["KENAR_PAYI"] or y + hh >= boyut - E["KENAR_PAYI"]:
            continue
        if max(w, hh) / max(1, min(w, hh)) > E["EN_BOY_MAX"]:
            continue
        hull_alan = cv2.contourArea(cv2.convexHull(c))
        if hull_alan == 0 or alan / hull_alan < E["SOLIDITY_MIN"]:
            continue
        adaylar.append(c)
    return adaylar


def grup_sec(adaylar):
    # Alanı ±%35 benzeyen en güçlü tekrar eden grubu seç: skor = n^2 * ortalama alan
    if not adaylar:
        return []
    alanlar = np.array([cv2.contourArea(c) for c in adaylar])
    en_iyi, en_skor = [], -1
    for a in alanlar:
        uyan = np.where(np.abs(alanlar - a) <= ESIKLER["ALAN_TOLERANS"] * a)[0]
        skor = len(uyan) ** 2 * alanlar[uyan].mean()
        if skor > en_skor:
            en_skor, en_iyi = skor, uyan
    return [adaylar[i] for i in en_iyi]


# =====================================================================
# 4) DÖNMEYE DAYANIKLI ÖZELLİK ÇIKARMA (KART BAŞINA GRUP MEDYANI)
# =====================================================================
def radyal_profil(c, n=120, pencere=5):
    pts = c.reshape(-1, 2).astype(np.float64)
    pts = np.vstack([pts, pts[:1]])
    yol = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    hedef = np.linspace(0, yol[-1], n, endpoint=False)
    x, y = np.interp(hedef, yol, pts[:, 0]), np.interp(hedef, yol, pts[:, 1])
    m = cv2.moments(c)
    cx, cy = m["m10"] / max(m["m00"], 1e-9), m["m01"] / max(m["m00"], 1e-9)
    d = np.hypot(x - cx, y - cy)
    d = d / max(d.max(), 1e-9)
    k = np.ones(pencere) / pencere
    return np.convolve(np.concatenate([d[-pencere:], d, d[:pencere]]), k, mode="same")[pencere:-pencere]


def tepe_bul(d, w=7, derinlik=0.08):
    n, tepeler = len(d), []
    for i in range(n):
        pen = d[[(i + j) % n for j in range(-w, w + 1)]]
        vadi = min(d[[(i + j) % n for j in range(-2 * w, 2 * w + 1)]])
        if d[i] == pen.max() and np.argmax(pen) == w and d[i] - vadi >= derinlik:
            tepeler.append(d[i])
    return tepeler


def blob_ozellik(c, img, hsv):
    E = ESIKLER
    alan = cv2.contourArea(c)
    cevre = cv2.arcLength(c, True)
    hull = cv2.convexHull(c)
    solidity = alan / max(1.0, cv2.contourArea(hull))
    dairesellik = 4 * np.pi * alan / max(1.0, cevre ** 2)
    kose = len(cv2.approxPolyDP(c, 0.02 * cevre, True))
    hull_idx = cv2.convexHull(c, returnPoints=False)
    derinlikler = []
    if len(hull_idx) > 3:
        d = cv2.convexityDefects(c, hull_idx)
        if d is not None:
            derinlikler = list(d.reshape(-1, 4)[:, 3] / 256.0 / np.sqrt(alan))
    kusur_say = sum(1 for x in derinlikler if x > E["DEFECT_DERIN"])
    kusur_max = max(derinlikler) if derinlikler else 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    oran = min(w, h) / max(1.0, max(w, h))
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu1, hu2, hu3 = [-np.sign(hu[i]) * np.log10(abs(hu[i]) + 1e-12) for i in range(3)]

    # Renk kararı: sadece blob'un İÇİNDEKİ pikseller
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    hh, ss, vv = [hsv[:, :, i][m > 0] for i in range(3)]
    kirmizi_oran = np.mean(((hh <= E["KIRMIZI_H1"]) | (hh >= E["KIRMIZI_H2"])) & (ss >= E["KIRMIZI_S"]))

    tepeler = tepe_bul(radyal_profil(c))
    (_, _), r = cv2.minEnclosingCircle(c)
    return [
        alan, solidity, dairesellik, kose, kusur_say, kusur_max, oran, hu1, hu2,
        kirmizi_oran, ss.mean(), vv.mean(),
        len(tepeler), (min(tepeler) / max(tepeler)) if tepeler else 1.0,
        alan / max(1.0, np.pi * r * r), cevre / max(1.0, cv2.arcLength(hull, True)),
        alan / max(1.0, w * h), hu3,
    ]


def kart_ozellik(img):
    _, kont = adaylari_bul(img)
    adaylar = aday_filtrele(kont)
    secilen = grup_sec(adaylar)
    if not secilen:
        return None
    en_buyuk = max(cv2.contourArea(c) for c in secilen) >= max(cv2.contourArea(c) for c in adaylar)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    F = np.array([blob_ozellik(c, img, hsv) for c in secilen])
    return dict(
        n=len(secilen), alan_cv=F[:, 0].std() / F[:, 0].mean(),
        sol_std=F[:, 1].std(), f=np.median(F, axis=0), en_buyuk=en_buyuk,
    )


# =====================================================================
# 5) KARAR KURALI (GÜVEN -> RENK -> ŞEKİL)
# =====================================================================
def karar_ver(var, n, alan_cv, sol_std, en_buyuk, o):
    E = ESIKLER
    if not var:
        return "emin degil", "aday yok"
    if n >= E["GRUP_MIN_BLOB"]:
        kaynak = ">=2 blob"
        if alan_cv > E["GRUP_ALAN_CV"] or sol_std > E["GRUP_SOL_STD"]:
            return "emin degil", "grup tutarsiz"
    else:
        kaynak = "tek blob"
        if not (E["TEK_BLOB_KABUL"] and E["TEK_ALAN_MIN"] <= o["alan"] <= E["ALAN_MAX"]
                and o["solidity"] >= E["TEK_SOL_MIN"] and en_buyuk):
            return "emin degil", "tek blob (sart saglanmadi)"

    if o["kirmizi_oran"] >= E["RENK_KIRMIZI_ORAN"]:
        oy = int(o["hu3"] > E["DM_HU3"]) + int(o["tepe_say"] > E["DM_TEPE"]) + int(o["dikdortgen"] > E["DM_DIKDORTGEN"])
        return ("diamonds" if oy >= E["DM_MIN_OY"] else "hearts"), kaynak

    oy = int(o["kusur_say"] > E["SC_KUSUR_SAY"]) + int(o["cevre_oran"] > E["SC_CEVRE_ORAN"]) + int(o["kose"] > E["SC_KOSE"])
    return ("clubs" if oy >= E["SC_MIN_OY"] else "spades"), kaynak


def kart_tahmin(img224):
    r = kart_ozellik(img224)
    if r is None:
        return "emin degil", "aday yok"
    return karar_ver(True, r["n"], r["alan_cv"], r["sol_std"], r["en_buyuk"], dict(zip(OZ_ADLARI, r["f"])))


# =====================================================================
# 6) TELEFON FOTOĞRAFINDAN KART BULMA VE 224x224'E PERSPEKTİF GERDİRME
# =====================================================================
def koseleri_sirala(pts):
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s, f = pts.sum(axis=1), np.diff(pts, axis=1).reshape(-1)
    sirali = np.array([pts[np.argmin(s)], pts[np.argmin(f)], pts[np.argmax(s)], pts[np.argmax(f)]], dtype=np.float32)
    if np.linalg.norm(sirali[1] - sirali[0]) > np.linalg.norm(sirali[3] - sirali[0]):
        sirali = np.roll(sirali, -1, axis=0)
    return sirali


def dort_kose_bul(c):
    for hedef_c, ad in ((c, "approx_kontur"), (cv2.convexHull(c), "approx_hull")):
        cevre = cv2.arcLength(hedef_c, True)
        for ep in KART_BULMA["EPS_LIST"]:
            yak = cv2.approxPolyDP(hedef_c, ep * cevre, True)
            if len(yak) == 4 and cv2.isContourConvex(yak):
                return koseleri_sirala(yak), ad
    return koseleri_sirala(cv2.boxPoints(cv2.minAreaRect(c))), "minAreaRect"


def kart_kontur_bul(kucuk, amin, amax, kc, ko):
    kh, kw = kucuk.shape[:2]
    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV)
    skor = np.clip(hsv[:, :, 2].astype(np.float32) - KART_BULMA["BEYAZLIK_K_S"] * hsv[:, :, 1].astype(np.float32), 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(cv2.GaussianBlur(skor, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
    kt, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aday = [c for c in kt if amin * kh * kw <= cv2.contourArea(c) <= amax * kh * kw]
    return max(aday, key=cv2.contourArea) if aday else None


def kenar_ahsap_orani(img224):
    serit = KART_BULMA["KENAR_SERIT_PX"]
    h, s, v = cv2.split(cv2.cvtColor(img224, cv2.COLOR_BGR2HSV))
    ahsap = (h >= 8) & (h <= 35) & (s >= 45) & (np.clip(v.astype(np.float32) - 2.0 * s.astype(np.float32), 0, 255) < 80)
    mask = np.zeros(img224.shape[:2], bool)
    mask[:serit, :] = mask[-serit:, :] = mask[:, :serit] = mask[:, -serit:] = True
    return float(np.mean(ahsap[mask]))


def karti_kes_224(img):
    K = KART_BULMA
    h, w = img.shape[:2]
    olcek = K["UZUN_KENAR"] / max(h, w) if max(h, w) > K["UZUN_KENAR"] else 1.0
    kucuk = cv2.resize(img, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA) if olcek < 1 else img.copy()
    c = kart_kontur_bul(kucuk, K["ALAN_MIN_ORAN"], K["ALAN_MAX_ORAN"], K["MORF_KAPAMA_1"], K["MORF_ACMA_1"])
    if c is None:
        return None, kucuk, None, "kart konturu yok", False
    koseler, yontem = dort_kose_bul(c)
    hedef = np.array([[0, 0], [223, 0], [223, 223], [0, 223]], dtype=np.float32)
    kes = cv2.warpPerspective(kucuk, cv2.getPerspectiveTransform(koseler, hedef), (224, 224))
    tetik = False
    if K["IKI_GECIS"] and kenar_ahsap_orani(kes) > K["IKI_GECIS_AHSAP_ESIK"]:
        tetik = True
        c2 = kart_kontur_bul(kes, K["ALAN_MIN_ORAN_2"], K["ALAN_MAX_ORAN_2"], K["MORF_KAPAMA_2"], K["MORF_ACMA_2"])
        if c2 is not None:
            kos2, _ = dort_kose_bul(c2)
            kes = cv2.warpPerspective(kes, cv2.getPerspectiveTransform(kos2, hedef), (224, 224))
    return kes, kucuk, koseler, yontem, tetik


# =====================================================================
# 7) TEK KART HIZLI DENEME (komut satırından: takım + rütbe)
# =====================================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python cekirdek.py <resim_yolu> [--kes]")
        sys.exit(0)
    import matplotlib.pyplot as plt
    import rutbe as rb
    TAKIM_TR = {"hearts": "Kupa", "diamonds": "Karo", "spades": "Maça", "clubs": "Sinek"}

    img = oku(sys.argv[1])
    im224 = karti_kes_224(img)[0] if "--kes" in sys.argv else kucult_dolgulu_224(img)
    if im224 is None:
        print("Kart bulunamadı.")
        sys.exit(1)

    t_tah, t_ned = kart_tahmin(im224)
    r_tah, r_ned, r_det = rb.rutbe_tahmin(im224)
    t_tr = TAKIM_TR.get(t_tah, "Takım emin değil")
    r_tr = {"A": "As", "RESIM": "(resim kartı)", "rutbe emin degil": "emin değil"}.get(r_tah, r_tah)
    tam_yazi = "Emin değil" if (t_tah == "emin degil" and r_tah == "rutbe emin degil") else f"{t_tr} {r_tr}"

    TAKIM_CUMLE = {
        ">=2 blob": f"Birden fazla simgenin rengi ve şekli incelendi → {t_tr}",
        "tek blob": f"Tek büyük simgenin rengi ve şekli incelendi → {t_tr}",
        "aday yok": "Takım için yeterli simge bulunamadı → Takım emin değil",
        "grup tutarsiz": "Bulunan simgeler birbirinden çok farklı → Takım emin değil",
        "tek blob (sart saglanmadi)": "Tek simge güvenilir bulunmadı → Takım emin değil",
    }
    RUTBE_CUMLE = {
        "pip sayimi": f"Ortada {r_det['n']} adet simge sayıldı → {r_tr}",
        "tek buyuk pip": "Ortada 1 büyük simge bulundu → As",
        "merkez kenar yogunlugu": "Ortada figür çizimi tespit edildi → Resim kartı (J / Q / K)",
        "resim/sayili belirsiz bolge": "Resim kartı mı sayılı mı ayırt edilemedi → Rütbe emin değil",
        "aday yok": "Ortada sayılacak simge bulunamadı → Rütbe emin değil",
        "kose sonrasi bos": "Ortada sayılacak simge bulunamadı → Rütbe emin değil",
        "tek pip cok kucuk": "Tek simge çok küçük kaldı → Rütbe emin değil",
        "pip alani kucuk (kose grubu)": "Yalnızca köşedeki küçük simgeler bulundu → Rütbe emin değil",
        "grup alan cv yuksek": "Simgelerin boyutları tutarsız → Rütbe emin değil",
        "n>10": "10'dan fazla simge sayıldı → Rütbe emin değil",
    }
    t_cumle = TAKIM_CUMLE.get(t_ned, f"{t_tr} ({t_ned})")
    r_cumle = RUTBE_CUMLE.get(r_ned, f"{r_tr} ({r_ned})")

    print(f"Tahmin: {tam_yazi}")
    print(f"  {t_cumle}")
    print(f"  {r_cumle}")

    _, kt = rb.rutbe_adaylari_bul(im224)
    sec = rb.kose_ayikla(grup_sec(kt))
    cz = im224.copy()
    cv2.drawContours(cz, sec, -1, (0, 255, 0), 2)

    fig, ax = plt.subplots(figsize=(5.6, 6.0))
    ax.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"Tahmin: {tam_yazi}", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(f"{t_cumle}\n{r_cumle}", fontsize=9.5, labelpad=10, color="#222222")
    plt.tight_layout()
    plt.show()

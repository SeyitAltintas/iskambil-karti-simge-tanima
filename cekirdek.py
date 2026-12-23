"""
İskambil Kartı Simge Tanıma — Çekirdek Algoritma (Klasik Görüntü İşleme)
========================================================================
Derin öğrenme, sklearn veya hazır sınıflandırıcı YOKTUR.
Tek kart deneme:
    python cekirdek.py "C:\\Users\\seyit\\Desktop\\kendi_kartlarim\\clubs\\clubs_1.jpg"
    python cekirdek.py "playing-cards-master\\img\\cards-[H7]-002.jpg" --kes
"""
import sys
import numpy as np
import cv2

TAKIMLAR = ["hearts", "diamonds", "spades", "clubs"]
RESIM_KARTLARI = ["jack", "queen", "king"]
OZ_ADLARI = ["alan", "solidity", "kose", "kusur_say", "kirmizi_oran", "tepe_say", "cevre_oran", "dikdortgen", "hu3"]

# =====================================================================
# 1) DONDURULMUŞ EŞİKLER
# =====================================================================
ESIKLER = dict(
    KIRMIZI_H1=10, KIRMIZI_H2=170, KIRMIZI_S=110, KIRMIZI_V=60,
    KOYU_V=80, KOYU_V_MAX=140, KOYU_ORAN=0.6, ZEMIN_ALAN_ORAN=0.25,
    ALAN_MIN=40, ALAN_MAX=12000, EN_BOY_MAX=2.2, SOLIDITY_MIN=0.70,
    KENAR_PAYI=1, ALAN_TOLERANS=0.35, DEFECT_DERIN=0.06,
    RENK_KIRMIZI_ORAN=0.5,
    DM_HU3=3.33, DM_TEPE=3.0, DM_DIKDORTGEN=0.759, DM_MIN_OY=1,
    SC_KUSUR_SAY=3.5, SC_CEVRE_ORAN=1.131, SC_KOSE=11, SC_MIN_OY=2,
    GRUP_MIN_BLOB=2, GRUP_ALAN_CV=0.225, GRUP_SOL_STD=0.06,
    TEK_BLOB_KABUL=True, TEK_ALAN_MIN=2500, TEK_SOL_MIN=0.80,
    RESIM_MERKEZ_PAY=50,
)
ESIKLER_DONDURULDU = dict(ESIKLER)

KART_BULMA = dict(
    UZUN_KENAR=1000, BEYAZLIK_K_S=2.0,
    ALAN_MIN_ORAN=0.05, ALAN_MAX_ORAN=0.75, MORF_KAPAMA_1=15, MORF_ACMA_1=7,
    EPS_LIST=(0.02, 0.03, 0.04, 0.05, 0.06),
    IKI_GECIS=True, IKI_GECIS_AHSAP_ESIK=0.05,
    ALAN_MIN_ORAN_2=0.40, ALAN_MAX_ORAN_2=0.98, MORF_KAPAMA_2=7, MORF_ACMA_2=3,
    KENAR_CANNY_ALT=30, KENAR_CANNY_UST=100, KENAR_KAPAMA=9, KENAR_ALAN_MAX=0.96,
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
    return cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)


def kucult_dolgulu_224(img):
    h, w = img.shape[:2]
    olcek = 224.0 / max(h, w)
    nw, nh = int(round(w * olcek)), int(round(h * olcek))
    tuval = np.full((224, 224, 3), 255, dtype=np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    tuval[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return tuval


def rank_grubu(rank):
    return "as" if rank == "ace" else ("resim" if rank in RESIM_KARTLARI else "sayili")


# =====================================================================
# 3) ADAY SİMGE BULMA, FİLTRELEME VE GRUP SEÇİMİ
# =====================================================================
def adaylari_bul(img, kapama=True):
    E = ESIKLER
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    kirmizi = (((h <= E["KIRMIZI_H1"]) | (h >= E["KIRMIZI_H2"])) & (s >= E["KIRMIZI_S"]) & (v >= E["KIRMIZI_V"])).astype(np.uint8) * 255
    koyu = (v <= int(np.clip(E["KOYU_ORAN"] * np.median(v), E["KOYU_V"], E["KOYU_V_MAX"]))).astype(np.uint8) * 255
    maske = cv2.bitwise_or(kirmizi, koyu)
    if kapama:
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    konturlar, hier = cv2.findContours(maske, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = img.shape[:2]
    sonuc = []
    if hier is not None:
        for i, c in enumerate(konturlar):
            if hier[0][i][3] == -1:
                sonuc.append(c)
                x, y, w, hh = cv2.boundingRect(c)
                if (x <= 1 or y <= 1 or x + w >= w_img - 1 or y + hh >= h_img - 1) and cv2.contourArea(c) > E["ZEMIN_ALAN_ORAN"] * h_img * w_img:
                    sonuc += [konturlar[j] for j in range(len(konturlar)) if hier[0][j][3] == i]
    return maske, sonuc


def aday_filtrele(konturlar, boyut=224):
    E, adaylar = ESIKLER, []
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
        if hull_alan > 0 and alan / hull_alan >= E["SOLIDITY_MIN"]:
            adaylar.append(c)
    return adaylar


def grup_sec(adaylar):
    if not adaylar:
        return []
    alanlar = np.array([cv2.contourArea(c) for c in adaylar])
    en_iyi = max(
        (np.where(np.abs(alanlar - a) <= ESIKLER["ALAN_TOLERANS"] * a)[0] for a in alanlar),
        key=lambda u: len(u) ** 2 * alanlar[u].mean(),
    )
    return [adaylar[i] for i in en_iyi]


# =====================================================================
# 4) DÖNMEYE DAYANIKLI ÖZELLİKLER VE TAKIM KARARI
# =====================================================================
def radyal_profil(c, n=120, pencere=5):
    pts = np.vstack([c.reshape(-1, 2).astype(np.float64), c.reshape(-1, 2)[:1]])
    yol = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    hedef = np.linspace(0, yol[-1], n, endpoint=False)
    x, y = np.interp(hedef, yol, pts[:, 0]), np.interp(hedef, yol, pts[:, 1])
    m = cv2.moments(c)
    d = np.hypot(x - m["m10"] / max(m["m00"], 1e-9), y - m["m01"] / max(m["m00"], 1e-9))
    d /= max(d.max(), 1e-9)
    return np.convolve(np.concatenate([d[-pencere:], d, d[:pencere]]), np.ones(pencere) / pencere, mode="same")[pencere:-pencere]


def tepe_bul(d, w=7, derinlik=0.08):
    n = len(d)
    return [
        d[i] for i in range(n)
        if d[i] == d[[(i + j) % n for j in range(-w, w + 1)]].max()
        and np.argmax(d[[(i + j) % n for j in range(-w, w + 1)]]) == w
        and d[i] - min(d[[(i + j) % n for j in range(-2 * w, 2 * w + 1)]]) >= derinlik
    ]


def blob_ozellik(c, img, hsv):
    E = ESIKLER
    alan, cevre, hull = cv2.contourArea(c), cv2.arcLength(c, True), cv2.convexHull(c)
    solidity = alan / max(1.0, cv2.contourArea(hull))
    kose = len(cv2.approxPolyDP(c, 0.02 * cevre, True))
    hull_idx = cv2.convexHull(c, returnPoints=False)
    d = cv2.convexityDefects(c, hull_idx) if len(hull_idx) > 3 else None
    derinlikler = list(d.reshape(-1, 4)[:, 3] / 256.0 / np.sqrt(alan)) if d is not None else []
    kusur_say = sum(1 for x in derinlikler if x > E["DEFECT_DERIN"])
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    hu2 = cv2.HuMoments(cv2.moments(c)).flatten()[2]
    hu3 = -np.sign(hu2) * np.log10(abs(hu2) + 1e-12)

    m = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(m, [c], -1, 255, -1)
    hh, ss = hsv[:, :, 0][m > 0], hsv[:, :, 1][m > 0]
    kirmizi_oran = np.mean(((hh <= E["KIRMIZI_H1"]) | (hh >= E["KIRMIZI_H2"])) & (ss >= E["KIRMIZI_S"]))
    return [alan, solidity, kose, kusur_say, kirmizi_oran, len(tepe_bul(radyal_profil(c))),
            cevre / max(1.0, cv2.arcLength(hull, True)), alan / max(1.0, w * h), hu3]


def merkez_disi_filtre(adaylar, pay, boyut=224):
    """Resim kartlarında merkezdeki figür desenlerini eleyip dış şeritteki simgeleri bırakır."""
    temiz = []
    for c in adaylar:
        x, y, w, h = cv2.boundingRect(c)
        cx, cy = x + w / 2.0, y + h / 2.0
        if not (pay <= cx <= boyut - pay and pay <= cy <= boyut - pay):
            temiz.append(c)
    return temiz


def _adaydan_tahmin(img224, adaylar, ek=""):
    E = ESIKLER
    secilen = grup_sec(adaylar)
    if not secilen:
        return "emin degil", "aday yok"
    en_buyuk = max(cv2.contourArea(c) for c in secilen) >= max(cv2.contourArea(c) for c in adaylar)
    hsv = cv2.cvtColor(img224, cv2.COLOR_BGR2HSV)
    F = np.array([blob_ozellik(c, img224, hsv) for c in secilen])
    n, alan_cv, sol_std = len(secilen), F[:, 0].std() / F[:, 0].mean(), F[:, 1].std()
    o = dict(zip(OZ_ADLARI, np.median(F, axis=0)))

    if n >= E["GRUP_MIN_BLOB"]:
        if alan_cv > E["GRUP_ALAN_CV"] or sol_std > E["GRUP_SOL_STD"]:
            return "emin degil", "grup tutarsiz"
        kaynak = f">=2 blob{ek}"
    else:
        if not (E["TEK_BLOB_KABUL"] and E["TEK_ALAN_MIN"] <= o["alan"] <= E["ALAN_MAX"]
                and o["solidity"] >= E["TEK_SOL_MIN"] and en_buyuk):
            return "emin degil", "tek blob (sart saglanmadi)"
        kaynak = f"tek blob{ek}"

    if o["kirmizi_oran"] >= E["RENK_KIRMIZI_ORAN"]:
        oy = int(o["hu3"] > E["DM_HU3"]) + int(o["tepe_say"] > E["DM_TEPE"]) + int(o["dikdortgen"] > E["DM_DIKDORTGEN"])
        return ("diamonds" if oy >= E["DM_MIN_OY"] else "hearts"), kaynak
    oy = int(o["kusur_say"] > E["SC_KUSUR_SAY"]) + int(o["cevre_oran"] > E["SC_CEVRE_ORAN"]) + int(o["kose"] > E["SC_KOSE"])
    return ("clubs" if oy >= E["SC_MIN_OY"] else "spades"), kaynak


def kart_tahmin(img224, resim_karti=False, as_konturu=None):
    if as_konturu is not None:
        E = ESIKLER
        hsv = cv2.cvtColor(img224, cv2.COLOR_BGR2HSV)
        o = dict(zip(OZ_ADLARI, blob_ozellik(as_konturu, img224, hsv)))
        if o["kirmizi_oran"] >= E["RENK_KIRMIZI_ORAN"]:
            oy = int(o["hu3"] > E["DM_HU3"]) + int(o["tepe_say"] > E["DM_TEPE"]) + int(o["dikdortgen"] > E["DM_DIKDORTGEN"])
            return ("diamonds" if oy >= E["DM_MIN_OY"] else "hearts"), "merkez as"
        oy = int(o["kusur_say"] > E["SC_KUSUR_SAY"]) + int(o["cevre_oran"] > E["SC_CEVRE_ORAN"]) + int(o["kose"] > E["SC_KOSE"])
        return ("clubs" if oy >= E["SC_MIN_OY"] else "spades"), "merkez as"
    if resim_karti:
        adaylar = merkez_disi_filtre(aday_filtrele(adaylari_bul(img224, kapama=False)[1]), ESIKLER["RESIM_MERKEZ_PAY"])
        return _adaydan_tahmin(img224, adaylar, ek=" (resim kose)")
    t_tah, t_ned = _adaydan_tahmin(img224, aday_filtrele(adaylari_bul(img224, kapama=True)[1]))
    if t_ned == "grup tutarsiz":
        return _adaydan_tahmin(img224, aday_filtrele(adaylari_bul(img224, kapama=False)[1]), ek=" (kapamasiz)")
    return t_tah, t_ned


# =====================================================================
# 5) TELEFON FOTOĞRAFINDAN KART BULMA VE 224x224'E PERSPEKTİF GERDİRME
# =====================================================================
def koseleri_sirala(pts):
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s, f = pts.sum(axis=1), np.diff(pts, axis=1).reshape(-1)
    sirali = np.array([pts[np.argmin(s)], pts[np.argmin(f)], pts[np.argmax(s)], pts[np.argmax(f)]], dtype=np.float32)
    return np.roll(sirali, -1, axis=0) if np.linalg.norm(sirali[1] - sirali[0]) > np.linalg.norm(sirali[3] - sirali[0]) else sirali


def dort_kose_bul(c):
    for hedef_c in (c, cv2.convexHull(c)):
        cevre = cv2.arcLength(hedef_c, True)
        for ep in KART_BULMA["EPS_LIST"]:
            yak = cv2.approxPolyDP(hedef_c, ep * cevre, True)
            if len(yak) == 4 and cv2.isContourConvex(yak):
                return koseleri_sirala(yak)
    return koseleri_sirala(cv2.boxPoints(cv2.minAreaRect(c)))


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


def kart_kontur_bul_kenar(kucuk, amin, amax):
    """Açık renkli zeminde Otsu başarısız olduğunda Canny kenar + kapama ile kart sınırını bulur."""
    K = KART_BULMA
    kh, kw = kucuk.shape[:2]
    gri = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    kenar = cv2.Canny(gri, K["KENAR_CANNY_ALT"], K["KENAR_CANNY_UST"])
    kenar = cv2.morphologyEx(kenar, cv2.MORPH_CLOSE, np.ones((K["KENAR_KAPAMA"], K["KENAR_KAPAMA"]), np.uint8))
    kenar = cv2.dilate(kenar, np.ones((3, 3), np.uint8))
    kt, _ = cv2.findContours(kenar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aday = [c for c in kt if amin * kh * kw <= cv2.contourArea(c) <= amax * kh * kw]
    return max(aday, key=cv2.contourArea) if aday else None


def karti_kes_224(img):
    K = KART_BULMA
    h, w = img.shape[:2]
    olcek = K["UZUN_KENAR"] / max(h, w) if max(h, w) > K["UZUN_KENAR"] else 1.0
    kucuk = cv2.resize(img, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA) if olcek < 1 else img.copy()
    c = kart_kontur_bul(kucuk, K["ALAN_MIN_ORAN"], K["ALAN_MAX_ORAN"], K["MORF_KAPAMA_1"], K["MORF_ACMA_1"])
    if c is None:
        c = kart_kontur_bul_kenar(kucuk, K["ALAN_MIN_ORAN"], K["KENAR_ALAN_MAX"])
    if c is None:
        return kucult_dolgulu_224(img)
    hedef = np.array([[0, 0], [223, 0], [223, 223], [0, 223]], dtype=np.float32)
    kes = cv2.warpPerspective(kucuk, cv2.getPerspectiveTransform(dort_kose_bul(c), hedef), (224, 224))
    if K["IKI_GECIS"] and kenar_ahsap_orani(kes) > K["IKI_GECIS_AHSAP_ESIK"]:
        c2 = kart_kontur_bul(kes, K["ALAN_MIN_ORAN_2"], K["ALAN_MAX_ORAN_2"], K["MORF_KAPAMA_2"], K["MORF_ACMA_2"])
        if c2 is not None:
            kes = cv2.warpPerspective(kes, cv2.getPerspectiveTransform(dort_kose_bul(c2), hedef), (224, 224))
    return kes


# =====================================================================
# 6) TEK KART HIZLI DENEME (komut satırından: takım + rütbe)
# =====================================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Kullanım: python cekirdek.py <resim_yolu> [--kes] [--debug]")
    import matplotlib.pyplot as plt
    import rutbe as rb

    TAKIM_TR = {"hearts": "Kupa", "diamonds": "Karo", "spades": "Maça", "clubs": "Sinek"}
    img = oku(sys.argv[1])
    if img is None:
        sys.exit("Görsel okunamadı.")
    im224 = karti_kes_224(img) if "--kes" in sys.argv else kucult_dolgulu_224(img)
    if im224 is None:
        sys.exit("Kart bulunamadı.")

    t_tah, t_ned, r_tah, r_ned, r_det = rb.tam_kart_tahmin(im224)
    t_tr = TAKIM_TR.get(t_tah, "Takım emin değil")
    r_tr = {"A": "As", "RESIM": "(resim kartı)", "rutbe emin degil": "emin değil"}.get(r_tah, r_tah)
    tam_yazi = "Emin değil" if (t_tah == "emin degil" and r_tah == "rutbe emin degil") else f"{t_tr} {r_tr}"

    t_cumle = {
        ">=2 blob": f"Birden fazla simgenin rengi ve şekli incelendi → {t_tr}",
        ">=2 blob (kapamasiz)": f"Kapamasız geçişte birden fazla simge incelendi → {t_tr}",
        ">=2 blob (resim kose)": f"Resim kartı: merkez figür maskelendi, köşe simgeleri incelendi → {t_tr}",
        "tek blob": f"Tek büyük simgenin rengi ve şekli incelendi → {t_tr}",
        "merkez as": f"Kart merkezindeki tek büyük As simgesi incelendi → {t_tr}",
        "tek blob (kapamasiz)": f"Kapamasız geçişte tek büyük simge incelendi → {t_tr}",
        "tek blob (resim kose)": f"Resim kartı: merkez maskelendi, tek simge incelendi → {t_tr}",
        "aday yok": "Takım için yeterli simge bulunamadı → Takım emin değil",
        "grup tutarsiz": "Bulunan simgeler birbirinden çok farklı → Takım emin değil",
        "tek blob (sart saglanmadi)": "Tek simge güvenilir bulunmadı → Takım emin değil",
    }.get(t_ned, f"{t_tr} ({t_ned})")
    r_cumle = {
        "pip sayimi": f"Ortada {r_det['n']} adet simge sayıldı → {r_tr}",
        "merkez tek buyuk pip": "Kart merkezinde benzersiz tek büyük simge bulundu → As",
        "tek buyuk pip": "Ortada 1 büyük simge bulundu → As",
        "tek pip merkezde degil": "Tek simge kart merkezinde değil → Rütbe emin değil",
        "merkez kenar yogunlugu": "Ortada figür çizimi tespit edildi → Resim kartı (J / Q / K)",
        "resim/sayili belirsiz bolge": "Resim kartı mı sayılı mı ayırt edilemedi → Rütbe emin değil",
        "aday yok": "Ortada sayılacak simge bulunamadı → Rütbe emin değil",
        "kose sonrasi bos": "Ortada sayılacak simge bulunamadı → Rütbe emin değil",
        "tek pip cok kucuk": "Tek simge çok küçük kaldı → Rütbe emin değil",
        "pip alani kucuk (kose grubu)": "Yalnızca köşedeki küçük simgeler bulundu → Rütbe emin değil",
        "grup alan cv yuksek": "Simgelerin boyutları tutarsız → Rütbe emin değil",
        "n>10": "10'dan fazla simge sayıldı → Rütbe emin değil",
    }.get(r_ned, f"{r_tr} ({r_ned})")

    print(f"Tahmin: {tam_yazi}\n  {t_cumle}\n  {r_cumle}")
    maske, ham_aday = adaylari_bul(im224, kapama=(r_tah != "RESIM" and "kapamasiz" not in t_ned))
    filtreli = aday_filtrele(ham_aday)
    if r_tah == "RESIM":
        sec = grup_sec(merkez_disi_filtre(filtreli, ESIKLER["RESIM_MERKEZ_PAY"]))
    elif r_tah == "A":
        as_c = rb.tek_merkez_as_bul(rb.rutbe_adaylari_bul(im224)[1])
        sec = [as_c] if as_c is not None else grup_sec(filtreli)
    else:
        sec = rb.kose_ayikla(grup_sec(rb.rutbe_adaylari_bul(im224)[1]))
    cz = cv2.drawContours(im224.copy(), sec, -1, (0, 255, 0), 2)

    if "--debug" in sys.argv:
        R = rb.ESIKLER_RUTBE
        p = R["MERKEZ_PAY_PX"]
        gri = cv2.bilateralFilter(cv2.cvtColor(im224, cv2.COLOR_BGR2GRAY), R["BILAT_D"], R["BILAT_SIGMA"], R["BILAT_SIGMA"])
        kenar = cv2.Canny(gri, R["CANNY_ALT"], R["CANNY_UST"])
        fig, ax = plt.subplots(2, 2, figsize=(9.5, 8.8))
        ax[0, 0].imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        if r_tah == "RESIM":
            mp = ESIKLER["RESIM_MERKEZ_PAY"]
            ax[0, 0].add_patch(plt.Rectangle((mp, mp), 224 - 2 * mp, 224 - 2 * mp, fill=False, edgecolor="red", ls="--", lw=1.5))
        ax[0, 0].set_title(f"1) Seçilen Simgeler (n={len(sec)})")
        ax[0, 1].imshow(maske, cmap="gray")
        ax[0, 1].set_title("2) HSV Aday Maskesi (Kırmızı ∪ Koyu)")
        ax[1, 0].imshow(kenar, cmap="gray")
        ax[1, 0].add_patch(plt.Rectangle((p, p), 224 - 2 * p, 224 - 2 * p, fill=False, edgecolor="cyan", ls="--", lw=1.2))
        ax[1, 0].set_title(f"3) Bilateral + Canny (merkez={r_det['kenar_yog']:.3f})")
        ax[1, 1].axis("off")
        satirlar = [f"TAHMİN: {tam_yazi}", f"Takım: {t_tah} ({t_ned})", f"Rütbe: {r_tah} ({r_ned})", f"Merkez Canny: {r_det['kenar_yog']:.3f} (alt={R['RESIM_KENAR_ALT']}, üst={R['RESIM_KENAR_UST']})", ""]
        if sec:
            hsv = cv2.cvtColor(im224, cv2.COLOR_BGR2HSV)
            med = dict(zip(OZ_ADLARI, np.median([blob_ozellik(c, im224, hsv) for c in sec], axis=0)))
            satirlar.append("Medyan Blob Özellikleri:")
            for k in ("alan", "solidity", "kirmizi_oran", "hu3", "tepe_say", "dikdortgen", "kusur_say", "cevre_oran", "kose"):
                satirlar.append(f"  {k:13s}: {med[k]:.3f}")
        ax[1, 1].text(0.03, 0.96, "\n".join(satirlar), va="top", family="monospace", fontsize=9.5)
        ax[1, 1].set_title("4) Karar ve Özellik Özeti")
        for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"Debug Görünümü — {tam_yazi}", fontsize=13, fontweight="bold")
        plt.tight_layout(); plt.show()
    else:
        fig, ax = plt.subplots(figsize=(5.6, 6.0))
        ax.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"Tahmin: {tam_yazi}", fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel(f"{t_cumle}\n{r_cumle}", fontsize=9.5, labelpad=10, color="#222222")
        plt.tight_layout(); plt.show()

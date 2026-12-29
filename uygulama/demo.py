"""
İskambil Kartı Simge ve Rütbe Tanıma — Tek Kart Görsel Demo CLI
===============================================================
Kullanım:
    python uygulama/demo.py "playing-cards-master\\img\\cards-[S7]-002.jpg" --debug
"""
import os
import sys

PROJE_KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJE_KOK not in sys.path:
    sys.path.insert(0, PROJE_KOK)

import numpy as np
import cv2
import matplotlib.pyplot as plt
import algoritma as alg

TAKIM_TR = {"hearts": "Kupa", "diamonds": "Karo", "spades": "Maça", "clubs": "Sinek"}


def aciklama_olustur(t_tah, t_ned, r_tah, r_ned, r_det):
    """Takım ve rütbe kararlarını okunaklı Türkçe özet cümlelerine çevirir."""
    t_tr = TAKIM_TR.get(t_tah, "Takım emin değil")
    r_tr = {"A": "As", "RESIM": "(resim kartı)", "rutbe emin degil": "emin değil"}.get(r_tah, r_tah)
    tam_yazi = "Emin değil" if (t_tah == "emin degil" and r_tah == "rutbe emin degil") else f"{t_tr} {r_tr}"

    t_cumle = {
        ">=2 blob": f"Birden fazla simgenin rengi ve şekli incelendi → {t_tr}",
        ">=2 blob (kapamasiz)": f"Kapamasız geçişte birden fazla simge incelendi → {t_tr}",
        ">=2 blob (resim kose)": f"Resim kartı: merkez figür maskelendi, köşe simgeleri incelendi → {t_tr}",
        ">=2 blob (dar kose)": f"Resim kartı: dar yan köşe şeridindeki simgeler incelendi → {t_tr}",
        "tek blob": f"Tek büyük simgenin rengi ve şekli incelendi → {t_tr}",
        "merkez as": f"Kart merkezindeki tek büyük As simgesi incelendi → {t_tr}",
        "tek blob (kapamasiz)": f"Kapamasız geçişte tek büyük simge incelendi → {t_tr}",
        "tek blob (resim kose)": f"Resim kartı: merkez maskelendi, tek simge incelendi → {t_tr}",
        "tek blob (dar kose)": f"Resim kartı: dar yan köşe şeridinde tek simge incelendi → {t_tr}",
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

    return tam_yazi, t_cumle, r_cumle


def gorsel_konturlari_sec(im224, t_ned, r_tah, r_det):
    """Kararda kullanılan HSV maskesini ve yeşil çizilecek konturları döndürür."""
    kapama = (r_tah != "RESIM") and ("kapamasiz" not in t_ned)
    maske, ham_aday = alg.adaylari_bul(im224, kapama=kapama)
    filtreli = alg.aday_filtrele(ham_aday)

    if r_tah == "RESIM":
        if "dar kose" in t_ned:
            secilen = alg.grup_sec(alg.yan_serit_filtre(filtreli, alg.ESIKLER["RESIM_YAN_SERIT"]))
        else:
            secilen = alg.grup_sec(alg.merkez_disi_filtre(filtreli, alg.ESIKLER["RESIM_MERKEZ_PAY"]))
    elif r_tah == "A" and r_det.get("as_konturu") is not None:
        secilen = [r_det["as_konturu"]]
    else:
        secilen = alg.kose_ayikla(alg.grup_sec(alg.rutbe_adaylari_bul(im224)[1]))
    return maske, secilen


def goster_ozet(cizim, tam_yazi, t_cumle, r_cumle):
    """Tek kart sonucunu sade bir pencerede gösterir."""
    fig, ax = plt.subplots(figsize=(5.6, 6.0))
    ax.imshow(cv2.cvtColor(cizim, cv2.COLOR_BGR2RGB))
    ax.set_xticks([])
    ax.set_yticks([])
    for kenar in ax.spines.values():
        kenar.set_visible(False)
    ax.set_title(f"Tahmin: {tam_yazi}", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(f"{t_cumle}\n{r_cumle}", fontsize=9.5, labelpad=10, color="#222222")
    plt.tight_layout()
    plt.show()


def goster_debug(im224, cizim, maske, secilen, tam_yazi, t_tah, t_ned, r_tah, r_ned, r_det):
    """Sunum ve hata ayıklama için 4 panelli adım adım görsel özet çizer."""
    ayar = alg.ESIKLER_RUTBE
    pay = ayar["MERKEZ_PAY_PX"]
    gri = cv2.bilateralFilter(cv2.cvtColor(im224, cv2.COLOR_BGR2GRAY), ayar["BILAT_D"], ayar["BILAT_SIGMA"], ayar["BILAT_SIGMA"])
    kenar = cv2.Canny(gri, ayar["CANNY_ALT"], ayar["CANNY_UST"])

    fig, ax = plt.subplots(2, 2, figsize=(9.5, 8.8))
    ax[0, 0].imshow(cv2.cvtColor(cizim, cv2.COLOR_BGR2RGB))
    if r_tah == "RESIM":
        mp = alg.ESIKLER["RESIM_MERKEZ_PAY"]
        ax[0, 0].add_patch(plt.Rectangle((mp, mp), 224 - 2 * mp, 224 - 2 * mp, fill=False, edgecolor="red", ls="--", lw=1.5))
    ax[0, 0].set_title(f"1) Seçilen Simgeler (n={len(secilen)})")

    ax[0, 1].imshow(maske, cmap="gray")
    ax[0, 1].set_title("2) HSV Aday Maskesi (Kırmızı ∪ Koyu)")

    ax[1, 0].imshow(kenar, cmap="gray")
    ax[1, 0].add_patch(plt.Rectangle((pay, pay), 224 - 2 * pay, 224 - 2 * pay, fill=False, edgecolor="cyan", ls="--", lw=1.2))
    ax[1, 0].set_title(f"3) Bilateral + Canny (merkez={r_det['kenar_yog']:.3f})")

    ax[1, 1].axis("off")
    satirlar = [
        f"TAHMİN: {tam_yazi}",
        f"Takım: {t_tah} ({t_ned})",
        f"Rütbe: {r_tah} ({r_ned})",
        f"Merkez Canny: {r_det['kenar_yog']:.3f} (alt={ayar['RESIM_KENAR_ALT']}, üst={ayar['RESIM_KENAR_UST']})",
        "",
    ]
    if secilen:
        hsv = cv2.cvtColor(im224, cv2.COLOR_BGR2HSV)
        medyan = dict(zip(alg.OZ_ADLARI, np.median([alg.blob_ozellik(c, im224, hsv) for c in secilen], axis=0)))
        satirlar.append("Medyan Blob Özellikleri:")
        for ad in ("alan", "solidity", "kirmizi_oran", "hu3", "tepe_say", "dikdortgen", "kusur_say", "cevre_oran", "kose"):
            satirlar.append(f"  {ad:13s}: {medyan[ad]:.3f}")
    ax[1, 1].text(0.03, 0.96, "\n".join(satirlar), va="top", family="monospace", fontsize=9.5)
    ax[1, 1].set_title("4) Karar ve Özellik Özeti")

    for eksen in (ax[0, 0], ax[0, 1], ax[1, 0]):
        eksen.set_xticks([])
        eksen.set_yticks([])
    fig.suptitle(f"Debug Görünümü — {tam_yazi}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def main(argv=None):
    """Komut satırı giriş noktası."""
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        sys.exit("Kullanım: python uygulama/demo.py <resim_yolu> [--kes] [--debug]")

    img = alg.oku(args[0])
    if img is None:
        sys.exit("Görsel okunamadı.")

    im224, onisleme_modu = alg.hazirla_224(img, zorla_kes=("--kes" in args))
    t_tah, t_ned, r_tah, r_ned, r_det = alg.tam_kart_tahmin(im224)
    tam_yazi, t_cumle, r_cumle = aciklama_olustur(t_tah, t_ned, r_tah, r_ned, r_det)
    print(f"Tahmin: {tam_yazi}  [{onisleme_modu}]\n  {t_cumle}\n  {r_cumle}")

    maske, secilen = gorsel_konturlari_sec(im224, t_ned, r_tah, r_det)
    cizim = cv2.drawContours(im224.copy(), secilen, -1, (0, 255, 0), 2)

    if "--debug" in args:
        goster_debug(im224, cizim, maske, secilen, tam_yazi, t_tah, t_ned, r_tah, r_ned, r_det)
    else:
        goster_ozet(cizim, tam_yazi, t_cumle, r_cumle)


if __name__ == "__main__":
    main()

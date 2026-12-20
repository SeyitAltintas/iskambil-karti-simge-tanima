"""
Kendi kartlarım: iki önişleme yöntemini ayrı ayrı gösterir (hangisinin seçileceğine SONUCA BAKARAK karar verilmez).
  (1) dolgulu : en/boy oranı korunur, 224x224 beyaz tuvale ortalanır (kucult_dolgulu_224)
  (2) gerdirilmiş : bağımsız testteki önişleme: kartı bul + perspektifle kareye gerdir (karti_kes_224)
cekirdek.py'ye dokunmaz. Çıktı: ciktilar/g_kendi_kartlarim_iki_onisleme.png ve sonuc_kendi_kartlarim_iki_onisleme.json
"""
import os, json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cekirdek import (TAKIMLAR, esik_kontrol, kart_bulma_kontrol, oku, kucult_dolgulu_224, karti_kes_224,
                      kart_tahmin, adaylari_bul, aday_filtrele, grup_sec, kart_ozellik)

esik_kontrol(); kart_bulma_kontrol()
KLASOR = r"C:\Users\seyit\Desktop\kendi_kartlarim"
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ciktilar")

kayitlar = []
for t in TAKIMLAR:
    alt = os.path.join(KLASOR, t)
    for ad in sorted(os.listdir(alt)):
        if ad.lower().endswith((".jpg", ".jpeg", ".png")):
            img = oku(os.path.join(alt, ad))
            satir = dict(dosya=ad, gercek=t)
            im_a = kucult_dolgulu_224(img)
            satir["dolgulu"] = dict(zip(("tahmin", "kaynak"), kart_tahmin(im_a)))
            kes, _, _, yontem, tetik = karti_kes_224(img)
            if kes is None:
                satir["gerdirilmis"] = dict(tahmin="kart bulunamadi", kaynak=yontem)
            else:
                satir["gerdirilmis"] = dict(zip(("tahmin", "kaynak"), kart_tahmin(kes)))
                satir["gerdirilmis"]["kose_yontemi"] = yontem
                satir["gerdirilmis"]["iki_gecis"] = bool(tetik)
            for anahtar, im in (("dolgulu", im_a), ("gerdirilmis", kes)):
                if im is not None:
                    r = kart_ozellik(im)
                    satir[anahtar]["n_blob"] = int(r["n"]) if r else 0
            satir["_im"] = (im_a, kes)
            kayitlar.append(satir)

print(f"{'dosya':18s} {'gerçek':9s} | {'dolgulu':34s} | gerdirilmiş (karti_kes_224)")
for s in kayitlar:
    d, g = s["dolgulu"], s["gerdirilmis"]
    print(f"{s['dosya']:18s} {s['gercek']:9s} | {d['tahmin']:9s} ({d['kaynak']}, n={d.get('n_blob')}) {'DOĞRU' if d['tahmin']==s['gercek'] else 'yanlış/yok':10s} | "
          f"{g['tahmin']:9s} ({g['kaynak']}, n={g.get('n_blob')}) {'DOĞRU' if g['tahmin']==s['gercek'] else 'yanlış/yok'}")
N = len(kayitlar)
for anahtar in ("dolgulu", "gerdirilmis"):
    karar = sum(1 for s in kayitlar if s[anahtar]["tahmin"] not in ("emin degil", "kart bulunamadi"))
    dogru = sum(1 for s in kayitlar if s[anahtar]["tahmin"] == s["gercek"])
    print(f"[{anahtar}] karar {karar}/{N} | karar verilenlerde doğru {dogru}/{karar} | uçtan uca {dogru}/{N}  (n={N} <30: GÜVENİLMEZ, gözlem amaçlı)")

plt.figure(figsize=(3.4 * N, 7.6))
for i, s in enumerate(kayitlar):
    for satir_no, (anahtar, im) in enumerate((("dolgulu", s["_im"][0]), ("gerdirilmis", s["_im"][1]))):
        plt.subplot(2, N, satir_no * N + i + 1)
        if im is not None:
            cz = im.copy()
            _, kt = adaylari_bul(im); cv2.drawContours(cz, grup_sec(aday_filtrele(kt)), -1, (0, 255, 0), 2)
            plt.imshow(cv2.cvtColor(cz, cv2.COLOR_BGR2RGB))
        plt.title(f"{s['dosya']} [{anahtar}]\nG:{s['gercek']} -> T:{s[anahtar]['tahmin']}", fontsize=8); plt.axis("off")
plt.suptitle("Kendi kartlarım: üst = dolgulu küçültme, alt = kart bul + kareye gerdir (karti_kes_224)")
plt.savefig(os.path.join(CIKTI, "g_kendi_kartlarim_iki_onisleme.png"), dpi=110, bbox_inches="tight")
json.dump([{k: v for k, v in s.items() if k != "_im"} for s in kayitlar],
          open(os.path.join(CIKTI, "sonuc_kendi_kartlarim_iki_onisleme.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

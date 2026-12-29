# İskambil Kartı Simge ve Rütbe Tanıma (Klasik Görüntü İşleme)

Üniversite **Görüntü İşleme** dersi projesi. İskambil kartı görüntülerinden **takım** (`Kupa`, `Karo`, `Maça`, `Sinek`) ve **rütbe** (`As`, `2..10`, `RESİM`) bilgisini yalnızca **klasik görüntü işleme yöntemleriyle** tanır.

- **Kullanılanlar:** OpenCV, NumPy, Matplotlib, Tkinter (HSV renk uzayı, Otsu/Canny, morfolojik açma-kapama, kontur analizi, `convexHull`, `convexityDefects`, `approxPolyDP`, `minAreaRect`, Hu momentleri, radyal tepe profili, `bilateralFilter`, `warpPerspective`).
- **Kullanılmayanlar:** Derin öğrenme, `sklearn`, YOLO veya hazır sınıflandırıcı yoktur; tüm kurallar ve eşikler eğitim kümesinden seçilip dondurulmuştur.

---

## Kurulum ve Çalıştırma

```bash
pip install opencv-python numpy matplotlib pillow

# 1) Sade masaüstü arayüzü (tek tıkla kart seç, otomatik kes + tanı + 4 panelli Debug):
python baslat.py

# 2) Komut satırından tek kart deneme:
python baslat.py "playing-cards-master\img\cards-[S7]-002.jpg" --debug

# 3) Tüm veri setlerinde toplu doğruluk raporu (VALID, TEST, bağımsız telefon seti):
python baslat.py --test
```

---

## Proje Yapısı (Çalışma Sırasına Göre)

```
.
├── baslat.py                       # Tek giriş noktası (arayüz, --test veya tek kart CLI)
├── algoritma/                      # Klasik görüntü işleme çekirdeği (çalışma sırasıyla 0 → 4)
│   ├── __init__.py                 # Tek çatıdan dışa aktarım
│   ├── adim0_ayarlar.py            # Sabitler ve dondurulmuş eşikler (ESIKLER, KART_BULMA)
│   ├── adim1_kart_hazirla.py       # Resmi oku, kartı bul (Otsu / Canny) ve 224×224 düzleştir
│   ├── adim2_simge_bul.py          # HSV kırmızı+koyu maske, filtreleme ve benzer alanlı grup seçimi
│   ├── adim3_takim_tani.py         # 9 dönmeye dayanıklı özellik, güven kontrolü ve 3'lü oylama
│   └── adim4_rutbe_tani.py         # Bilateral+Canny (RESİM), merkez As ve pip sayımı (2..10)
├── uygulama/                       # Kullanıcı arayüzü, CLI demo ve toplu deneyler
│   ├── arayuz.py                   # Dosya seçme butonlu sade masaüstü arayüzü (Tkinter)
│   ├── demo.py                     # Tek kart CLI ve 4 panelli Debug görselleştirmesi
│   └── deneyler.py                 # Toplu değerlendirme (VALID, TEST, bağımsız f_deg)
├── ciktilar/                       # Değerlendirme grafikleri (v3_gelisim_ozeti.png vb.) ve ham sonuçlar
└── README.md
```

---

## Değerlendirme Sonuçları (Final v3 — Dondurulmuş Eşikler)

Sistem emin olmadığı kartlarda yanlış tahmin yapmak yerine `"emin değil"` der. Bu nedenle hem **karar verilenlerde doğruluk** hem **uçtan uca doğruluk** (tüm kartlar paydada) birlikte raporlanır:

| Veri Kümesi | Takım (Doğruluk / Uçtan Uca) | Rütbe (Doğruluk / Uçtan Uca) | Tam Kart (Doğruluk / Uçtan Uca) |
|---|---:|---:|---:|
| **Kaggle VALID** (`N=260`) | %85,9 / **%77,3** | %88,0 / **%64,6** | %80,0 / **%55,4** |
| **Kaggle TEST** (`N=260`) | %85,1 / **%70,4** | %77,3 / **%58,9** | %70,3 / **%49,2** |
| **Bağımsız Telefon (`f_deg`)** (`N=156`) | **%97,8** / **%86,5** | %76,4 / **%62,2** | %75,0 / **%55,8** |

> Bağımsız telefon fotoğraflarında sayılı kartlar (`2..10`) takım doğruluğu **%100,0 (104/104)**, uçtan uca **%96,3**'tür. Öncesi/sonrası gelişim grafiği: [`ciktilar/grafikler/v3_gelisim_ozeti.png`](ciktilar/grafikler/v3_gelisim_ozeti.png).

---

## Sınırlar

- Tek ve standart (beyaz zeminli, kırmızı/siyah simgeli) kartlar için tasarlanmıştır; aynı karede çoklu/üst üste kart veya siyah/altın özel tasarım desteler kapsam dışıdır.
- Resim kartları tek `RESİM` sınıfında toplanır (`J / Q / K` harf OCR ayrımı yapılmaz).

---

## Veri Setleri ve Atıflar

Veri dosyaları repoya dahil değildir (`.gitignore`: `archive/`, `playing-cards-master/`, `*.pkl`).

- **Kaggle — Cards Image Dataset Classification** (`gpiosenka`, lisans: **CC0: Public Domain**): https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification → `archive/`
- **dip-course/playing-cards** (`lordloh/playing-cards` fork'u, akademik atıfla kullanım): https://github.com/dip-course/playing-cards → `playing-cards-master/img/`

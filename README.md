<div align="center">

# ♠ ♥ İskambil Kartı Simge ve Rütbe Tanıma ♦ ♣

**Yalnızca Klasik Görüntü İşleme (OpenCV + NumPy) ile Uçtan Uca Kart Tanıma Sistemi**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Klasik%20CV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![No Deep Learning](https://img.shields.io/badge/Derin%20%C3%96%C4%9Frenme-YOK-2ea44f?style=flat-square)
![License](https://img.shields.io/badge/Kaggle%20Veri-CC0-lightgrey?style=flat-square)

*Derin öğrenme, `sklearn`, YOLO veya hazır sınıflandırıcı kullanmadan;*  
*ham telefon fotoğrafından **4 takım** (`Kupa`, `Karo`, `Maça`, `Sinek`) ve **11 rütbe** (`As`, `2..10`, `RESİM`) tahmini.*

</div>

---

## 📊 Özet Sonuçlar (Başlangıç → Final v3)

![Başlangıçtan Final v3'e Gelişim Özeti](ciktilar/grafikler/v3_gelisim_ozeti.png)

Sistem emin olmadığı kartlarda yanlış tahmin üretmek yerine **`"emin değil"`** diyerek geri çekilir. Tüm eşikler yalnızca eğitim kümesinden seçilip dondurulmuştur:

| Veri Kümesi | Takım *(Doğruluk / Uçtan Uca)* | Rütbe *(Doğruluk / Uçtan Uca)* | Tam Kart *(Doğruluk / Uçtan Uca)* |
|---|---:|---:|---:|
| **Kaggle VALID** (`N=260`) | %85,9 / **%77,3** | %88,0 / **%64,6** | %80,0 / **%55,4** |
| **Kaggle TEST** (`N=260`) | %85,1 / **%70,4** | %77,3 / **%58,9** | %70,3 / **%49,2** |
| **Bağımsız Telefon (`f_deg`)** (`N=156`) | **%97,8** / **%86,5** | %76,4 / **%62,2** | %75,0 / **%55,8** |
| **Bağımsız 52 Kart** *(çoğunluk oyu)* | **%100,0** *(48/48)* / **%92,3** | %92,1 / **%67,3** | **%94,1** / **%61,5** |

> Bağımsız telefon fotoğraflarında sayılı kartlar (`2..10`) takım doğruluğu **%100,0 (104/104)**, uçtan uca **%96,3**'tür.

---

## 🚀 Hızlı Başlangıç

```bash
pip install opencv-python numpy matplotlib pillow

# 1) Sade masaüstü arayüzü (tek tıkla kart seç, otomatik kes + tanı + 4 panelli Debug)
python baslat.py

# 2) Komut satırından tek kart deneme ve 4 panelli Debug görünümü
python baslat.py "playing-cards-master\img\cards-[S7]-002.jpg" --debug

# 3) Tüm veri setlerinde toplu değerlendirme raporu (VALID, TEST, bağımsız f_deg)
python baslat.py --test
```

---

## 🔍 Yöntem ve Görsel Akış

### 1. Neden Sabit Köşe ROI'den Vazgeçtik?
İlk denemede sol üst köşeden sabit bir pencere kesildi; ancak eğik, elde tutulan veya arka planlı kartların yaklaşık yarısında simge pencere dışında kaldı. Bu yüzden **otomatik perspektif düzeltme + tüm kartta konumdan bağımsız simge arama** yaklaşımına geçildi:

![Sabit Köşe ROI İncelemesi](ciktilar/grafikler/takim/a2_roi_20kart.png)

### 2. Otomatik Kart Bulma ve Perspektif Düzeltme (`algoritma/adim1_kart_hazirla.py`)
`hazirla_224`, görüntünün kesilmeye ihtiyacı olup olmadığını otomatik anlar. Masa üstü fotoğraflarda HSV beyazlık skoru (`V - 2*S`) + Otsu (açık/beyaz zeminlerde `Canny` kenar yedeği) ile kartın 4 köşesi bulunur (`approxPolyDP`), yataysa 90° dikey çevrilir ve `cv2.warpPerspective` ile `224×224` düzleştirilir:

![Telefon Fotoğraflarından Kart Kesme ve Düzleştirme](ciktilar/grafikler/takim/f2_onisleme_20kart.png)

### 3. HSV Maskesi, Eleme ve Ana Grup Seçimi (`algoritma/adim2_simge_bul.py`)
Kırmızı ve uyarlamalı koyu (`0.6 × median(V)`) maskeleri birleştirilir. Alan, kenar, en/boy (`≤ 2,2`) ve dışbükey doluluk (`solidity ≥ 0,70`) eleklerinden sonra `grup_sec`, `(adet²) × ortalama alan` skoruyla ortadaki ana simge grubunu seçer:

![Aday Simge Bulma ve Grup Seçimi](ciktilar/grafikler/takim/b1_adaylar_20kart.png)

### 4. Takım & Rütbe İş Birliği (`adim3_takim_tani.py` & `adim4_rutbe_tani.py`)
- **Rütbe:** Önce `bilateralFilter + Canny` ile merkez çizgi yoğunluğu (**`RESİM`**), ardından merkezde benzersiz tek büyük pip (**`As`**), son olarak köşe ayıklama + pip sayımı (**`2..10`**).
- **Takım:** Seçilen simgelerin 9 dönmeye dayanıklı özelliğinin medyanı alınır; güven kapısından (`alan_cv`, `sol_std`) geçerse 3'lü oylama yapılır (**Karo/Kupa:** `hu3`, radyal tepe, dikdörtgenlik; **Sinek/Maça:** `convexityDefects` çentik, çevre oranı, köşe).
- **İş birliği (`tam_kart_tahmin`):** Rütbe `RESİM` ise ortadaki figür kapatılıp köşe/dar yan şeritten; `As` ise doğrudan merkez simgeden takım okunur.

---

## 📁 Proje Yapısı

```text
.
├── baslat.py                       # Tek giriş noktası (arayüz / --test / tek kart CLI)
├── algoritma/                      # Saf klasik görüntü işleme çekirdeği (çalışma sırasıyla 0 → 4)
│   ├── __init__.py                 # Tek çatıdan dışa aktarım
│   ├── adim0_ayarlar.py            # Sabitler ve dondurulmuş eşikler (ESIKLER, KART_BULMA)
│   ├── adim1_kart_hazirla.py       # Resmi oku, kartı bul (Otsu / Canny) ve 224×224 düzleştir
│   ├── adim2_simge_bul.py          # HSV kırmızı+koyu maske, filtreleme ve grup seçimi
│   ├── adim3_takim_tani.py         # 9 dönmeye dayanıklı özellik, güven kontrolü ve 3'lü oylama
│   └── adim4_rutbe_tani.py         # Bilateral+Canny (RESİM), merkez As ve pip sayımı (2..10)
├── uygulama/                       # Kullanıcı arayüzü, CLI demo ve toplu deneyler
│   ├── arayuz.py                   # Dosya seçme butonlu sade masaüstü arayüzü (Tkinter)
│   ├── demo.py                     # Tek kart CLI ve 4 panelli Debug görselleştirmesi
│   └── deneyler.py                 # Toplu değerlendirme (VALID, TEST, bağımsız f_deg)
├── ciktilar/                       # Değerlendirme grafikleri ve ham sonuçlar
└── README.md
```

---

## ⚠️ Bilinen Sınırlar

- Tek ve standart (beyaz zeminli, kırmızı/siyah simgeli) kartlar için tasarlanmıştır; aynı karede çoklu/üst üste kart veya siyah/altın özel tasarım desteler kapsam dışıdır.
- Resim kartları tek `RESİM` sınıfında toplanır (`J / Q / K` harf OCR ayrımı yapılmaz).

---

## 📚 Veri Setleri ve Atıflar

Veri dosyaları repoya dahil değildir (`.gitignore`: `archive/`, `playing-cards-master/`, `*.pkl`).

- **Kaggle — Cards Image Dataset Classification** (`gpiosenka`, lisans: **CC0: Public Domain**): https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification → `archive/`
- **dip-course/playing-cards** (`lordloh/playing-cards` fork'u, akademik atıfla kullanım): https://github.com/dip-course/playing-cards → `playing-cards-master/img/`

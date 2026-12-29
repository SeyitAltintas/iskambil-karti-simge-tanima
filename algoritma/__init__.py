"""
İskambil Kartı Simge ve Rütbe Tanıma — Klasik Görüntü İşleme Paketi
===================================================================
Çalışma sırasına göre 5 modül:
    0) adim0_ayarlar       — Sabitler ve dondurulmuş eşikler
    1) adim1_kart_hazirla  — Fotoğrafı oku, kartı bul, 224x224 düzleştir
    2) adim2_simge_bul     — HSV maske, filtreleme, grup seçimi
    3) adim3_takim_tani    — 9 özellik, güven kontrolü, takım oylama
    4) adim4_rutbe_tani    — Rütbe tanıma (RESİM, As, 2..10) ve tam_kart_tahmin
"""
from algoritma.adim0_ayarlar import (
    TAKIMLAR, RESIM_KARTLARI, OZ_ADLARI,
    ESIKLER, ESIKLER_DONDURULDU, KART_BULMA, KART_BULMA_DONDURULDU,
    esik_kontrol, kart_bulma_kontrol, rank_grubu,
)
from algoritma.adim1_kart_hazirla import (
    oku, kucult_dolgulu_224, kart_kontur_bul, kart_kontur_bul_kenar,
    koseleri_sirala, dort_kose_bul, kenar_ahsap_orani, hazirla_224, karti_kes_224,
)
from algoritma.adim2_simge_bul import (
    adaylari_bul, aday_filtrele, merkez_disi_filtre, yan_serit_filtre, grup_sec,
)
from algoritma.adim3_takim_tani import (
    radyal_profil, tepe_bul, blob_ozellik, takim_oyla, _adaydan_tahmin, kart_tahmin,
)
from algoritma.adim4_rutbe_tani import (
    RANK_ETIKET, ESIKLER_RUTBE, ESIKLER_RUTBE_DONDURULDU,
    esik_rutbe_kontrol, rutbe_adaylari_bul, merkez_kenar_yogunlugu,
    kose_ayikla, tek_merkez_as_bul, rutbe_tahmin, tam_kart_tahmin,
)

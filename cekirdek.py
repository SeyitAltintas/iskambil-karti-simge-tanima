"""
İskambil Kartı Simge Tanıma — Çekirdek Çatı Modülü
==================================================
Algoritma öğrenme ve okuma kolaylığı için çalışma sırasına göre 4 dosyaya ayrılmıştır:
    1) adim0_ayarlar.py       — Sabitler ve dondurulmuş eşikler
    2) adim1_kart_hazirla.py  — Resmi oku, kartı bul, 224x224 düzleştir
    3) adim2_simge_bul.py     — HSV maske, filtreleme, grup seçimi
    4) adim3_takim_tani.py    — 9 özellik, güven kontrolü, takım oylama

Bu dosya mevcut tüm `import cekirdek` çağrılarının sorunsuz çalışması için hepsini dışa aktarır.
"""
from adim0_ayarlar import (
    TAKIMLAR, RESIM_KARTLARI, OZ_ADLARI,
    ESIKLER, ESIKLER_DONDURULDU, KART_BULMA, KART_BULMA_DONDURULDU,
    esik_kontrol, kart_bulma_kontrol, rank_grubu,
)
from adim1_kart_hazirla import (
    oku, kucult_dolgulu_224, kart_kontur_bul, kart_kontur_bul_kenar,
    koseleri_sirala, dort_kose_bul, kenar_ahsap_orani, hazirla_224, karti_kes_224,
)
from adim2_simge_bul import (
    adaylari_bul, aday_filtrele, merkez_disi_filtre, yan_serit_filtre, grup_sec,
)
from adim3_takim_tani import (
    radyal_profil, tepe_bul, blob_ozellik, takim_oyla, _adaydan_tahmin, kart_tahmin,
)

if __name__ == "__main__":
    import demo
    demo.main()

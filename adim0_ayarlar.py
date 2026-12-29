"""
ADIM 0 — Sabitler ve Dondurulmuş Eşikler
========================================
Tüm eşikler yalnızca eğitim kümesinden seçilip dondurulmuştur.
"""

TAKIMLAR = ["hearts", "diamonds", "spades", "clubs"]
RESIM_KARTLARI = ["jack", "queen", "king"]
OZ_ADLARI = [
    "alan", "solidity", "kose", "kusur_say",
    "kirmizi_oran", "tepe_say", "cevre_oran", "dikdortgen", "hu3",
]

ESIKLER = dict(
    # Renk maskesi (HSV)
    KIRMIZI_H1=10, KIRMIZI_H2=170, KIRMIZI_S=110, KIRMIZI_V=60,
    KOYU_V=80, KOYU_V_MAX=140, KOYU_ORAN=0.6, ZEMIN_ALAN_ORAN=0.25,
    # Aday simge filtreleri
    ALAN_MIN=40, ALAN_MAX=12000, EN_BOY_MAX=2.2, SOLIDITY_MIN=0.70,
    KENAR_PAYI=1, ALAN_TOLERANS=0.35, DEFECT_DERIN=0.06,
    # Renk ve şekil oylama eşikleri (DM: diamonds/hearts, SC: clubs/spades)
    RENK_KIRMIZI_ORAN=0.5,
    DM_HU3=3.33, DM_TEPE=3.0, DM_DIKDORTGEN=0.759, DM_MIN_OY=1,
    SC_KUSUR_SAY=3.5, SC_CEVRE_ORAN=1.131, SC_KOSE=11, SC_MIN_OY=2,
    # Güven kontrolü ve resim kartı kenar şeritleri
    GRUP_MIN_BLOB=2, GRUP_ALAN_CV=0.225, GRUP_SOL_STD=0.06,
    TEK_BLOB_KABUL=True, TEK_ALAN_MIN=2500, TEK_SOL_MIN=0.80,
    RESIM_MERKEZ_PAY=50, RESIM_YAN_SERIT=40,
)
# Eşikleri kilitle (testte hile/değişiklik olmasın)
ESIKLER_DONDURULDU = dict(ESIKLER)

KART_BULMA = dict(
    # 1. geçiş: beyazlık skoru + Otsu
    UZUN_KENAR=1000, BEYAZLIK_K_S=2.0,
    ALAN_MIN_ORAN=0.05, ALAN_MAX_ORAN=0.75, MORF_KAPAMA_1=15, MORF_ACMA_1=7,
    EPS_LIST=(0.02, 0.03, 0.04, 0.05, 0.06),
    # 2. geçiş: kenarda ahşap masa kaldıysa tekrar kırpma
    IKI_GECIS=True, IKI_GECIS_AHSAP_ESIK=0.05,
    ALAN_MIN_ORAN_2=0.40, ALAN_MAX_ORAN_2=0.98, MORF_KAPAMA_2=7, MORF_ACMA_2=3,
    # Açık zemin yedeği: Canny kenar + kapama
    KENAR_CANNY_ALT=30, KENAR_CANNY_UST=100, KENAR_KAPAMA=9, KENAR_ALAN_MAX=0.96,
    KENAR_SERIT_PX=6, WARP_MOD="kare",
)
KART_BULMA_DONDURULDU = dict(KART_BULMA)


def esik_kontrol():
    """ESIKLER sözlüğünün deney sırasında değişmediğini doğrular."""
    assert ESIKLER == ESIKLER_DONDURULDU, "ESIKLER değiştirilmiş!"


def kart_bulma_kontrol():
    """KART_BULMA sözlüğünün deney sırasında değişmediğini doğrular."""
    assert KART_BULMA == KART_BULMA_DONDURULDU, "KART_BULMA değiştirilmiş!"


def rank_grubu(rank):
    """Rütbe adını 'as', 'resim' veya 'sayili' üst grubuna eşler."""
    if rank == "ace":
        return "as"
    if rank in RESIM_KARTLARI:
        return "resim"
    return "sayili"

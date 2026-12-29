"""
İskambil Kartı Simge ve Rütbe Tanıma — Ana Giriş Noktası
========================================================
Kullanım:
    python baslat.py                                              -> Masaüstü arayüzünü açar
    python baslat.py --test                                       -> Toplu deney raporunu çalıştırır
    python baslat.py "playing-cards-master\\img\\cards-[S7]-002.jpg" --debug  -> Tek kart CLI/Debug
"""
import sys

if __name__ == "__main__":
    if "--test" in sys.argv:
        from uygulama import deneyler
        deneyler.main()
    elif len(sys.argv) > 1:
        from uygulama import demo
        demo.main(sys.argv[1:])
    else:
        from uygulama import arayuz
        arayuz.main()

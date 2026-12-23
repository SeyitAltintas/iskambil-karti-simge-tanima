"""
İskambil Kartı Simge ve Rütbe Tanıma — Sade Masaüstü Arayüzü
============================================================
Komut satırına dosya yolu yazmadan, tek tıkla kart resmi seçip
takım + rütbe tespiti yapmak için kullanılır.

Çalıştırma:
    python arayuz.py
"""
import os
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import cekirdek as ck
import rutbe as rb
import demo


class KartTanimaArayuzu:
    def __init__(self, pencere):
        self.pencere = pencere
        self.pencere.title("İskambil Kartı Simge ve Rütbe Tanıma")
        self.pencere.configure(bg="#f5f6f8")
        self.pencere.resizable(False, False)

        self.secili_yol = None
        self.son_veri = None
        self.foto_ref = None
        self.kes_degisken = tk.BooleanVar(value=True)

        # Üst kontrol çubuğu
        ust = tk.Frame(pencere, bg="#f5f6f8", padx=16, pady=12)
        ust.pack(fill="x")

        tk.Button(
            ust, text="Kart Resmi Seç", command=self.resim_sec,
            bg="#1f6feb", fg="white", activebackground="#1158c7", activeforeground="white",
            font=("Segoe UI", 10, "bold"), padx=14, pady=6, relief="flat", cursor="hand2",
        ).pack(side="left")

        tk.Checkbutton(
            ust, text="Telefon Fotoğrafı (Kartı Kes)", variable=self.kes_degisken,
            command=self.yeniden_tani, bg="#f5f6f8", font=("Segoe UI", 10), cursor="hand2",
        ).pack(side="left", padx=(14, 8))

        self.debug_buton = tk.Button(
            ust, text="Debug (4 Panel)", command=self.debug_ac, state="disabled",
            bg="#e1e4e8", fg="#24292e", font=("Segoe UI", 10), padx=10, pady=5, relief="flat", cursor="hand2",
        )
        self.debug_buton.pack(side="right")

        # Görsel alanı
        self.gorsel_etiket = tk.Label(
            pencere, text="Başlamak için 'Kart Resmi Seç' butonuna tıklayın.",
            width=46, height=18, bg="white", fg="#666666",
            font=("Segoe UI", 10), relief="solid", bd=1,
        )
        self.gorsel_etiket.pack(padx=16, pady=(0, 10))

        # Dosya adı ve sonuç metinleri
        self.dosya_etiket = tk.Label(pencere, text="", bg="#f5f6f8", fg="#555555", font=("Segoe UI", 9))
        self.dosya_etiket.pack()

        self.sonuc_etiket = tk.Label(pencere, text="Tahmin: —", bg="#f5f6f8", fg="#111111", font=("Segoe UI", 15, "bold"))
        self.sonuc_etiket.pack(pady=(4, 2))

        self.aciklama_etiket = tk.Label(
            pencere, text="", bg="#f5f6f8", fg="#333333",
            font=("Segoe UI", 10), justify="center", wraplength=440,
        )
        self.aciklama_etiket.pack(padx=16, pady=(0, 14))

    def resim_sec(self):
        yol = filedialog.askopenfilename(
            title="İskambil Kartı Resmi Seç",
            filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tüm Dosyalar", "*.*")],
        )
        if not yol:
            return
        self.secili_yol = yol
        self.yeniden_tani()

    def yeniden_tani(self):
        if not self.secili_yol:
            return
        img = ck.oku(self.secili_yol)
        if img is None:
            messagebox.showerror("Hata", "Seçilen görsel okunamadı.")
            return

        im224 = ck.karti_kes_224(img) if self.kes_degisken.get() else ck.kucult_dolgulu_224(img)
        t_tah, t_ned, r_tah, r_ned, r_det = rb.tam_kart_tahmin(im224)
        tam_yazi, t_cumle, r_cumle = demo.aciklama_olustur(t_tah, t_ned, r_tah, r_ned, r_det)

        maske, secilen = demo.gorsel_konturlari_sec(im224, t_ned, r_tah, r_det)
        cizim = cv2.drawContours(im224.copy(), secilen, -1, (0, 255, 0), 2)
        self.son_veri = (im224, cizim, maske, secilen, tam_yazi, t_tah, t_ned, r_tah, r_ned, r_det)

        rgb = cv2.cvtColor(cizim, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((320, 320), Image.Resampling.LANCZOS)
        self.foto_ref = ImageTk.PhotoImage(pil_img)

        self.gorsel_etiket.configure(image=self.foto_ref, text="", width=320, height=320)
        self.dosya_etiket.configure(text=os.path.basename(self.secili_yol))
        self.sonuc_etiket.configure(text=f"Tahmin: {tam_yazi}")
        self.aciklama_etiket.configure(text=f"{t_cumle}\n{r_cumle}")
        self.debug_buton.configure(state="normal")

    def debug_ac(self):
        if self.son_veri is not None:
            demo.goster_debug(*self.son_veri)


def main():
    pencere = tk.Tk()
    KartTanimaArayuzu(pencere)
    pencere.mainloop()


if __name__ == "__main__":
    main()

# Tugas Image Captioning Budaya Bali

- `Caption_Bali.ipynb` memuat kode praproses, arsitektur, prediksi, evaluasi, dan pelatihan.
- Untuk menjalankan notebook, salin gambar dari dataset lokal ke `dataset/images/` dan berkas split lokal ke `caption_core/data/splits_tari175/`.
- `caption_core/outputs/` memuat checkpoint akhir ketiga model, konfigurasi, riwayat training, serta metrik dan prediksi.
- `laporan/` memuat [laporan final](laporan/Laporan_Image_Captioning_Budaya_Bali_Final.docx) dan versi revisi sebelumnya.
- `requirements.txt` memuat dependensi Python.

Buka terminal di folder ini dan jalankan:

```bash
python -m pip install -r requirements.txt
jupyter lab Caption_Bali.ipynb
```

Jalankan **Run All Cells** untuk mencoba satu gambar test dan melihat hasil evaluasi tersimpan.
Ubah `MODEL` untuk memilih checkpoint dan `IMAGE_PATH` untuk mencoba gambar lain.
Aktifkan `EVALUATE` atau `TRAIN` di bagian terkait untuk menjalankan eksperimen baru.
Untuk memindahkan paket ke komputer lain, salin folder ini secara utuh.

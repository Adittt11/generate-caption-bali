# Proyek Image Captioning Budaya Bali

| Folder | Isi |
|---|---|
| [01_Training_Model](01_Training_Model/README.md) | Notebook training, inferensi lokal, evaluasi, checkpoint, dan laporan final. |
| [02_Scraping_Gambar](02_Scraping_Gambar/README.md) | Notebook unduhan gambar dan metadata Wikimedia Commons. |
| [03_Generate_Caption](03_Generate_Caption/README.md) | Notebook template anotasi dan pembuatan label caption dengan Gemini. |
| [04_API](04_API/README.md) | FastAPI untuk prediksi CNN-LSTM atau CNN-GPT-2, checkpoint, dan panduan Postman. |

Untuk mengumpulkan data baru, jalankan notebook scraping lalu notebook generate caption. Label Gemini merupakan draf yang ditinjau sebelum dipakai sebagai data latih. Notebook training menggunakan split eksperimen `tari175` yang sudah disertakan. API dapat langsung dijalankan dari checkpoint yang ada.

## Lingkungan Python dengan uv

Gunakan Python 3.12. Dari folder utama repository, pasang dependensi keempat bagian sesuai `uv.lock`.

```bash
uv sync --locked --all-groups
```

Untuk menjalankan API saja, masuk ke folder `04_API` dan pilih grup `api`.

```bash
cd 04_API
uv run --locked --group api uvicorn api.src.main:app --host 127.0.0.1 --port 8000
```

Grup `training`, `scraping`, dan `caption` masing-masing menyediakan dependensi untuk notebook terkait. Jalankan notebook dari folder bagiannya agar jalur data sesuai. Letakkan dataset training dan berkas split di folder lokal sesuai [panduan training](01_Training_Model/README.md).

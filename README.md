# Proyek Image Captioning Budaya Bali

| Folder | Isi |
|---|---|
| [01_Training_Model](01_Training_Model/README.md) | Notebook training, inferensi lokal, evaluasi, 757 gambar, split eksperimen, checkpoint, dan laporan final. |
| [02_Scraping_Gambar](02_Scraping_Gambar/README.md) | Notebook unduhan gambar dan metadata Wikimedia Commons. |
| [03_Generate_Caption](03_Generate_Caption/README.md) | Notebook template anotasi dan pembuatan label caption dengan Gemini. |
| [04_API](04_API/README.md) | FastAPI untuk prediksi CNN-LSTM atau CNN-GPT-2, checkpoint, dan panduan Postman. |

Untuk mengumpulkan data baru, jalankan notebook scraping lalu notebook generate caption. Label Gemini merupakan draf yang ditinjau sebelum dipakai sebagai data latih. Notebook training menggunakan split eksperimen `tari175` yang sudah disertakan. API dapat langsung dijalankan dari checkpoint yang ada.

Jalankan perintah dari folder masing-masing. Bila port 8000 sudah dipakai, gunakan `--port 8001` saat memulai Uvicorn dan sesuaikan URL Postman.

Struktur sebelumnya tersedia di [arsip_struktur_lama](arsip_struktur_lama/).

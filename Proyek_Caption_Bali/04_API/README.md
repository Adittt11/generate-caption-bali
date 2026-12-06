# API Image Captioning Budaya Bali

API ini menerima gambar dan menghasilkan caption berbahasa Indonesia dari model yang dilatih pada dataset budaya Bali. Model bawaan adalah CNN-GPT-2.

## Struktur folder

```text
api/
├── README.md
├── app.py              # Jalur masuk kompatibel untuk api.app:app
└── src/
    ├── main.py         # Aplikasi FastAPI dan endpoint
    ├── helpers.py      # Memuat checkpoint dan menjalankan prediksi
    ├── models.py       # Skema respons JSON
    ├── validations.py  # Memeriksa ukuran dan membaca gambar
    └── exceptions.py   # Error HTTP untuk unggahan
```

## Menjalankan server lokal

Buka terminal di folder `04_API`, lalu jalankan perintah berikut.

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn api.src.main:app --host 127.0.0.1 --port 8000
```

Server memuat checkpoint saat mulai. Tunggu sampai terminal menampilkan `Application startup complete` dan biarkan terminal terbuka selama pengujian.

| Metode | URL lokal | Fungsi |
|---|---|---|
| GET | `http://127.0.0.1:8000/health` | Mengecek status dan model aktif |
| POST | `http://127.0.0.1:8000/caption` | Menghasilkan caption dari gambar |
| GET | `http://127.0.0.1:8000/docs` | Membuka dokumentasi interaktif di browser |

## Menguji di Postman

1. Buat request **GET** ke `http://127.0.0.1:8000/health` dan klik **Send**. Server yang siap mengembalikan **200 OK** dan `"status": "ok"`.
2. Buat request **POST** ke `http://127.0.0.1:8000/caption`.
3. Di **Body → form-data**, isi **Key** dengan `image` dan pilih tipe **File**.
4. Pilih file gambar, misalnya `dataset/images/tari_bali/0059.jpg`. Batas ukuran file adalah 10 MB.
5. Klik **Send**. Biarkan Postman mengisi header `Content-Type` secara otomatis.

Contoh respons **200 OK** untuk gambar `0059.jpg` dengan CNN-GPT-2 di CPU.

```json
{
  "filename": "0059.jpg",
  "caption": "seorang penari bali berpose dinamis di atas panggung dengan latar belakang gelap",
  "model": "CNN-gpt2",
  "device": "cpu"
}
```

Request yang sama bisa dikirim dari terminal.

```bash
curl -F 'image=@dataset/images/tari_bali/0059.jpg' http://127.0.0.1:8000/caption
```

## Memilih checkpoint dan perangkat

Secara bawaan API memuat `caption_core/outputs/cnn-gpt2-tari175/model.pt`. Atur `CAPTION_MODEL_DIR` ke folder checkpoint atau langsung ke file `model.pt`. Jalur relatif dihitung dari folder `04_API`. `CAPTION_DEVICE` menerima `auto`, `cpu`, `mps`, atau `cuda`. Nilai bawaannya adalah `auto`.

Contoh menjalankan CNN-LSTM di CPU.

```bash
CAPTION_MODEL_DIR=caption_core/outputs/cnn-lstm-tari175 CAPTION_DEVICE=cpu \
  python3 -m uvicorn api.src.main:app --host 127.0.0.1 --port 8000
```

## Jika request gagal

| Respons | Yang perlu diperiksa |
|---|---|
| 400 | File kosong. Pilih ulang file gambar. |
| 413 | Ukuran file melebihi 10 MB. Gunakan gambar yang lebih kecil. |
| 415 | File tidak bisa dibaca sebagai gambar. Coba JPG atau PNG yang valid. |
| 422 | Pastikan key bernama `image`, tipenya **File**, dan request memakai **form-data**. |
| Gagal terhubung | Pastikan server berjalan dan URL di Postman memakai port yang sama dengan terminal. |

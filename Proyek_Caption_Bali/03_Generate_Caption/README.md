# Generate label caption dengan Gemini

Dari folder ini, jalankan `python3 -m pip install -r requirements.txt` lalu buka `Generate_Label_Caption_LLM.ipynb` di Jupyter. Notebook membuat template anotasi dari hasil scraping di folder sebelah. Isi `GEMINI_MODEL`, aktifkan `RUN_GEMINI`, dan masukkan API key saat diminta untuk menghasilkan dua draf caption per gambar.

Hasil tersimpan di `data/annotations.csv`. Periksa draf caption sebelum mengisi kolom `reviewed` dengan `yes`.

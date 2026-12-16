# DAVN Skin: Klasifikasi Jenis Kulit dari Ulasan Female Daily

Prototipe Streamlit untuk Final Project Text Mining (Text Classification).
Anggota: Violita Karina Putri, Azizah Adilah, Aqila Ikhza, Najwa Aulia.

Model SVM linear (TF-IDF) dilatih dari 10.296 ulasan skincare Female Daily untuk memprediksi jenis kulit penulis ulasan: Combination, Oily, Dry, atau Normal.

## Cara menjalankan
Butuh Python 3.11 atau lebih baru.
```bash
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501.

## Halaman
1. **Analisis Ulasan**: kuis (aturan *wash-and-wait*) dan cerita bebas yang dianalisis model SVM, beserta produk yang paling direkomendasikan pengulas dengan jenis kulit yang sama.
2. **Rekomendasi Produk**: katalog 48 produk per kategori dan jenis kulit; detail produk berisi persentase rekomendasi per jenis kulit dan kata kunci ulasan (rekap data, bukan ML).
3. **Unggah Data**: klasifikasi banyak ulasan dari file CSV; kalau ada kolom jenis kulit, akurasi dan F1-macro dihitung otomatis.
4. **Tentang Model**: hasil evaluasi, confusion matrix, tujuh skenario pengujian, kata khas tiap jenis kulit, word cloud, dan alur pengolahan data.

## Struktur folder
```
app.py, inti.py, gaya.css, halaman/   kode aplikasi Streamlit
preprocessing.py, kamus_normalisasi.csv   preprocessing teks (sama dengan notebook)
model_jenis_kulit.joblib              model final
output/                               hasil notebook (evaluasi, rekap produk, grafik, word cloud)
notebook/                             notebook analisis lengkap (scraping gambar, EDA, skenario S1–S7)
scraper/femaledaily_scraper.py        script scraping ulasan
```
Semua file di `output/`, `model_jenis_kulit.joblib`, `preprocessing.py`, dan `kamus_normalisasi.csv` dihasilkan oleh `notebook/Notebook_Klasifikasi_Jenis_Kulit_v7.ipynb`.
Folder `gambar_produk/` tidak diunggah ke repository karena hak cipta gambar milik brand/Female Daily; aplikasi menampilkan gambar dari URL yang tercatat di `output/daftar_produk.csv`.

## Sumber data
Ulasan di-scraping mandiri dari https://reviews.femaledaily.com pada 12 Desember 2026 dengan `scraper/femaledaily_scraper.py`: 48 produk populer di 5 kategori (Facial Wash, Toner, Serum & Essence, Moisturizer, Sun Protection). Username penulis tidak disimpan.

Script membaca data JSON `__NEXT_DATA__` di setiap halaman Female Daily (tanpa Selenium), mengurutkan produk berdasarkan popularitas, lalu mengambil ulasan per produk dengan jeda acak 1,5–3 detik. Hasilnya `femaledaily_reviews_raw.csv` (11.200 ulasan: facial wash 4.800 dari 16 produk, kategori lain masing-masing 1.600 dari 8 produk; tanggal ulasan 7 Oktober 2020 s.d. 11 Desember 2026).
```bash
pip install requests pandas
python scraper/femaledaily_scraper.py
```
Ulasan di Female Daily terus bertambah, jadi menjalankan ulang script akan menghasilkan data yang sedikit berbeda dari dataset yang dipakai di notebook.
Kamus normalisasi: Colloquial Indonesian Lexicon (Salsabila dkk., 2018). Stemming: Sastrawi.
Aplikasi ini tugas kuliah dan tidak berafiliasi dengan Female Daily. Hasil bukan saran dermatologis.

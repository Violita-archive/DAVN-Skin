# DAVN Skin: Klasifikasi Jenis Kulit dari Ulasan Female Daily

Final Project mata kuliah Text Mining, topik Text Classification.
Departemen Statistika, Program Studi Sains Data, Fakultas Sains dan Analitika Data, Institut Teknologi Sepuluh Nopember, 2026.

Aplikasi: https://davn-skin.streamlit.app

## Kelompok 7
| Nama | NRP | Tahapan | Skenario Pengujian |
|---|---|---|---|
| Violita Karina Putri | 5052241009 | Pengumpulan data (scraping ulasan dan gambar produk) dan EDA | S4 – Variasi rasio data latih dan uji; S7 – Penambahan fitur produk |
| Azizah Adilah | 5052241027 | Text preprocessing dan ekstraksi fitur | S2 – Perbandingan metode ekstraksi fitur; S3 – Variasi tahapan preprocessing |
| Aqila Ikhza Kusumawardani | 5052241032 | Pemodelan dan evaluasi | S1 – Perbandingan algoritma; S5 – Tuning hyperparameter |
| Najwa Aulia | 5052241035 | Analisis hasil dan prototipe Streamlit | S6 – Penanganan ketidakseimbangan kelas; analisis kalimat orang pertama dan kuis |

Dosen pengampu: Dr. Dra. Kartika Fithriasari, M.Si; Dini Adni Navastra, S.Kom, M.Sc.; Nurul Fajrin Ariyani, S.Kom., M.Sc.


## Deskripsi proyek
Proyek ini berfokus pada klasifikasi jenis kulit penulis ulasan produk skincare berdasarkan teks ulasan yang dipublikasikan di Female Daily. Informasi jenis kulit yang tercantum pada profil pengguna Female Daily dimanfaatkan sebagai label untuk membangun model klasifikasi. Model dikembangkan untuk memprediksi jenis kulit penulis ke dalam empat kategori, yaitu Combination, Oily, Dry, dan Normal. Proyek ini didasari oleh terbatasnya ketersediaan informasi jenis kulit penulis ulasan pada platform lain, seperti e-commerce dan media sosial.

Tahapan proyek:
1. Scraping 11.200 ulasan dari 48 produk pada 5 kategori skincare.
2. Data cleaning hingga diperoleh 10.296 ulasan.
3. Text preprocessing: case folding, cleaning, tokenizing, normalisasi, stopword removal, dan stemming.
4. Ekstraksi fitur dengan BoW, Binary, dan TF-IDF (unigram dan bigram).
5. Pemodelan dengan KNN, Bayes classifier (Nearest Centroid), Multinomial Naive Bayes, Bernoulli Naive Bayes, dan SVM linear.
6. Tujuh skenario pengujian (S1–S7) dengan F1-macro sebagai metrik utama.
7. Penerapan model final pada prototipe Streamlit.

Hasil utama:
- Model final: SVM linear, TF-IDF unigram + bigram, C = 0,1, class_weight = 'balanced'.
- Pada data uji, F1-macro 0,360 dan accuracy 41,5%, lebih tinggi daripada baseline mayoritas (F1-macro 0,156).
- SVM linear signifikan lebih baik daripada Nearest Centroid dan Multinomial NB berdasarkan corrected resampled t-test.
- Pada klasifikasi dua kelas Oily dan Dry, F1-macro mencapai 0,621.

## Dataset
Dataset dikumpulkan secara mandiri oleh Kelompok 7 melalui scraping ulasan produk skincare di Female Daily.

| Keterangan | Nilai |
|---|---|
| Sumber | https://reviews.femaledaily.com |
| Metode | Scraping dengan Python `requests`; data dibaca dari JSON `__NEXT_DATA__` pada setiap halaman |
| Waktu scraping | 12 Desember 2026 |
| Rentang tanggal ulasan | 7 Oktober 2020 sampai 11 Desember 2026 |
| Kategori produk | Facial Wash, Toner, Serum & Essence, Moisturizer (Cream), Sun Protection |
| Jumlah produk | 48 produk dari 32 brand: 16 produk facial wash (300 ulasan per produk) dan 8 produk untuk setiap kategori lain (200 ulasan per produk) |
| Jumlah data mentah | 11.200 ulasan |
| Jumlah data bersih | 10.296 ulasan |
| Label | Jenis kulit yang diisi penulis pada profil Female Daily: Combination, Oily, Dry, Normal |
| Privasi | Username penulis tidak disimpan |

### Atribut
| Atribut | Keterangan |
|---|---|
| `review_id` | ID unik ulasan |
| `kategori`, `brand`, `produk`, `product_slug` | Informasi produk yang diulas |
| `tanggal`, `rating`, `recommended`, `lama_pemakaian` | Metadata ulasan |
| `skin_type` | Label jenis kulit penulis |
| `skin_tone`, `skin_undertone`, `age_range` | Profil penulis lainnya (tidak digunakan sebagai fitur) |
| `review_text` | Teks ulasan (fitur utama) |

### Data cleaning
| Tahap | Jumlah data | Terbuang |
|---|---|---|
| Data mentah | 11.200 | 0 |
| Ulasan tanpa label jenis kulit dihapus | 10.540 | 660 |
| Ulasan template/spam (teks identik muncul ≥ 3 kali) dihapus | 10.438 | 102 |
| Duplikat dengan label bertentangan dihapus | 10.352 | 86 |
| Duplikat biasa disisakan satu | 10.299 | 53 |
| Ulasan kurang dari 5 kata dihapus | 10.297 | 2 |
| Ulasan kosong setelah preprocessing dihapus | 10.296 | 1 |

### Distribusi label
Distribusi setelah data cleaning (10.297 ulasan, sebelum 1 ulasan kosong dihapus):

| Jenis kulit | Jumlah | Persentase |
|---|---|---|
| Combination | 4.649 | 45,1% |
| Oily | 2.346 | 22,8% |
| Dry | 1.665 | 16,2% |
| Normal | 1.637 | 15,9% |

Data dibagi secara stratified menjadi 8.236 data latih (80%) dan 2.060 data uji (20%). Data uji tersedia pada `output/contoh_ulasan.csv` dan digunakan sebagai dataset contoh pada halaman Unggah Data.

### Script scraping
Script `scraper/femaledaily_scraper.py` mengurutkan produk berdasarkan popularitas dan mengambil ulasan per produk dengan jeda acak 1,5–3 detik. Hasilnya disimpan pada `femaledaily_reviews_raw.csv`.
```bash
pip install requests pandas
python scraper/femaledaily_scraper.py
```
Jumlah ulasan di Female Daily terus bertambah, sehingga hasil scraping ulang dapat berbeda dengan dataset yang digunakan pada proyek ini.

Kamus normalisasi: Colloquial Indonesian Lexicon (Salsabila dkk., 2018). Stemming: Sastrawi.

## Menjalankan aplikasi secara lokal
Python 3.11 atau versi yang lebih baru.
```bash
pip install -r requirements.txt
streamlit run app.py
```
Aplikasi dapat dibuka di http://localhost:8501.

## Panduan penggunaan aplikasi
Aplikasi terdiri atas empat halaman yang dapat dipilih melalui menu di bagian atas.

### 1. Analisis Ulasan
Halaman ini digunakan untuk mengetahui jenis kulit berdasarkan jawaban kuis dan cerita pengguna.

1. Pada pertanyaan 0, pilih **Belum tahu pasti** atau **Sudah tahu**.
2. Jika memilih Belum tahu pasti, jawab pertanyaan 1 (kondisi kulit setelah mencuci wajah) dan pertanyaan 2 (kondisi minyak menjelang sore). Kedua pertanyaan ini wajib diisi.
3. Pertanyaan 3 (masalah kulit) bersifat opsional dan dapat dipilih lebih dari satu.
4. Pada pertanyaan 4, tuliskan pengalaman menggunakan skincare. Tombol contoh di bawah kolom dapat digunakan untuk mengisi contoh cerita.
5. Jika memilih Sudah tahu, pilih jenis kulit lalu isi pertanyaan 4. Cerita wajib diisi karena akan dibandingkan dengan jenis kulit yang dipilih.
6. Tekan **Analisis jenis kulitku**.

![Halaman Analisis Ulasan](panduan/1_analisis_ulasan.jpg)

Hasil analisis menampilkan:
- hasil kuis yang dihitung dengan skor aturan *wash-and-wait*;
- hasil klasifikasi cerita oleh model SVM beserta skor klasifikasi relatif tiap jenis kulit;
- kata pada cerita yang paling memengaruhi hasil (ditandai dengan sorotan);
- produk dengan persentase rekomendasi tertinggi dari pengulas berjenis kulit sama.

Apabila selisih skor dua jenis kulit teratas kurang dari 3 poin, hasil ditandai belum pasti. Tombol **Ubah jawaban** digunakan untuk kembali ke formulir, sedangkan **Mulai lagi** menghapus seluruh jawaban.

![Hasil analisis](panduan/2_hasil_analisis.jpg)

### 2. Rekomendasi Produk
1. Pilih kategori produk: Facial Wash, Toner, Serum & Essence, Moisturizer, atau Sunscreen.
2. Pilih jenis kulit, atau biarkan pada pilihan Semua.
3. Urutkan produk berdasarkan persentase rekomendasi, rating, atau jumlah ulasan.
4. Tekan **Lihat detail →** pada kartu produk untuk membuka ringkasan ulasan, persentase rekomendasi per jenis kulit, kata kunci ulasan, dan profil usia pengulas.

Data pada halaman ini merupakan rekap ulasan pengguna Female Daily, bukan hasil prediksi model.

![Halaman Rekomendasi Produk](panduan/3_rekomendasi_produk.jpg)
![Detail produk](panduan/4_detail_produk.jpg)

### 3. Unggah Data
Halaman ini digunakan untuk mengklasifikasikan banyak ulasan sekaligus dari file CSV.

1. Siapkan file CSV dengan satu kolom berisi teks ulasan. Nama kolom bebas, dan pemisah dapat berupa koma atau titik koma.
2. Kolom jenis kulit (Oily, Dry, Normal, atau Combination) bersifat opsional. Jika tersedia, kolom ini digunakan sebagai pembanding untuk menghitung accuracy dan F1-macro.
3. Unggah file melalui tombol **Pilih File** (maksimal 200 MB). Template dapat diunduh melalui **Unduh Template CSV**.
4. Jika belum memiliki file, tekan **Gunakan Dataset Contoh** untuk mencoba 2.060 ulasan data uji.
5. Periksa kolom ulasan yang terdeteksi otomatis, lalu ubah apabila kurang tepat.

![Halaman Unggah Data](panduan/5_unggah_data.jpg)

Hasil klasifikasi menampilkan sebaran jenis kulit, accuracy dan F1-macro (jika label tersedia), jumlah ulasan berstatus belum pasti, serta tabel hasil per ulasan. Tabel dapat disaring dan hasilnya dapat diunduh dalam format CSV.

![Hasil unggah data](panduan/6_hasil_unggah.jpg)

### 4. Tentang Model
Halaman ini berisi informasi model dalam tiga tab:
- **Kinerja Model**: F1-macro, accuracy, pengujian pada produk yang belum pernah dilihat model, klasifikasi dua jenis kulit, confusion matrix, dan perbandingan tujuh skenario pengujian.
- **Kata Khas Jenis Kulit**: kata dengan bobot terbesar untuk setiap jenis kulit dan word cloud.
- **Alur Pengolahan Data**: jumlah data pada setiap tahap cleaning dan ringkasan temuan skenario S1–S7.

![Halaman Tentang Model](panduan/7_tentang_model.jpg)

## Struktur folder
```
app.py, inti.py, gaya.css, halaman/       kode aplikasi Streamlit
font/                                     font Instrument Serif dan DM Sans
preprocessing.py, kamus_normalisasi.csv   preprocessing teks
model_jenis_kulit.joblib                  model final
output/                                   hasil notebook (evaluasi, rekap produk, grafik, word cloud)
notebook/klasifikasi_jenis_kulit.ipynb    notebook analisis (scraping gambar, EDA, skenario S1–S7)
scraper/femaledaily_scraper.py            script scraping ulasan
panduan/                                  tangkapan layar untuk panduan penggunaan
```
Isi folder `output/`, `model_jenis_kulit.joblib`, `preprocessing.py`, dan `kamus_normalisasi.csv` dihasilkan oleh `notebook/klasifikasi_jenis_kulit.ipynb`.
Folder `gambar_produk/` tidak diunggah karena hak cipta gambar dimiliki oleh brand dan Female Daily. Aplikasi menampilkan gambar melalui URL yang tercatat pada `output/daftar_produk.csv`.

Aplikasi ini dibuat untuk keperluan tugas kuliah, tidak berafiliasi dengan Female Daily, dan hasilnya bukan merupakan saran dermatologis.

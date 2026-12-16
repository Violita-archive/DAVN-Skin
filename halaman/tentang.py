"""Halaman 4 · Tentang Model: evaluasi, kamus kulit, dan perjalanan data. Semua angka dari output notebook."""
import html
import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

import inti
from inti import IKON, LABELS, WARNA, WARNA_TEKS

INFO = inti.muat_info()
REPORT = INFO.get("report", {})


@st.cache_data(show_spinner="Menghitung confusion matrix dari 2.060 ulasan data uji…")
def matriks_kebingungan():
    contoh = inti.muat_csv("contoh_ulasan.csv")
    if contoh.empty:
        return None
    pred = inti.prediksi_banyak(contoh["review_text"].fillna("").astype(str).tolist())["tebakan"]
    return confusion_matrix(contoh["jenis_kulit_asli"], pred, labels=LABELS)


st.html('<div class="muncul"><div class="hero-judul">Tentang Model Analisis DAVN Skin</div>'
        '<div class="hero-sub">Pelajari cara kerja model analisis serta hasil pengujian yang digunakan untuk mengevaluasi kinerjanya.</div></div>')

tab1, tab2, tab3 = st.tabs(["📊 Kinerja Model", "📖 Kata Khas Jenis Kulit", "🧭 Alur Pengolahan Data"])

# ------------------------------------------------------------------ evaluasi
with tab1:
    f1, base = INFO.get("f1_macro", 0), INFO.get("f1_macro_baseline", 0)
    acc = inti.angka(100 * INFO.get("accuracy", 0))
    metrik = ('<div class="grid-4">'
              f'<div class="metrik utama"><div class="k">F1-Score pada Data Pengujian</div><div class="v">{inti.angka(f1, 3)}</div>'
              f'<div class="s">{inti.angka(f1 / base if base else 0)} kali nilai F1-Score model baseline ({inti.angka(base, 3)}).</div></div>'
              f'<div class="metrik"><div class="k">Tingkat Akurasi</div><div class="v">{acc}%</div>'
              f'<div class="s">Model memprediksi label yang benar pada {acc}% data uji.</div></div>'
              f'<div class="metrik"><div class="k">Pengujian pada Produk yang Belum Pernah Dilihat Model</div><div class="v">{inti.angka(INFO.get("f1_macro_split_per_produk", 0), 3)}</div>'
              '<div class="s">F1-macro untuk produk yang tidak terdapat dalam data pelatihan.</div></div>'
              f'<div class="metrik"><div class="k">Klasifikasi Dua Jenis Kulit</div><div class="v">{inti.angka(INFO.get("f1_macro_oily_vs_dry", 0), 3)}</div>'
              '<div class="s">F1-macro saat klasifikasi hanya membedakan kulit Oily dan Dry.</div></div></div>')

    cm = matriks_kebingungan()
    matriks = ""
    if cm is not None:
        maks = cm.max()
        sel = ""
        for i, k in enumerate(LABELS):
            sel += f"<tr><th>{k[:4]}</th>"
            for j in range(4):
                a = cm[i, j] / maks
                warna = f"rgba(236,59,147,{0.12 + 0.88 * a:.2f})"
                teks = "#fff" if a > 0.55 else "#E9E6EE"
                sel += f'<td style="background:{warna};color:{teks}">{cm[i, j]}</td>'
            sel += "</tr>"
        kepala = "".join(f"<th>{k[:4]}</th>" for k in LABELS)
        matriks = (f'<div class="kartu" style="padding:18px"><div style="font-weight:700">Matriks Hasil Prediksi '
                   f'<span class="kecil" style="font-weight:600">(Confusion Matrix)</span></div><div class="kecil" style="margin-bottom:12px">Baris menunjukkan '
                   f'kategori sebenarnya, sedangkan kolom menunjukkan hasil prediksi model.</div>'
                   f'<table class="cm-lebar"><tr><th></th>{kepala}</tr>{sel}</table></div>')

    oc = cm[LABELS.index("Oily"), LABELS.index("Combination")] if cm is not None else 0
    sebut, tidak = INFO.get("f1_macro_menyebut_kulit", 0), INFO.get("f1_macro_tidak_menyebut", 0)
    kanan = (f'<div class="kartu" style="padding:18px"><div style="font-weight:700;margin-bottom:6px">Panduan Membaca Matriks</div>'
             f'<div style="font-size:14px;line-height:1.65"><p style="margin:0 0 8px">Model paling sering mengelompokkan ulasan ke dalam kategori '
             f'<b>Combination</b>. Hal ini berkaitan dengan jumlah data pada kategori tersebut yang merupakan bagian terbesar dari '
             f'keseluruhan dataset, yaitu sekitar 45%.</p><p style="margin:0">Kesalahan yang paling sering ditemukan terjadi pada ulasan dengan kategori sebenarnya <b>Oily</b>, '
             f'tetapi diprediksi sebagai <b>Combination</b>. Kesalahan ini ditemukan pada {oc} ulasan.</p></div></div>'
             '<div class="kartu" style="padding:18px"><div style="font-weight:700;margin-bottom:6px">Faktor yang Memengaruhi Hasil Prediksi</div>'
             f'<div class="kecil" style="font-size:13.5px;margin-bottom:8px">Kategori jenis kulit dalam dataset berasal dari informasi profil pengguna, bukan '
             f'hasil pemeriksaan kulit secara langsung. Selain itu, sebagian ulasan tidak menyertakan informasi mengenai kondisi kulit penggunanya.</div>'
             + inti.bar("Ulasan dengan informasi kondisi kulit", sebut, 0.5, "#EC3B93", f"F1-score {inti.angka(sebut, 2)}", "45%")
             + inti.bar("Ulasan tanpa informasi kondisi kulit", tidak, 0.5, "#8C8895", f"F1-score {inti.angka(tidak, 2)}", "45%") + "</div>")
    st.html(metrik + f'<div class="cm-dua"><div>{matriks}</div><div>{kanan}</div></div>')

    rekap = inti.muat_csv("hasil_semua_skenario.csv")
    if not rekap.empty:
        info_s = {"S1": "Perbandingan Metode", "S2": "Pengujian Ekstraksi Fitur", "S3": "Pengujian Prapemrosesan Teks", "S4": "Pengujian Pembagian Data",
                  "S5": "Pengujian Parameter", "S6": "Penanganan Ketidakseimbangan Kelas", "S7": "Pengujian Penambahan Fitur Produk"}
        kartu = ""
        for s, nama in info_s.items():
            r = rekap[rekap.Skenario == s]
            nilai = '<span style="font-size:15px">Hasil relatif serupa</span>' if s == "S4" else inti.angka(r["F1 CV (mean)"].max(), 3)
            kartu += (f'<div class="metrik" style="text-align:center;padding:10px 6px"><div class="v" style="font-size:20px">{nilai}</div>'
                      f'<div class="s" style="font-size:12.5px"><b>{s}</b> – {nama}</div></div>')
        st.html('<div style="font-weight:700;font-size:16px;margin:16px 0 2px">Perbandingan Hasil Pengujian</div>'
                '<div class="kecil" style="font-size:13.5px;margin-bottom:10px">Perbandingan tujuh skenario pengujian untuk melihat pengaruh '
                f'metode dan fitur terhadap hasil klasifikasi.</div><div class="grid-7">{kartu}</div>'
                '<div class="kecil" style="font-size:13.5px;line-height:1.6;margin-top:14px">Nilai yang ditampilkan merupakan F1-macro terbaik dari '
                'pengujian 5-fold cross-validation pada setiap skenario. Penambahan fitur produk pada S7 belum menunjukkan peningkatan '
                f'yang signifikan (p = {inti.angka(INFO.get("s7_p_value", 0), 2)}), sehingga model akhir tetap menggunakan fitur teks.</div>')

    with st.expander("Detail Pengujian Teknis"):
        st.write(f"**Model final:** {INFO.get('model')} · parameter: `{INFO.get('parameter')}`")
        if INFO.get("uji_t"):
            st.write("**Corrected resampled t-test** (Nadeau & Bengio, 2003), 10-fold CV:")
            st.dataframe(pd.DataFrame(INFO["uji_t"]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ kamus kulit
with tab2:
    st.html('<div style="font-weight:800;font-size:20px">Setiap jenis kulit punya "bahasanya" sendiri</div>'
            '<div class="kecil" style="margin-bottom:12px">Kata dan frasa dengan bobot terbesar di model untuk tiap jenis kulit.</div>')
    kata = inti.muat_csv("kata_khas_kelas.csv")
    kol = st.columns(4)
    for c, k in zip(kol, ["Oily", "Dry", "Combination", "Normal"]):
        daftar = kata[k].dropna().head(7).tolist() if k in kata else []
        chips = "".join(f'<span class="chip c-{k.lower()}">{html.escape(w)}</span>' for w in daftar)
        f1k = REPORT.get(k, {}).get("f1-score", 0)
        c.html(f'<div class="kartu" style="border-top:5px solid {WARNA[k]};height:100%"><div style="font-weight:700;color:{WARNA_TEKS[k]};font-size:16px">'
               f'{IKON[k]} {k}</div><div class="kecil" style="margin-bottom:8px">F1 {inti.angka(f1k, 2)}</div>{chips}</div>')
    pilih = st.segmented_control("Lihat word cloud", LABELS, default="Oily",
                                 format_func=lambda k: f"{IKON[k]} {k}") or "Oily"
    a, b = st.columns([1.3, 1])
    if inti.gambar(f"wordcloud_{pilih}.png"):
        a.image(inti.gambar(f"wordcloud_{pilih}.png"), caption=f"Word cloud ulasan pengguna berkulit {pilih}")
    persen = inti.angka(100 * INFO.get("aturan_orang_pertama_cocok", 0.55), 0)
    b.html(f'<div class="kotak-gelap"><div style="font-weight:700;font-size:15px;margin-bottom:6px">💬 "Kulitku kering" belum tentu berarti Dry</div>'
           f'Dari pengulas yang menulis kulitnya sendiri dengan kalimat seperti "kulitku kering", hanya <b>{persen}%</b> yang jenis kulit '
           'di profilnya sama dengan yang mereka tulis. Banyak pengguna berprofil Combination menulis kulitnya kering. '
           'Karena itu model membaca seluruh cerita, bukan satu kata.</div>'
           f'<div class="kotak-gelap"><div style="font-weight:700;font-size:15px;margin-bottom:6px">🧪 Kenapa kuis tidak dibaca model?</div>'
           f'Saat jawaban kuis dirangkai jadi kalimat lalu dibaca model, hasilnya hanya sesuai panduan <i>wash-and-wait</i> pada '
           f'<b>{inti.angka(100 * INFO.get("kuis_sesuai_wash_and_wait", 0.55), 0)}%</b> kombinasi. Model belajar cara pengguna '
           '<i>menulis</i>, bukan definisi dermatologi. Jadi kuis dihitung dengan aturan, dan cerita dibaca model.</div>')

# ------------------------------------------------------------------ perjalanan data
with tab3:
    st.html(f'<div style="font-weight:800;font-size:20px">Dari {inti.angka(11200, 0)} ulasan sampai satu model</div>'
            f'<div class="kecil" style="margin-bottom:12px">Data di-scraping sendiri dari {INFO.get("jumlah_produk", 48)} produk populer '
            'di reviews.femaledaily.com, 12 Desember 2026.</div>')
    tc = inti.muat_csv("tabel_cleaning.csv")
    kiri, kanan = st.columns([1.1, 1], gap="large")
    with kiri:
        if not tc.empty:
            maks = tc["Jumlah data"].max()
            isi = ""
            for i, r in tc.iterrows():
                spam = "template" in r["Tahap"].lower()
                warna = "#EC3B93" if spam or i == tc.index[-1] else "#7A3A5C"
                kurang = f' <span class="kecil">(−{int(r["Terbuang"])})</span>' if r["Terbuang"] else ""
                gaya = ' style="color:#F26AAE;font-weight:600"' if spam else ""
                isi += (f'<div class="baris"><span{gaya}>{html.escape(r["Tahap"])}</span>'
                        f'<b class="bar" style="width:{180 * r["Jumlah data"] / maks:.0f}px;background:{warna}"></b>'
                        f'<span><b>{inti.angka(r["Jumlah data"], 0)}</b>{kurang}</span></div>')
            st.html(f'<div class="kartu corong">{isi}</div>')
        st.html(f'<div class="kartu"><b>🕵️ {INFO.get("template_ulasan", 102)} ulasan spam ditemukan.</b> '
                f'<span style="font-size:13.5px">Ada {INFO.get("template_teks", 18)} paragraf generik yang di-copy-paste berkali-kali dari akun berbeda. '
                'Semuanya dibuang supaya model tidak belajar dari ulasan palsu.</span></div>')
    with kanan:
        langkah = [
            ("S1", "Perbandingan Metode", "Dengan parameter bawaan, Nearest Centroid memberi hasil terbaik, sedangkan Multinomial NB cenderung memprediksi Combination untuk hampir semua ulasan."),
            ("S2", "Pengujian Ekstraksi Fitur", "Bigram membantu SVM membaca frasa seperti \"kulit kering\" sebagai satu kesatuan."),
            ("S3", "Pengujian Prapemrosesan Teks", "Normalisasi, penghapusan stopword, dan stemming hanya sedikit memengaruhi hasil."),
            ("S4", "Pengujian Pembagian Data", "Rasio 60:40 hingga 90:10 memberikan hasil yang hampir sama; sekitar 6.000 data latih sudah memadai."),
            ("S5", "Pengujian Parameter", "SVM bekerja paling baik pada nilai C sekitar 1, sedangkan KNN lebih baik dengan nilai K kecil."),
            ("S6", "Penanganan Ketidakseimbangan Kelas", "Class weight meningkatkan recall untuk kelas Dry dan Normal."),
            ("S7", "Pengujian Penambahan Fitur Produk", "Menambahkan nama produk tidak meningkatkan hasil secara signifikan, sehingga model cukup menggunakan teks ulasan."),
        ]
        isi = "".join(f'<div class="langkah"><em>{s}</em><div><b>{j}.</b> {t}</div></div>' for s, j, t in langkah)
        st.html(f'<div class="kartu"><div style="font-weight:700;margin-bottom:4px">Temuan dari Tujuh Skenario</div>{isi}</div>')

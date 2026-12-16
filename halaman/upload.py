"""Halaman 3 · Upload: tebak jenis kulit untuk banyak ulasan sekaligus dari file CSV (model ML)."""
import html
import io
import os

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score

import inti
from inti import LABELS, WARNA

INFO = inti.muat_info()

def _img(svg):
    """st.html membuang tag <svg>, jadi ikon dikirim sebagai gambar data-URI."""
    import base64
    lebar = svg.split('width="')[1].split('"')[0]
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return f'<img alt="" width="{lebar}" height="{lebar}" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'


IKON_TABEL = _img('<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="#EC3B93" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 4v16"/></svg>')
IKON_BACA = _img('<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="#EC3B93" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M8 10h8M8 14h5"/></svg>')
IKON_GRAFIK = _img('<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="#EC3B93" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h16M7 16l4-5 3 3 5-7"/></svg>')
IKON_AWAN = _img('<svg viewBox="0 0 24 24" width="42" height="42" fill="none" stroke="#EC3B93" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 18a4.5 4.5 0 0 1-.6-8.96A6 6 0 0 1 18 8.5a4 4 0 0 1-.5 9.5"/><path d="M12 12v8M9 15l3-3 3 3"/></svg>')

st.html('<div class="muncul"><div class="hero-judul">Analisis Ulasan</div>'
        '<div class="hero-sub">Unggah file ulasan produk untuk mendapatkan hasil klasifikasi jenis kulit secara otomatis. '
        'Lihat ringkasan data dan hasil analisis dalam satu halaman.</div></div>')

k = st.columns(3)
for col, (ikon, judul, sub) in zip(k, [(IKON_TABEL, "Unggah File CSV", "Pilih file berisi ulasan produk"),
                                        (IKON_BACA, "Pemrosesan Teks", "Sistem memproses teks ulasan"),
                                        (IKON_GRAFIK, "Hasil Analisis", "Lihat ringkasan dan hasil klasifikasi")]):
    col.html(f'<div class="langkah3"><div class="no">{ikon}</div><b>{judul}</b><span class="kecil">{sub}</span></div>')

st.html(f'<div class="zona-judul">{IKON_AWAN}<b>Unggah File Ulasan</b>'
        '<span class="kecil">Pilih file CSV berisi ulasan produk yang ingin dianalisis.</span>'
        '<span class="chip-format">Format file: CSV</span></div>')
berkas = st.file_uploader("Unggah File Ulasan", type=["csv"], label_visibility="collapsed")
st.html('<div class="kecil" style="text-align:center;margin-top:-6px">Jika file memiliki kolom jenis kulit '
        '(Oily, Dry, Normal, atau Combination), label tersebut akan digunakan sebagai pembanding untuk mengevaluasi hasil klasifikasi model.</div>')

with st.expander("Panduan Format CSV", expanded=True):
    fa, fb = st.columns([1, 1.2])
    fa.html('<div style="font-size:14px"><p style="margin:0 0 8px">Sebelum mengunggah, pastikan file CSV memiliki '
            'susunan kolom seperti contoh berikut.</p><ul style="margin:0;padding-left:18px">'
            '<li><b>Kolom ulasan:</b> Berisi teks ulasan produk. Nama kolom dapat menggunakan nama apa saja.</li>'
            '<li><b>Kolom jenis kulit (opsional):</b> Berisi label jenis kulit, yaitu Oily, Dry, Normal, atau Combination.</li>'
            '<li><b>Kolom tambahan:</b> Dapat disertakan, tetapi tidak digunakan oleh model dalam proses klasifikasi.</li>'
            '<li><b>Pemisah kolom:</b> File CSV dapat menggunakan koma (,) atau titik koma (;).</li></ul>'
            '<p class="kecil" style="margin:10px 0 0;font-size:13px">Jika file memiliki kolom jenis kulit, label tersebut digunakan '
            'sebagai pembanding untuk mengevaluasi hasil klasifikasi, bukan sebagai teks masukan model.</p></div>')
    fb.html('<div style="font-weight:600;font-size:14px">Contoh Format Data</div>')
    TEMPLATE = pd.DataFrame({"ulasan": ["Kulit terasa lembap setelah dipakai",
                                        "Teksturnya ringan dan tidak lengket",
                                        "Wanginya enak dan kemasannya lucu"],
                             "jenis_kulit": ["Dry", "Oily", "-"]})
    fb.dataframe(TEMPLATE, hide_index=True, use_container_width=True)
    fb.download_button("Unduh Template CSV", "ulasan,jenis_kulit\n", "template_ulasan.csv", "text/csv")

contoh_path = os.path.join(inti.OUT, "contoh_ulasan.csv")
with st.container(border=True):
    st.html('<div style="text-align:center"><b style="font-size:16px">Belum memiliki file ulasan?</b>'
            '<div class="kecil">Kamu dapat mencoba fitur analisis menggunakan dataset contoh yang telah disediakan.</div>'
            '<div style="font-size:28px;font-weight:800;margin-top:10px;line-height:1.2">2.060 ulasan</div>'
            '<div class="kecil">Jumlah ulasan dalam dataset contoh.</div></div>')
    _, tengah, _ = st.columns([1, 1.4, 1])
    with tengah:
        pakai_contoh = st.button("Gunakan Dataset Contoh", type="primary", use_container_width=True,
                                 disabled=not os.path.exists(contoh_path))
        if os.path.exists(contoh_path):
            with open(contoh_path, "rb") as f:
                st.download_button("Unduh Dataset Contoh", f, "contoh_ulasan.csv", "text/csv", use_container_width=True)

if pakai_contoh:
    st.session_state.up_contoh = True
if berkas is not None:
    st.session_state.up_contoh = False

df = None
nama = None
if berkas is not None:
    try:  # pemisah (, ; tab) dideteksi otomatis; utf-8-sig membuang BOM dari Excel
        df = pd.read_csv(berkas, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        berkas.seek(0)
        df = pd.read_csv(berkas, sep=None, engine="python", encoding="latin-1")
    except Exception:
        st.error("File tidak dapat dibaca. Pastikan file berformat CSV dan nama kolom berada di baris pertama.")
        st.stop()
    nama = berkas.name
elif st.session_state.get("up_contoh"):
    df = pd.read_csv(contoh_path)
    nama = "contoh_ulasan.csv"

if df is None:
    st.stop()

if df.empty:
    st.error("File tidak berisi data ulasan. Pastikan file memiliki minimal satu baris ulasan di bawah nama kolom.")
    st.stop()

# label jenis kulit tidak peka huruf besar/kecil ("oily" → "Oily")
PETA_LABEL = {k.lower(): k for k in LABELS}
for c in df.columns:
    if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
        rapi = df[c].astype(str).str.strip().str.lower().map(PETA_LABEL)
        if rapi.notna().mean() > 0.9:
            df[c] = rapi.fillna(df[c])

# deteksi kolom teks (paling panjang rata-ratanya) dan kolom label (isinya jenis kulit)
kolom_obj = [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
if not kolom_obj:
    st.error("Kolom berisi teks ulasan tidak ditemukan. Pastikan file memiliki kolom ulasan.")
    st.stop()
tebak_teks = max(kolom_obj, key=lambda c: df[c].astype(str).str.len().mean())
kolom_teks = st.selectbox("Kolom yang berisi ulasan", kolom_obj, index=kolom_obj.index(tebak_teks))
kolom_label = next((c for c in kolom_obj if c != kolom_teks and df[c].dropna().isin(LABELS).mean() > 0.9), None)

kunci = (nama, len(df), kolom_teks)
if st.session_state.get("up_kunci") != kunci:
    with st.spinner(f"Menganalisis {len(df):,} ulasan…".replace(",", ".")):
        teks = df[kolom_teks].fillna("").astype(str).tolist()
        st.session_state.up_hasil = inti.prediksi_banyak(teks)
        st.session_state.up_kunci = kunci
hasil = pd.concat([df.reset_index(drop=True), st.session_state.up_hasil], axis=1)

# ------------------------------------------------------------------ ringkasan
st.html(f'<div style="display:flex;align-items:center;margin:8px 0"><div style="font-weight:800;font-size:18px;flex:1">'
        f'{html.escape(nama)} · {inti.angka(len(df), 0)} ulasan</div></div>')
c1, c2 = st.columns([1.6, 1])
hit = hasil.tebakan.value_counts().reindex(LABELS, fill_value=0)
seg = "".join(f'<div style="width:{100 * hit[k] / len(hasil):.2f}%;background:{WARNA[k]}"></div>' for k in LABELS)
chips = "".join(f'<span class="chip c-{k.lower()}">{k} {inti.angka(hit[k], 0)}</span>' for k in LABELS)
c1.html(f'<div class="kartu"><span class="label-sumber ls-ml">RINGKASAN HASIL KLASIFIKASI</span><div class="sebaran">{seg}</div>{chips}</div>')
if kolom_label:
    y = hasil[kolom_label]
    ok = y.isin(LABELS)
    f1 = f1_score(y[ok], hasil.tebakan[ok], average="macro")
    acc = accuracy_score(y[ok], hasil.tebakan[ok])
    c2.html(f'<div class="kartu"><div class="kecil">Kolom jenis kulit "{html.escape(kolom_label)}" ditemukan, jadi akurasi bisa dihitung.</div>'
            f'<div style="display:flex;gap:22px;margin-top:4px"><div><div class="hasil-besar" style="font-size:24px">{inti.angka(f1, 3)}</div>'
            f'<div class="kecil">F1-macro</div></div><div><div class="hasil-besar" style="font-size:24px">{inti.angka(100 * acc)}%</div>'
            f'<div class="kecil">akurasi</div></div></div></div>')
else:
    c2.html('<div class="kartu kecil">File ini tidak memiliki kolom jenis kulit, jadi akurasi tidak dihitung.</div>')

n_ragu = int(hasil.ragu.sum())
keterangan = ""
if kolom_label:
    acc_r = accuracy_score(hasil.loc[hasil.ragu & ok, kolom_label], hasil.loc[hasil.ragu & ok, "tebakan"]) if (hasil.ragu & ok).any() else 0
    acc_y = accuracy_score(hasil.loc[~hasil.ragu & ok, kolom_label], hasil.loc[~hasil.ragu & ok, "tebakan"]) if (~hasil.ragu & ok).any() else 0
    keterangan = f" Di file ini, hasil analisis sesuai label pada {inti.angka(100 * acc_r, 0)}% ulasan yang belum pasti dan {inti.angka(100 * acc_y, 0)}% ulasan lainnya."
st.html(f'<div class="kartu" style="background:rgba(242,163,58,.08);border-color:rgba(242,163,58,.3);display:flex;gap:16px;align-items:center">'
        f'<div style="font-size:30px;font-weight:800;color:#F5B04F;flex:none">{inti.angka(n_ragu, 0)}</div>'
        f'<div style="font-size:13.5px">ulasan ({inti.angka(100 * n_ragu / len(hasil), 0)}%) ditandai <b>⚠ belum pasti</b> karena skor dua jenis kulit teratas '
        f'hanya berselisih kurang dari {int(100 * INFO.get("batas_ragu", 0.03))} poin.{keterangan} Tanda ini membantu menentukan ulasan yang perlu dicek ulang.</div></div>')

# ------------------------------------------------------------------ tabel
pilihan = ["Semua", "Belum pasti"] + (["Tidak sesuai label"] if kolom_label else [])
saring = st.segmented_control("Tampilkan", pilihan, default="Semua") or "Semua"
tampil = hasil
if saring == "Belum pasti":
    tampil = hasil[hasil.ragu]
elif saring == "Tidak sesuai label":
    tampil = hasil[hasil[kolom_label] != hasil.tebakan]
kolom_tampil = [kolom_teks, "tebakan", "skor", "tebakan_ke2", "ragu"] + ([kolom_label] if kolom_label else [])
st.dataframe(
    tampil[kolom_tampil], use_container_width=True, hide_index=True, height=360,
    column_config={
        kolom_teks: st.column_config.TextColumn("Ulasan", width="large"),
        "tebakan": "Hasil klasifikasi", "tebakan_ke2": "Kemungkinan kedua",
        "skor": st.column_config.ProgressColumn("Skor", format="percent", min_value=0, max_value=1),
        "ragu": st.column_config.CheckboxColumn("Belum pasti"),
        **({kolom_label: "Label jenis kulit"} if kolom_label else {}),
    },
)
if tampil.empty:
    st.html('<div class="kecil" style="text-align:center">Belum ada ulasan yang sesuai dengan filter ini.</div>')
buf = io.StringIO()
hasil.rename(columns={"tebakan": "hasil_klasifikasi", "tebakan_ke2": "kemungkinan_kedua", "ragu": "belum_pasti"}).to_csv(buf, index=False)
st.download_button("Unduh Hasil Analisis (CSV)", buf.getvalue(), f"hasil_{nama}", "text/csv", type="primary")

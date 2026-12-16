"""Halaman 2 · Rekomendasi: katalog produk bergaya kartu + jendela detail per produk (rekap data, bukan ML)."""
import html

import numpy as np
import streamlit as st

import inti
from inti import IKON, LABELS, NAMA_KATEGORI, WARNA

INFO = inti.muat_info()
REKAP = inti.muat_csv("rekap_produk.csv")


NAMA_ID = {"Combination": "kombinasi", "Oily": "berminyak", "Dry": "kering", "Normal": "normal"}
NAMA_KULIT = {"Combination": "Kombinasi", "Oily": "Berminyak", "Dry": "Kering", "Normal": "Normal"}


def orang(pk, k):
    rec, _, n = pk[k]
    return f"{round(rec * n / 100)} dari {int(n)}"


def insight(pk, pilih):
    """Satu-dua kalimat ringkas dari angka per jenis kulit (tanpa label teknis)."""
    cukup = sorted([k for k in LABELS if k in pk and pk[k][2] >= inti.MIN_ULASAN], key=lambda k: (-pk[k][0], -pk[k][2]))
    if not cukup:
        return "Ulasan per jenis kulit untuk produk ini masih sedikit, jadi belum bisa dibandingkan."
    top, low = cukup[0], cukup[-1]
    rendah = pk[low][0] < inti.BATAS_DISUKAI and low != top
    f = lambda k: inti.angka(pk[k][0], 0)
    t = (f"Rekomendasi tertinggi berasal dari pengulas berjenis kulit <b>{NAMA_ID[top]}</b>, "
         f"dengan <b>{orang(pk, top)}</b> pengulas merekomendasikan produk ini.")
    if pilih != "Semua" and pilih in cukup and pilih != top:
        t += f" Pada pengulas berjenis kulit {NAMA_ID[pilih]}, {orang(pk, pilih)} pengulas merekomendasikannya ({f(pilih)}%)."
    if rendah and low != pilih:
        t += f" Persentase terendah berasal dari pengulas berjenis kulit {NAMA_ID[low]}, yaitu {f(low)}% ({orang(pk, low)} pengulas)."
    return t


def bintang(x):
    return "".join(f'<span style="color:{"#F5A623" if x >= i - .25 else "#4A4752"}">★</span>' for i in range(1, 6))


@st.dialog("Detail produk", width="large")
def detail(slug, pilih):
    t = inti.tabel_produk()
    r = t[t.product_slug == slug].iloc[0].to_dict()
    pk = r["per_kulit"]
    kiri, kanan = st.columns([1, 2])
    with kiri:
        st.html(inti.foto_produk_html(r, "foto foto-besar"))
        if isinstance(r.get("image_url"), str):
            st.caption("Gambar: Female Daily")
    with kanan:
        st.html(f'<div class="kecil">{NAMA_KATEGORI.get(r["kategori"], r["kategori"])}</div>'
                f'<div style="font-size:22px;font-weight:800;line-height:1.2">{html.escape(str(r["brand"]))}</div>'
                f'<div style="font-size:16px">{html.escape(str(r["nama_produk"]))}</div>'
                f'<div class="rating"><span class="rb">{inti.angka(r["rata_rating"], 1)}</span><span>'
                f'<span style="font-size:18px;letter-spacing:1px">{bintang(r["rata_rating"])}</span><br>'
                f'<span class="kecil">{int(r["jumlah_ulasan"])} ulasan · <b>{inti.angka(r["persen_rekomendasi"], 0)}%</b> merekomendasikan</span></span></div>')

    st.html(f'<div class="subjudul">Ringkasan Ulasan</div><div class="insight">{insight(pk, pilih)}</div>')

    kotak = ""
    for k in sorted([k for k in LABELS if k in pk], key=lambda k: -pk[k][0]):
        rec, rt, n = pk[k]
        if n < inti.MIN_ULASAN:
            kotak += (f'<div class="cocok"><div class="ck"><span>{IKON[k]} {NAMA_KULIT[k]}</span>'
                      f'<span class="kecil">baru {int(n)} ulasan, belum cukup untuk dihitung</span></div></div>')
            continue
        aktif = k == pilih
        kotak += (f'<div class="cocok{" aktif" if aktif else ""}"><div class="ck"><span>{IKON[k]} {NAMA_KULIT[k]}'
                  f'{" <span class=kamu>pilihanmu</span>" if aktif else ""}</span>'
                  f'<b style="color:{WARNA[k]}">{inti.angka(rec, 0)}%</b></div>'
                  f'<div class="t"><b style="width:{rec:.1f}%;background:{WARNA[k]}"></b></div>'
                  f'<div class="kecil">{orang(pk, k)} pengulas · rating {inti.angka(rt, 1)}</div></div>')
    st.html('<div class="subjudul">Persentase Rekomendasi Berdasarkan Jenis Kulit</div>'
            '<div class="kecil" style="margin:-2px 0 8px">Persentase pengulas yang merekomendasikan produk ini pada setiap kelompok jenis kulit.</div>'
            f'<div class="cocok-grid">{kotak}</div>')

    if isinstance(r.get("kata_khas"), str) and r["kata_khas"]:
        chips = "".join(f"<span>{html.escape(w.strip())}</span>" for w in r["kata_khas"].split(","))
        st.html(f'<div class="subjudul">Kata Kunci yang Sering Muncul dalam Ulasan</div><div class="kata-chip">{chips}</div>')
    if isinstance(r.get("usia_terbanyak"), str):
        usia = r["usia_terbanyak"].replace(" - ", "–")
        st.html(f'<div class="siapa"><div class="subjudul" style="margin-top:0">Profil Pengulas</div>'
                f'Kelompok usia pengulas terbanyak adalah {html.escape(usia)} tahun.</div>')


# ------------------------------------------------------------------ halaman
st.html('<div class="muncul"><div class="hero-judul">Rekomendasi Produk Skincare</div>'
        '<div class="hero-sub">Temukan produk berdasarkan ulasan dan pengalaman pengguna Female Daily.</div></div>')

t = inti.tabel_produk()
if t.empty:
    st.error("File output/rekap_produk.csv belum ada. Jalankan notebook sampai bagian 10.")
    st.stop()

if "rk_kat" not in st.session_state:
    st.session_state.rk_kat = "toner"
if "filter_kulit" in st.session_state:
    st.session_state.rk_kulit = st.session_state.pop("filter_kulit")
if "rk_kulit" not in st.session_state:
    st.session_state.rk_kulit = "Semua"

kat = st.segmented_control("Kategori Produk", list(NAMA_KATEGORI), format_func=NAMA_KATEGORI.get, key="rk_kat") or "toner"
c2, c3 = st.columns([3.2, 1])
with c2:
    kulit = st.segmented_control("Jenis Kulit", ["Semua"] + LABELS, key="rk_kulit",
                                 format_func=lambda k: k if k == "Semua" else f"{IKON[k]} {NAMA_KULIT[k]}") or "Semua"
with c3:
    urutan = st.selectbox("Urutkan berdasarkan", ["Persentase Rekomendasi", "Rating", "Jumlah Ulasan"])

d = t[t.kategori == kat].copy()
if kulit == "Semua":
    d["rec"], d["rat"], d["n"] = d.persen_rekomendasi, d.rata_rating, d.jumlah_ulasan
else:
    d["rec"] = d.per_kulit.map(lambda p: p.get(kulit, (np.nan,))[0])
    d["rat"] = d.per_kulit.map(lambda p: p.get(kulit, (np.nan, np.nan))[1])
    d["n"] = d.per_kulit.map(lambda p: p.get(kulit, (np.nan, np.nan, np.nan))[2])
kunci = {"Persentase Rekomendasi": ["rec", "rat"], "Rating": ["rat", "rec"], "Jumlah Ulasan": ["n", "rec"]}[urutan]
d = d.sort_values(kunci, ascending=False, na_position="last")

if kulit != "Semua":
    st.html(f'<div class="kecil" style="margin:4px 0 10px">Angka pada kartu hanya dihitung dari pengulas berjenis kulit '
            f'<b>{NAMA_ID[kulit]}</b>. Produk dengan kurang dari {inti.MIN_ULASAN} ulasan dari pengulas tersebut ditampilkan di bagian bawah.</div>')

baris = list(d.to_dict("records"))
for i in range(0, len(baris), 4):
    kolom = st.columns(4)
    for col, r in zip(kolom, baris[i:i + 4]):
        with col.container(border=True):
            if np.isnan(r["rec"]):
                angka = f'<div class="p-angka"><span>Ulasan dari pengulas berjenis kulit {NAMA_ID[kulit]} belum cukup</span></div>'
            else:
                angka = (f'<div class="p-angka">★ <b>{inti.angka(r["rat"], 2)}</b> '
                         f'<span>· {inti.angka(r["rec"], 0)}% merekomendasikan · {int(r["n"])} ulasan</span></div>')
            st.html(f'{inti.foto_produk_html(r)}<div class="p-brand">{html.escape(str(r["brand"]))}</div>'
                    f'<div class="p-nama">{html.escape(str(r["nama_produk"]))}</div>{angka}')
            if st.button("Lihat Detail Produk", key=f"detail_{r['product_slug']}", use_container_width=True):
                detail(r["product_slug"], kulit)

st.html(f'<div class="kartu" style="margin-top:18px"><div style="font-weight:700;margin-bottom:4px">Tentang Data</div>'
        f'<p class="kecil" style="margin:0 0 6px;font-size:13.5px">Rekomendasi produk disusun berdasarkan analisis terhadap '
        f'{inti.angka(INFO.get("jumlah_data_bersih", 0), 0)} ulasan dari {INFO.get("jumlah_produk", 48)} produk yang tersedia di Female Daily '
        '(Desember 2026), dengan rata-rata sekitar 200 ulasan per produk.</p>'
        '<p class="kecil" style="margin:0;font-size:13.5px">Hasil yang ditampilkan merupakan rangkuman opini pengguna, bukan penilaian '
        'atau saran dermatologis. Angka dapat berbeda dari informasi yang ditampilkan di situs Female Daily.</p></div>')

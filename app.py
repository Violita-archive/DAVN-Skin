"""DAVN Skin: klasifikasi jenis kulit dari ulasan skincare Female Daily (prototipe FP Text Mining)."""
import streamlit as st

st.set_page_config(page_title="DAVN Skin", layout="wide", initial_sidebar_state="collapsed")

import inti  # noqa: E402  (setelah set_page_config)

inti.muat_css()

HALAMAN = [
    st.Page("halaman/tebak.py", title="Analisis Ulasan", default=True),
    st.Page("halaman/rekomendasi.py", title="Rekomendasi Produk"),
    st.Page("halaman/upload.py", title="Unggah Data"),
    st.Page("halaman/tentang.py", title="Tentang Model"),
]
halaman = st.navigation(HALAMAN, position="hidden")

# header: logo di kiri, menu di kanan
with st.container(key="header"):
    kiri, kanan = st.columns([1, 3], vertical_alignment="center")
    kiri.html('<div class="logo">DAVN <span>Skin</span></div>')
    with kanan:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
            for p in HALAMAN:
                if p.url_path == halaman.url_path:
                    st.html(f'<div class="menu-aktif">{p.title}</div>', width="content")
                else:
                    st.page_link(p, label=p.title, width="content")

halaman.run()
inti.catatan_kaki()

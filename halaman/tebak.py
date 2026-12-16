"""Halaman 1 · Tebak Kulit: kuis (skor aturan wash-and-wait) + cerita (model ML) + rekomendasi singkat."""
import html

import streamlit as st

import inti
from inti import IKON, LABELS, WARNA, WARNA_TEKS

# Draf kalimat untuk jalur "sudah tahu jenis kulit". Silakan diubah bersama kelompok.
TEKS_SAMA = ("Ceritamu sesuai dengan jenis kulit yang kamu pilih. Cara kamu bercerita mirip dengan ulasan "
             "pengguna berkulit <b>{kulit}</b> di Female Daily.")
TEKS_BEDA = ("Berdasarkan ceritamu, hasil analisis lebih mendekati jenis kulit <b>{model}</b>. "
             "Ini bukan berarti pilihanmu salah. Dari pengguna yang menuliskan jenis kulitnya sendiri "
             "(misalnya \"kulitku kering\"), hanya sekitar <b>{persen}</b> yang jenis kulit di profilnya sama dengan "
             "yang mereka tulis. Cara orang <i>menceritakan</i> kulitnya sering berbeda dengan jenis kulit yang mereka <i>daftarkan</i>.")

CONTOH_CERITA = {
    "Kulit berminyak di T-zone": "Habis cuci muka rasanya bersih, tapi siangnya dahi sama hidung udah berminyak lagi. Pipi malah kadang kering dan ketarik kalau pakai facial wash yang busanya banyak.",
    "Kulit terasa kering": "Kulitku sering ketarik dan mengelupas di area pipi, apalagi kalau habis pakai sabun muka yang busanya banyak. Butuh pelembap yang tebal.",
    "Produk beraroma harum": "Wanginya enak, kemasannya lucu, harganya terjangkau.",
}
KUNCI = ["q0", "pilihan", "q1", "q2", "q3", "q3lain", "q4"]


def isi_contoh(teks):
    st.session_state.q4 = teks


def ubah_jawaban():
    jawaban = st.session_state.hasil["jawaban"]
    for k in KUNCI:
        if k in jawaban:
            st.session_state[k] = jawaban[k]
    st.session_state.hasil = None


def ulang():
    for k in KUNCI:
        st.session_state.pop(k, None)
    st.session_state.hasil = None


# ------------------------------------------------------------------ formulir
def formulir():
    _, tengah, _ = st.columns([1, 5, 1])
    with tengah:
        st.html('<div class="muncul"><div class="hero-judul">Kenali jenis kulitmu lebih dekat.</div>'
                '<div class="hero-sub">Jawab beberapa pertanyaan tentang kulitmu dan ceritakan pengalamanmu menggunakan skincare. '
                'Kami akan membantu menganalisisnya.</div><span class="estimasi">Estimasi pengisian: 1 menit</span></div>')

        st.html('<div class="qjudul"><span class="qnum">0</span>Apakah kamu sudah mengetahui jenis kulitmu?</div>')
        q0 = st.segmented_control("Apakah kamu sudah mengetahui jenis kulitmu?", ["Belum tahu pasti", "Sudah tahu"],
                                  key="q0", label_visibility="collapsed")

        if q0 == "Sudah tahu":
            st.selectbox("Jenis kulitmu", LABELS, index=None, placeholder="Pilih jenis kulitmu",
                         key="pilihan", format_func=lambda k: f"{IKON[k]} {k}")
        else:
            k1, k2 = st.columns(2)
            with k1:
                st.html('<div class="qjudul"><span class="qnum">1</span>Setelah mencuci wajah dan tidak menggunakan skincare, bagaimana kondisi kulitmu?</div>'
                        '<div class="qwhy">Mengenali kondisi dasar kulit sebelum dipengaruhi produk skincare.</div>')
                st.radio("Q1", list(inti.Q1), index=None, key="q1", label_visibility="collapsed")
            with k2:
                st.html('<div class="qjudul"><span class="qnum">2</span>Menjelang sore, bagaimana kondisi minyak di wajahmu?</div>'
                        '<div class="qwhy">Membantu mengenali pola produksi minyak pada wajah.</div>')
                st.radio("Q2", list(inti.Q2), index=None, key="q2", label_visibility="collapsed")
            st.html('<div class="qjudul"><span class="qnum">3</span>Apa saja masalah kulit yang sering kamu alami?</div>'
                    '<div class="qwhy">Pilih semua yang sesuai dengan kondisi kulitmu.</div>')
            st.pills("Q3", list(inti.Q3), selection_mode="multi", key="q3", label_visibility="collapsed")
            st.text_input("Lainnya", key="q3lain", placeholder="Lainnya? Tulis di sini",
                          label_visibility="collapsed")

        st.html('<div class="qjudul"><span class="qnum">4</span>Bagaimana pengalamanmu saat menggunakan skincare?</div>'
                '<div class="qwhy">Ceritakan perubahan atau reaksi yang kamu rasakan pada kulit setelah menggunakan produk skincare.</div>')
        st.text_area("Cerita", key="q4", height=110, label_visibility="collapsed",
                     placeholder="Contoh: Kulit terasa lebih lembap, tetapi area hidung masih berminyak dan terkadang muncul jerawat kecil.")
        st.html('<div class="catatan">Jawabanmu akan digunakan dalam analisis.</div>')
        c = st.columns([1.1, 1, 1, 1])
        c[0].caption("Belum ada ide? Coba contoh:")
        for kolom, (judul, teks) in zip(c[1:], CONTOH_CERITA.items()):
            kolom.button(judul, on_click=isi_contoh, args=(teks,), use_container_width=True, key=f"contoh_{judul}")

        if st.button("Analisis Jenis Kulitku ✨", type="primary", use_container_width=True):
            proses()


def proses():
    s = st.session_state
    jawaban = {k: s.get(k) for k in KUNCI}
    cerita = (s.get("q4") or "").strip()
    lain = (s.get("q3lain") or "").strip()
    teks_model = " ".join(t for t in [cerita, lain] if t)

    if s.get("q0") == "Sudah tahu":
        if not s.get("pilihan"):
            st.warning("Pilih jenis kulitmu terlebih dahulu.")
            return
        if not cerita:
            st.warning("Ceritakan pengalamanmu menggunakan skincare agar bisa dibandingkan dengan hasil analisis.")
            return
        hasil = {"jalur": "tahu", "pilihan": s.pilihan}
    else:
        if not s.get("q1") or not s.get("q2"):
            st.warning("Jawab pertanyaan 1 dan 2 terlebih dahulu.")
            return
        poin, juara, sensitif = inti.skor_kuis(s.q1, s.q2, s.get("q3"))
        hasil = {"jalur": "kuis", "poin": poin, "juara": juara, "sensitif": sensitif}

    hasil["cerita"] = teks_model
    if teks_model:
        hasil["model"] = inti.prediksi_teks(teks_model)
        hasil["aturan"] = inti.aturan_orang_pertama(teks_model)
    hasil["jawaban"] = jawaban
    s.hasil = hasil
    st.rerun()


# ------------------------------------------------------------------ hasil
def kartu_model(h, kelas_anim):
    m = h["model"]
    if m["ragu"]:
        judul = (f'<span style="color:{WARNA_TEKS[m["teratas"]]}">{m["teratas"]}</span> <small>atau</small> '
                 f'<span style="color:{WARNA_TEKS[m["kedua"]]}">{m["kedua"]}</span>')
    else:
        judul = f'<span style="color:{WARNA_TEKS[m["teratas"]]}">{IKON[m["teratas"]]} {m["teratas"]}</span>'
    urut = sorted(m["skor"].items(), key=lambda kv: -kv[1])
    maks = urut[0][1]
    bars = "".join(inti.bar(k, v, maks, WARNA[k], f"{inti.angka(100 * v)}%") for k, v in urut)
    catatan = ""
    if m["ragu"]:
        catatan += ('<div class="peringatan">⚠ Skor dua jenis kulit teratas hampir sama, jadi hasilnya belum bisa dipastikan. '
                    + ("Oily dan Combination memang paling sering tertukar." if {m["teratas"], m["kedua"]} == {"Oily", "Combination"}
                       else "Coba ceritakan kondisi kulitmu dengan lebih spesifik.") + "</div>")
    if h.get("aturan"):
        catatan += f'<div class="info-ok">💬 Kamu menyebut kulitmu <b>{h["aturan"]}</b>. Analisis tetap mempertimbangkan seluruh ceritamu, bukan hanya satu kata.</div>'
    st.html(f'<div class="kartu meluncur {kelas_anim}"><span class="label-sumber ls-ml">BERDASARKAN CERITAMU</span>'
            f'<div class="hasil-besar">{judul}</div><div class="kecil" style="margin-bottom:6px">skor klasifikasi relatif</div>{bars}{catatan}</div>')


def kartu_rekomendasi(kulit, kelas_anim):
    rek = inti.rekomendasi_untuk(kulit, 3)
    if rek.empty:
        return
    isi = ""
    for r in rek.to_dict("records"):
        isi += (f'<div style="flex:1">{"".join([])}<div class="mini-produk">{inti.foto_produk_html(r)}'
                f'<span class="kecil">{inti.NAMA_KATEGORI.get(r["kategori"], r["kategori"])}</span>'
                f'<b>{html.escape(str(r["brand"]))}</b><span class="nm">{html.escape(str(r["nama_produk"]))}</span>'
                f'<span class="persen">{inti.angka(r["rec_k"], 0)}%</span> <span class="kecil">merekomendasikan · {int(r["n_k"])} ulasan</span></div></div>')
    st.html(f'<div class="kartu meluncur {kelas_anim}"><span class="label-sumber ls-data">PILIHAN PENGULAS</span>'
            f'<div style="font-weight:700;margin-bottom:8px">Produk favorit pengulas berkulit {kulit}</div>'
            f'<div style="display:flex;gap:10px">{isi}</div></div>')
    if st.button(f"Lihat semua produk untuk kulit {kulit} →", use_container_width=True):
        st.session_state.filter_kulit = kulit
        st.switch_page("halaman/rekomendasi.py")


def tampil_hasil(h):
    kiri, kanan = st.columns([1, 2], gap="large")
    j = h["jawaban"]
    with kiri:
        st.html('<div style="font-weight:700;font-size:16px;margin-bottom:8px">Jawabanmu</div>')
        ringkas = ""
        if h["jalur"] == "tahu":
            ringkas += f'<div class="jwb"><span class="qnum">0</span>Jenis kulitku: <b>{h["pilihan"]}</b></div>'
        else:
            ringkas += f'<div class="jwb"><span class="qnum">1</span>{html.escape(j["q1"])}</div>'
            ringkas += f'<div class="jwb"><span class="qnum">2</span>{html.escape(j["q2"])}</div>'
            if j.get("q3") or j.get("q3lain"):
                isi3 = ", ".join(j.get("q3") or []) + ((" · " + html.escape(j["q3lain"])) if j.get("q3lain") else "")
                ringkas += f'<div class="jwb"><span class="qnum">3</span>{html.escape(isi3) if not j.get("q3lain") else isi3}</div>'
        if h.get("model"):
            ringkas += (f'<div class="jwb"><span class="qnum">4</span><span class="cerita" style="font-size:13.5px">'
                        f'{inti.sorot_teks(h["cerita"], h["model"]["bobot_kata"])}</span></div>'
                        '<div class="kecil" style="text-align:center">Kata yang disorot paling memengaruhi hasil analisis. '
                        'Makin gelap warnanya, makin besar pengaruhnya.</div>')
        st.html(ringkas)
        b1, b2 = st.columns(2)
        b1.button("✎ Ubah jawaban", on_click=ubah_jawaban, use_container_width=True)
        b2.button("↺ Mulai lagi", on_click=ulang, use_container_width=True)

    with kanan:
        st.html('<div style="font-weight:700;font-size:16px">Hasil analisis</div>'
                '<div class="kecil" style="margin-bottom:10px">Berikut hasil analisis berdasarkan informasi yang kamu berikan.</div>')
        if h["jalur"] == "kuis":
            poin, juara = h["poin"], h["juara"]
            total = 5 if j.get("q3") else 4
            judul = " <small>atau</small> ".join(f'<span style="color:{WARNA_TEKS[k]}">{IKON[k]} {k}</span>' for k in juara)
            bars = "".join(inti.bar(k, poin[k], total, WARNA[k], f"{poin[k]} poin") for k in sorted(LABELS, key=lambda k: -poin[k]))
            sens = '<div class="info-ok">🌿 Kamu memilih kemerahan atau terasa perih, jadi kulitmu cenderung <b>sensitif</b>. Pilih produk yang lembut dan bebas pewangi.</div>' if h["sensitif"] else ""
            st.html(f'<div class="kartu meluncur d1"><span class="label-sumber ls-aturan">BERDASARKAN JAWABAN KUIS</span>'
                    f'<div class="hasil-besar">{judul}</div><div class="kecil" style="margin-bottom:6px">'
                    f'{poin[juara[0]]} dari {total} poin · dihitung dengan metode <i>wash-and-wait</i></div>{bars}{sens}</div>')
            if h.get("model"):
                kartu_model(h, "d2")
            else:
                st.html('<div class="kartu meluncur d2 kecil">Ceritakan pengalamanmu di pertanyaan 4 agar hasil analisis juga mempertimbangkan ceritamu.</div>')
            kartu_rekomendasi(juara[0], "d3")
        else:
            k = h["pilihan"]
            m = h["model"]
            st.html(f'<div class="kartu meluncur d1"><span class="label-sumber ls-kamu">PILIHANMU</span>'
                    f'<div class="hasil-besar" style="color:{WARNA_TEKS[k]}">{IKON[k]} {k}</div><div class="kecil">dipilih sendiri</div></div>')
            kartu_model(h, "d2")
            cocok = k in (m["teratas"], m["kedua"] if m["ragu"] else None)
            persen = f'{inti.angka(100 * inti.muat_info().get("aturan_orang_pertama_cocok", 0.55), 0)}%'
            teks = TEKS_SAMA.format(kulit=k) if cocok else TEKS_BEDA.format(model=m["teratas"], persen=persen)
            st.html(f'<div class="kotak-gelap meluncur d3">{teks}</div>')
            kartu_rekomendasi(k, "d4")


# ------------------------------------------------------------------ jalankan
if "hasil" not in st.session_state:
    st.session_state.hasil = None
if st.session_state.get("q0") is None:
    st.session_state.q0 = "Belum tahu pasti"

if st.session_state.hasil is None:
    formulir()
else:
    tampil_hasil(st.session_state.hasil)

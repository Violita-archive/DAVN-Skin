"""
Fungsi bersama untuk aplikasi DAVN Skin:
memuat model & data, prediksi, penjelasan kata, skor kuis, rekomendasi produk, dan potongan HTML.
Semua angka berasal dari file yang disimpan notebook (folder output/).
"""
import html
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import preprocessing as pp

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
LABELS = ["Combination", "Oily", "Dry", "Normal"]
WARNA = {"Combination": "#EC3B93", "Oily": "#F2A33A", "Dry": "#4A90D9", "Normal": "#3BB08F"}
WARNA_TEKS = {"Combination": "#F26AAE", "Oily": "#F5B04F", "Dry": "#7DB4EC", "Normal": "#5ACCA6"}
IKON = {"Combination": "🌗", "Oily": "✨", "Dry": "💧", "Normal": "🌸"}
NAMA_KATEGORI = {"facewash": "Facial Wash", "toner": "Toner", "serum": "Serum & Essence",
                 "moisturizer": "Moisturizer", "sunscreen": "Sunscreen"}
MIN_ULASAN = 15          # produk baru dinilai per jenis kulit kalau ada minimal 15 ulasan
BATAS_DISUKAI = 90.0     # ✓ kalau >= 90% merekomendasikan, ⚠ kalau di bawahnya


# ------------------------------------------------------------------ memuat
@st.cache_resource(show_spinner="Menyiapkan model klasifikasi…")
def muat_model():
    pp.muat_kamus()
    return joblib.load(os.path.join(ROOT, "model_jenis_kulit.joblib"))


@st.cache_data(show_spinner=False)
def muat_info():
    with open(os.path.join(OUT, "info_model.json")) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def muat_csv(nama):
    path = os.path.join(OUT, nama)
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def gambar(nama):
    path = os.path.join(OUT, nama)
    return path if os.path.exists(path) else None


# ------------------------------------------------------------------ prediksi
def siapkan(teks_list):
    """Preprocessing yang sama persis dengan data latih; dukung model teks saja atau teks + produk."""
    model = muat_model()
    bersih = [pp.preprocess(t) for t in teks_list]
    if muat_info().get("pakai_produk"):
        return pd.DataFrame({"teks_final": bersih, "product_slug": ["(tidak diisi)"] * len(bersih)}), bersih
    return bersih, bersih


def skor_relatif(decision):
    d = np.atleast_2d(np.asarray(decision, dtype=float))
    e = np.exp(d - d.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def prediksi_teks(teks):
    """Kembalikan dict: skor per kelas, dua teratas, apakah ragu, teks bersih, dan bobot kata."""
    model = muat_model()
    X, bersih = siapkan([teks])
    skor = skor_relatif(model.decision_function(X))[0]
    kelas = list(model.classes_)
    urut = np.argsort(skor)[::-1]
    teratas, kedua = kelas[urut[0]], kelas[urut[1]]
    ragu = (skor[urut[0]] - skor[urut[1]]) < muat_info().get("batas_ragu", 0.03)
    return {"skor": dict(zip(kelas, skor)), "teratas": teratas, "kedua": kedua, "ragu": bool(ragu),
            "bersih": bersih[0], "bobot_kata": bobot_kata(bersih[0], teratas)}


def prediksi_banyak(teks_list):
    model = muat_model()
    X, _ = siapkan(teks_list)
    skor = skor_relatif(model.decision_function(X))
    kelas = np.array(model.classes_)
    urut = np.argsort(skor, 1)[:, ::-1]
    s_urut = np.sort(skor, 1)[:, ::-1]
    return pd.DataFrame({
        "tebakan": kelas[urut[:, 0]],
        "skor": s_urut[:, 0],
        "tebakan_ke2": kelas[urut[:, 1]],
        "ragu": (s_urut[:, 0] - s_urut[:, 1]) < muat_info().get("batas_ragu", 0.03),
    })


def _bagian_model():
    model = muat_model()
    if "vec" in model.named_steps:
        return model.named_steps["vec"], model.named_steps["clf"], ""
    ct = model.named_steps["fitur"]
    return ct.named_transformers_["teks"], model.named_steps["clf"], ""


def bobot_kata(teks_bersih, kelas):
    """Sumbangan tiap token hasil preprocessing ke skor kelas (TF-IDF x bobot SVM). Bigram dibagi dua."""
    vec, clf, _ = _bagian_model()
    if not hasattr(clf, "coef_") or not teks_bersih:
        return {}
    x = vec.transform([teks_bersih]).tocoo()
    nama = vec.get_feature_names_out()
    k = list(clf.classes_).index(kelas)
    koef = clf.coef_[k]
    if koef.shape[0] != len(nama):          # model teks + produk: bobot teks ada di bagian depan
        koef = koef[: len(nama)]
    bobot = {}
    for j, v in zip(x.col, x.data):
        kontribusi = float(v * koef[j])
        token = nama[j].split()
        for t in token:
            bobot[t] = bobot.get(t, 0.0) + kontribusi / len(token)
    return bobot


def sorot_teks(teks, bobot):
    """Teks asli dengan kata yang mendorong ke kelas teratas disorot (gelap = pengaruh besar)."""
    positif = {k: v for k, v in bobot.items() if v > 0}
    if not positif:
        return html.escape(teks)
    maks = max(positif.values())
    hasil = []
    for bagian in re.split(r"(\s+)", teks):
        if not bagian.strip():
            hasil.append(bagian)
            continue
        token = pp.preprocess(bagian, kembalikan_token=True)
        w = max([positif.get(t, 0.0) for t in token], default=0.0)
        aman = html.escape(bagian)
        if w >= 0.5 * maks:
            hasil.append(f'<span class="hl1">{aman}</span>')
        elif w >= 0.15 * maks:
            hasil.append(f'<span class="hl2">{aman}</span>')
        else:
            hasil.append(aman)
    return "".join(hasil)


# ------------------------------------------------------------------ aturan "kulitku ..." (analisis 8.6)
SUBJEK = r"(?:kulitku|kulit\s+(?:aku|saya|gue|gw|ku)|mukaku|wajahku|muka\s+(?:aku|saya)|skin\s*type\s*(?:aku|ku|saya)|aku\s+(?:yang\s+|yg\s+)?(?:punya\s+)?kulit)"
JENIS = {"Oily": r"(?:oily|berminyak|minyakan)", "Dry": r"(?:kering|dry)",
         "Combination": r"(?:kombinasi|combination|combi)", "Normal": r"normal"}


def aturan_orang_pertama(teks):
    t = str(teks).lower()
    cocok = [k for k, p in JENIS.items() if re.search(SUBJEK + r"\W+(?:\w+\W+){0,2}?" + p + r"\b", t)]
    return cocok[0] if len(cocok) == 1 else None


# ------------------------------------------------------------------ kuis (skor wash-and-wait)
Q1 = {"Terasa kering dan tertarik": "Dry", "Terasa nyaman, tidak kering maupun berminyak": "Normal",
      "Area dahi dan hidung berminyak, pipi normal": "Combination", "Hampir seluruh wajah berminyak": "Oily"}
Q2 = {"Hampir seluruh wajah terlihat berminyak": "Oily", "Hanya area T-zone (dahi, hidung, dan dagu)": "Combination",
      "Wajah tetap normal dan tidak mengilap": "Normal", "Kulit justru terasa kering atau bersisik": "Dry"}
Q3 = {"Jerawat dan komedo": "Oily", "Pori-pori terlihat besar": "Oily", "Kulit kering atau mengelupas": "Dry",
      "Kemerahan atau terasa perih": None, "Tidak memiliki masalah kulit tertentu": "Normal"}


def skor_kuis(j1, j2, j3):
    poin = {k: 0 for k in LABELS}
    if j1:
        poin[Q1[j1]] += 2
    if j2:
        poin[Q2[j2]] += 2
    for g in j3 or []:
        if Q3.get(g):
            poin[Q3[g]] += 1
    maks = max(poin.values())
    juara = [k for k in LABELS if poin[k] == maks and maks > 0]
    return poin, juara, ("Kemerahan atau terasa perih" in (j3 or []))


# ------------------------------------------------------------------ produk
# Nama tampilan cadangan, dipakai hanya kalau nama dari scraping (og:title) belum tersedia.
NAMA_CADANGAN = {
    "creamy-wash": "Creamy Wash", "gentle-skin-cleanser-5": "Gentle Skin Cleanser",
    "essentials-foaming-facial-wash": "Essentials Foaming Facial Wash", "good-morning-gel-cleanser": "Good Morning Gel Cleanser",
    "bright-stuff-face-wash": "Bright Stuff Face Wash", "sakura-white-1": "Sakura White Pinkish Radiance Facial Foam",
    "tamagohada-mild-peeling-face-wash-11": "Tamagohada Mild Peeling Face Wash",
    "gokyujyun-ultimate-moisturizing-face-wash": "Gokujyun Ultimate Moisturizing Face Wash",
    "shirojyon-ultimate-whitening-face-wash": "Shirojyun Ultimate Whitening Face Wash",
    "purifying-neem-face-wash-100-ml": "Purifying Neem Face Wash", "sparkling-white-facial-foam": "Sparkling White Facial Foam",
    "bright-miracle-ultimate-clarity-facial-foam": "Bright Miracle Ultimate Clarity Facial Foam",
    "serum-whip-foam-10x-collagent": "Serum Whip Foam 10x Collagen", "perfect-whip-1": "Perfect Whip Facial Foam",
    "tea-tree-skin-clearing-facial-wash": "Tea Tree Skin Clearing Facial Wash",
    "lightening-micellar-gentle-wash": "Lightening Micellar Gentle Wash",
    "c-white-night-moisturizer-1": "C-White Night Moisturizer", "ultralight-hydraglow-day-cream": "Ultralight Hydraglow Day Cream",
    "lait-crme-sensitive-1": "Lait-Crème Sensitive", "sakura-white-pinkish-radiance-whitening-cream": "Sakura White Pinkish Radiance Cream",
    "dermaglow-multivitamin-cream": "Dermaglow Multivitamin Cream", "glycolic-bright-day-cream-spf17-1": "Glycolic Bright Day Cream SPF 17",
    "creme-soft": "Crème Soft", "hyalucera-moisturizer": "Hyalucera Moisturizer",
    "c-white-lightening-serum": "C-White Lightening Serum", "x-advanced-snail-96-mucin-power-essence": "Advanced Snail 96 Mucin Power Essence",
    "green-tea-seed-serum": "Green Tea Seed Serum", "facial-treatment-essence": "Facial Treatment Essence",
    "madagascar-centella-asiatica-100-ampoule": "Madagascar Centella Asiatica 100 Ampoule",
    "niacinamide-moisture-sabi-beet-brightening-serum": "Niacinamide + Moisture Sabi Beet Serum",
    "the-ordinary-niacinamide-10-zinc-1": "Niacinamide 10% + Zinc 1%", "brightening-face-serum-32": "Brightening Face Serum",
    "hydrashoothe-sunscreen-gel-spf45-3": "Hydrasoothe Sunscreen Gel SPF 45",
    "hydramax-c-sunscreen-serum-spf-50-pa-blueloght-protection-brightening-1": "Hydramax-C Sunscreen Serum SPF 50",
    "uv-aqua-rich-watery-essence-1": "UV Aqua Rich Watery Essence", "sun-protection-spf-30-pa": "Sun Protection SPF 30 PA+++",
    "uv-perfect-matte-and-fresh-long-uv-spf-50-pa": "UV Perfect Matte & Fresh SPF 50", "cica-beat-the-sun": "Cica Beat The Sun",
    "uv-moisture-milk": "UV Moisture Milk", "uv-moisture-gel-69": "UV Moisture Gel",
    "avoskin-miraculous-refining-toner-1": "Miraculous Refining Toner", "aha-bha-clarifying-treatment-toner": "AHA/BHA Clarifying Treatment Toner",
    "gokujyun-ultimate-moisturizing-lotion-2": "Gokujyun Ultimate Moisturizing Lotion", "skin-conditioner-90": "Hatomugi Skin Conditioner",
    "pyunkang-yul-essence-toner": "Essence Toner", "30-days-miracle-toner": "AHA BHA PHA 30 Days Miracle Toner",
    "air-mawar": "Air Mawar", "face-tonic-green-tea": "Face Tonic Green Tea",
}


def nama_rapi(slug):
    return NAMA_CADANGAN.get(slug) or " ".join(k.capitalize() for k in str(slug).split("-") if not k.isdigit())


@st.cache_data(show_spinner=False)
def tabel_produk():
    """Satu baris per produk: ringkasan semua jenis kulit + info tambahan + gambar."""
    rek = muat_csv("rekap_produk.csv")
    if rek.empty:
        return pd.DataFrame()
    rek = rek.assign(w_rat=rek.rata_rating * rek.jumlah_ulasan, w_rec=rek.persen_rekomendasi * rek.jumlah_ulasan)
    g = rek.groupby(["kategori", "brand", "product_slug"]).agg(
        jumlah_ulasan=("jumlah_ulasan", "sum"), w_rat=("w_rat", "sum"), w_rec=("w_rec", "sum")).reset_index()
    g["rata_rating"] = g.w_rat / g.jumlah_ulasan
    g["persen_rekomendasi"] = g.w_rec / g.jumlah_ulasan
    g = g.drop(columns=["w_rat", "w_rec"])
    dp = muat_csv("daftar_produk.csv")
    if not dp.empty:
        g = g.merge(dp.drop(columns=[c for c in ["kategori", "brand"] if c in dp.columns]), on="product_slug", how="left")
    ip = muat_csv("info_produk.csv")
    if not ip.empty:
        g = g.merge(ip, on="product_slug", how="left")
    if "nama_produk" not in g:
        g["nama_produk"] = None
    if "image_url" not in g:
        g["image_url"] = None
    # nama dari scraping dipakai kalau ada; kalau belum, pakai nama tampilan cadangan
    belum = g["image_url"].isna() | g["nama_produk"].isna()
    g.loc[belum, "nama_produk"] = g.loc[belum, "product_slug"].apply(nama_rapi)
    # penilaian per jenis kulit
    per_kulit = {}
    for slug, s in rek[rek.jumlah_ulasan >= MIN_ULASAN].groupby("product_slug"):
        per_kulit[slug] = {r.skin_type: (r.persen_rekomendasi, r.rata_rating, r.jumlah_ulasan) for r in s.itertuples()}
    g["per_kulit"] = g["product_slug"].map(lambda s: per_kulit.get(s, {}))
    g["kurang_disukai"] = g["per_kulit"].map(lambda d: [k for k in LABELS if k in d and d[k][0] < BATAS_DISUKAI])
    return g


def rekomendasi_untuk(kulit, n=3):
    """Produk teratas untuk satu jenis kulit, maksimal satu per kategori supaya bervariasi."""
    t = tabel_produk()
    if t.empty:
        return t
    t = t.assign(rec_k=t.per_kulit.map(lambda d: d.get(kulit, (np.nan,))[0]),
                 rat_k=t.per_kulit.map(lambda d: d.get(kulit, (np.nan, np.nan))[1]),
                 n_k=t.per_kulit.map(lambda d: d.get(kulit, (np.nan, np.nan, np.nan))[2]))
    t = t.dropna(subset=["rec_k"]).sort_values(["rec_k", "rat_k", "n_k"], ascending=False)
    return t.groupby("kategori").head(1).head(n)


# ------------------------------------------------------------------ potongan HTML
WARNA_ILUS = {"facewash": ("#D7ECF7", "#4A90D9"), "toner": ("#F7D3E5", "#EC3B93"), "serum": ("#FBE3C4", "#B5701A"),
              "moisturizer": ("#DFF2E9", "#3BB08F"), "sunscreen": ("#FFF1C9", "#E0A100")}


def ilustrasi(kategori, warna=None, tutup=None):
    warna, tutup = warna or WARNA_ILUS.get(kategori, ("#F7D3E5", "#EC3B93"))[0], tutup or WARNA_ILUS.get(kategori, ("#F7D3E5", "#EC3B93"))[1]
    """Ilustrasi kemasan generik (tanpa logo) dipakai kalau gambar produk tidak tersedia."""
    bentuk = {
        "toner": '<rect x="21" y="6" width="18" height="12" rx="3" fill="{t}"/><path d="M19 18 h22 q5 3 5 10 v52 q0 5 -5 5 h-22 q-5 0 -5 -5 v-52 q0 -7 5 -10z" fill="{w}"/>',
        "serum": '<rect x="25" y="3" width="10" height="12" rx="5" fill="{t}"/><rect x="24" y="15" width="12" height="6" fill="{t}"/><rect x="18" y="21" width="24" height="62" rx="4" fill="{w}"/>',
        "facewash": '<rect x="18" y="68" width="24" height="15" rx="3" fill="{t}"/><path d="M16 8 h28 l-2 60 h-24z" fill="{w}"/>',
        "moisturizer": '<rect x="12" y="40" width="36" height="10" rx="3" fill="{t}"/><rect x="10" y="50" width="40" height="33" rx="5" fill="{w}"/>',
        "sunscreen": '<rect x="22" y="70" width="16" height="13" rx="2" fill="{t}"/><path d="M18 8 h24 l-3 62 h-18z" fill="{w}"/>',
    }.get(kategori, '<rect x="18" y="12" width="24" height="70" rx="5" fill="{w}"/>')
    isi = bentuk.format(w=warna, t=tutup)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 90"><ellipse cx="30" cy="86" rx="16" ry="2.5" fill="#000" opacity=".07"/>'
           f'{isi}<rect x="22" y="48" width="16" height="2.4" rx="1" fill="#fff" opacity=".8"/>'
           f'<rect x="22" y="53" width="10" height="2" rx="1" fill="#fff" opacity=".6"/></svg>')
    import base64
    # dikirim sebagai gambar data-URI, karena st.html menyaring tag <svg> langsung
    return f'<img class="ilus" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}"/>'


def foto_produk_html(row, kelas="foto"):
    """<img> dari file lokal (kalau ada) atau URL hasil scraping; selain itu ilustrasi."""
    file_g = row.get("file_gambar") if isinstance(row, dict) else getattr(row, "file_gambar", None)
    url = row.get("image_url") if isinstance(row, dict) else getattr(row, "image_url", None)
    kat = row.get("kategori") if isinstance(row, dict) else getattr(row, "kategori", "")
    if isinstance(file_g, str) and os.path.exists(os.path.join(ROOT, file_g)):
        import base64
        with open(os.path.join(ROOT, file_g), "rb") as f:
            data = base64.b64encode(f.read()).decode()
        return f'<div class="{kelas}"><img src="data:image/jpeg;base64,{data}"/></div>'
    if isinstance(url, str) and url.startswith("http"):
        return f'<div class="{kelas}"><img src="{html.escape(url)}" loading="lazy"/></div>'
    return f'<div class="{kelas}"><span class="il">Ilustrasi produk</span>{ilustrasi(kat)}</div>'


def bar(label, nilai, maks, warna, teks_kanan, lebar_label="22%"):
    pct = 0 if maks <= 0 else max(0, min(100, 100 * nilai / maks))
    return (f'<div class="pbar"><span class="l" style="width:{lebar_label}">{html.escape(label)}</span>'
            f'<span class="t"><b style="width:{pct:.1f}%;background:{warna}"></b></span>'
            f'<span class="n">{teks_kanan}</span></div>')


def chip(kelas):
    return f'<span class="chip c-{kelas.lower()}">{IKON[kelas]} {kelas}</span>'


def angka(x, d=1):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def muat_css():
    with open(os.path.join(ROOT, "gaya.css")) as f:
        st.html(f"<style>{f.read()}</style>")


def catatan_kaki():
    info = muat_info()
    st.html('<div class="kaki">DAVN Skin merupakan prototipe Final Project Text Mining yang menggunakan model Support Vector Machine (SVM) linear, '
            f'dilatih berdasarkan {angka(info.get("jumlah_data_bersih", 0), 0)} ulasan produk dari Female Daily. '
            'Proyek ini tidak berafiliasi dengan Female Daily. Informasi yang disajikan bukan merupakan saran dermatologis.</div>')

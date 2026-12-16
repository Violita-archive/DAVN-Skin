"""
Fungsi text preprocessing untuk klasifikasi jenis kulit (Female Daily).
Dipakai di notebook dan di aplikasi Streamlit agar prosesnya identik.
"""
import csv
import os
import re

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Lokasi kamus: satu folder dengan file ini (aman dipanggil dari folder mana pun, termasuk Streamlit)
KAMUS_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kamus_normalisasi.csv")

# --- Kata negasi: TIDAK dibuang sebagai stopword ---
NEGASI = {"tidak", "bukan", "belum", "kurang", "jangan", "tanpa"}

# --- Normalisasi manual (menimpa kamus umum) ---
KAMUS_MANUAL = {
    # negasi
    "ga": "tidak", "gak": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "kagak": "tidak", "ndak": "tidak",
    "gaada": "tidak ada", "gada": "tidak ada", "tnp": "tanpa",
    "blm": "belum", "blom": "belum", "krg": "kurang", "jgn": "jangan",
    # umum
    "bgt": "banget", "bngt": "banget", "bget": "banget", "yg": "yang", "dgn": "dengan",
    "pake": "pakai", "make": "pakai", "pakek": "pakai", "udh": "sudah", "udah": "sudah",
    "sdh": "sudah", "dah": "sudah", "jd": "jadi", "jdi": "jadi", "krn": "karena", "karna": "karena",
    "tp": "tapi", "tpi": "tapi", "kalo": "kalau", "klo": "kalau", "sm": "sama",
    "bikin": "buat", "skrg": "sekarang", "msh": "masih", "lg": "lagi", "aja": "saja",
    "muka": "wajah", "mukaku": "wajah", "kulitku": "kulit", "wajahku": "wajah",
    # istilah skincare / jenis kulit
    "oily": "berminyak", "minyakan": "berminyak", "dry": "kering",
    "combi": "kombinasi", "kombi": "kombinasi", "combination": "kombinasi",
    "sensi": "sensitif", "sensitive": "sensitif", "acne": "jerawat", "jerawatan": "berjerawat",
    "bruntusan": "beruntusan", "bruntus": "beruntusan",
    "moist": "lembap", "moisturizing": "melembapkan", "lembab": "lembap",
    "melembabkan": "melembapkan", "hydrating": "hidrasi",
    "ss": "sunscreen", "sunblock": "sunscreen", "fw": "facewash",
}

# --- Stopword tambahan (partikel/kata pengisi) ---
STOPWORD_TAMBAHAN = {
    "nya", "sih", "deh", "dong", "kok", "loh", "lho", "ya", "yaa", "nih", "tuh", "kak",
    "aku", "saya", "gue", "gw", "ku", "mu", "aja", "saja", "gitu", "gini", "banget", "bener",
    "emang", "pokoknya", "produk", "produknya", "pakai", "pas", "kayak", "kaya", "jadi", "sama",
}

_stemmer = StemmerFactory().create_stemmer()
_stopwords = (set(StopWordRemoverFactory().get_stop_words()) | STOPWORD_TAMBAHAN) - NEGASI
_kamus = None
_stem_cache = {}


def muat_kamus(path=KAMUS_DEFAULT):
    """Muat kamus umum (CSV slang,formal) lalu timpa dengan kamus manual."""
    global _kamus
    kamus = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                kamus[row["slang"]] = row["formal"]
    kamus.update(KAMUS_MANUAL)
    _kamus = kamus
    return kamus


def case_folding(teks):
    return str(teks).lower()


def cleaning(teks):
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)       # URL
    teks = re.sub(r"[@#]\w+", " ", teks)                  # mention / hashtag
    teks = re.sub(r"\bmake\s*-?\s*up\b", "makeup", teks)  # "make up" -> satu kata (bukan "pakai up")
    teks = re.sub(r"\d+", " ", teks)                      # angka
    teks = re.sub(r"[^a-z\s]", " ", teks)                 # emoji & tanda baca
    teks = re.sub(r"([a-z])\1{2,}", r"\1", teks)          # huruf berulang: bangettt -> banget
    return re.sub(r"\s+", " ", teks).strip()


def tokenizing(teks):
    return teks.split()


def normalisasi(tokens):
    if _kamus is None:
        muat_kamus()
    hasil = []
    for t in tokens:
        for w in _kamus.get(t, t).split():
            # putaran kedua: seragamkan hasil kamus umum (mis. "enggak" -> "tidak")
            hasil.append(KAMUS_MANUAL.get(w, w))
    return hasil


def hapus_stopword(tokens):
    return [t for t in tokens if t not in _stopwords and len(t) > 1]


def stemming(tokens):
    hasil = []
    for t in tokens:
        if t not in _stem_cache:
            _stem_cache[t] = _stemmer.stem(t)
        hasil.append(_stem_cache[t])
    return hasil


def preprocess(teks, normal=True, stopword=True, stem=True, kembalikan_token=False):
    """Pipeline lengkap. Parameter normal/stopword/stem dipakai untuk skenario S3."""
    tokens = tokenizing(cleaning(case_folding(teks)))
    if normal:
        tokens = normalisasi(tokens)
    if stopword:
        tokens = hapus_stopword(tokens)
    if stem:
        tokens = stemming(tokens)
    return tokens if kembalikan_token else " ".join(tokens)

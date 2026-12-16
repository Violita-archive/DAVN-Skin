"""
Scraper ulasan Female Daily (reviews.femaledaily.com)
Final Project Text Mining - Klasifikasi Jenis Kulit Berdasarkan Ulasan

Data halaman (daftar produk, ulasan, dan jenis kulit penulis) dibaca dari JSON
__NEXT_DATA__ pada HTML setiap halaman.

Alur: kategori -> daftar produk -> halaman ulasan tiap produk -> CSV

Instalasi: pip install requests pandas
Eksekusi : python femaledaily_scraper.py
"""

import csv
import json
import os
import random
import re
import time
from datetime import datetime

import requests

# 1. Pengaturan

BASE = "https://reviews.femaledaily.com"

# URL halaman daftar produk tiap kategori tanpa parameter page
CATEGORIES = {
    "facewash":    "/products/cleanser/facial-wash",
    "toner":       "/products/cleanser/toner",
    "serum":       "/products/treatment/serum-essence",
    "moisturizer": "/products/moisturizer/cream-1",
    "sunscreen":   "/products/moisturizer/sun-protection-1",
}

TARGET_PER_CATEGORY = 1600   # target ulasan per kategori
MAX_PRODUCT_PAGES = 15       # batas halaman daftar produk per kategori
MAX_REVIEW_PAGES = 20        # batas halaman ulasan per produk
MIN_REVIEWS_PER_PRODUCT = 5  # batas minimal ulasan per produk
DELAY = (1.5, 3.0)           # jeda acak antarpermintaan (detik)

OUTPUT_CSV = "femaledaily_reviews_raw.csv"
LOG_DONE = "produk_selesai.txt"   # catatan produk yang telah selesai (resume)

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/120.0 Safari/537.36"),
    "Accept-Language": "id-ID,id;q=0.9,en;q=0.8",
}

# Kolom yang disimpan; username tidak disimpan
FIELDS = [
    "review_id", "kategori", "brand", "produk", "product_slug",
    "tanggal", "rating", "recommended", "lama_pemakaian",
    "skin_type", "skin_tone", "skin_undertone", "age_range",
    "review_text",
]

session = requests.Session()
session.headers.update(HEADERS)


# 2. Fungsi bantu

NEXT_DATA_RE = re.compile(r"__NEXT_DATA__\s*=\s*(\{.*?\})\s*\n\s*module\s*=", re.S)


def extract_next_data(html: str) -> dict:
    """JSON __NEXT_DATA__ diambil dari HTML halaman."""
    m = NEXT_DATA_RE.search(html)
    if m:
        return json.loads(m.group(1))
    # Cadangan untuk tag <script id="__NEXT_DATA__">
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if m:
        return json.loads(m.group(1))
    raise ValueError("__NEXT_DATA__ tidak ditemukan di halaman")


def find_key(obj, key):
    """Key dicari pada seluruh struktur JSON."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            found = find_key(v, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = find_key(v, key)
            if found is not None:
                return found
    return None


def get_state(url: str, params: dict, retries: int = 3) -> dict:
    """Halaman diminta dan __NEXT_DATA__ dikembalikan."""
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=30)
            r.raise_for_status()
            return extract_next_data(r.text)
        except Exception as e:
            wait = 5 * attempt
            print(f"   ! gagal ({e}), coba lagi {wait} detik...")
            time.sleep(wait)
    return {}


def review_count(p: dict):
    """Jumlah ulasan produk dari beberapa kemungkinan nama field."""
    rating = p.get("rating") if isinstance(p.get("rating"), dict) else {}
    for v in (p.get("total_review"), rating.get("total"), p.get("total_reviews"),
              p.get("review_count"), p.get("rating_total")):
        if isinstance(v, (int, float)):
            return v
    return None  # produk tetap diambil apabila jumlah tidak diketahui


def find_review_list(obj):
    """List ulasan dicari berdasarkan dict yang memuat 'text' dan 'user'."""
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) and "text" in x and "user" in x for x in obj):
            return obj
        for v in obj:
            found = find_review_list(v)
            if found:
                return found
    elif isinstance(obj, dict):
        for v in obj.values():
            found = find_review_list(v)
            if found:
                return found
    return None


def sleep():
    time.sleep(random.uniform(*DELAY))


# 3. Daftar produk per kategori

def get_products(category_path: str):
    """Daftar produk dikembalikan sebagai list dict."""
    products = []
    url = BASE + category_path
    for page in range(1, MAX_PRODUCT_PAGES + 1):
        state = get_state(url, {"brand": "", "order": "popular", "page": page})
        # pageProps.initialProducts atau initialState.storeProducts
        store = find_key(state, "initialProducts") or find_key(state, "storeProducts") or {}
        items = store.get("data") or []
        if not items:
            if page == 1:
                print("   ! daftar produk kosong. Jalankan sel DEBUG untuk melihat strukturnya.")
            break
        if page == 1:
            print(f"   (contoh key produk: {list(items[0].keys())})")
        for p in items:
            total = review_count(p)
            if total is not None and total < MIN_REVIEWS_PER_PRODUCT:
                continue
            brand_slug = (p.get("brand") or {}).get("slug", "")
            products.append({
                "path": f"{category_path}/{brand_slug}/{p['slug']}",
                "slug": p["slug"],
                # Nama produk berada pada p["product"]["name"]
                "name": " ".join(x for x in [
                    ((p.get("product") or {}).get("name") if isinstance(p.get("product"), dict) else ""),
                    p.get("name", "")] if x).strip(),
                "brand": (p.get("brand") or {}).get("name", ""),
                "total": total,
            })
        print(f"   halaman produk {page}: +{len(items)} produk")
        sleep()
    return products


# 4. Ulasan satu produk

def get_reviews(product: dict, kategori: str):
    rows = []
    url = BASE + product["path"]
    page = 1
    while page <= MAX_REVIEW_PAGES:
        params = {
            "tab": "reviews", "cat": "", "cat_id": 0, "age_range": "",
            "skin_type": "", "skin_tone": "", "skin_undertone": "",
            "hair_texture": "", "hair_type": "", "order": "newest", "page": page,
        }
        state = get_state(url, params)
        reviews = (find_key(state, "storeProduct") or {}).get("reviews") or {}
        data = reviews.get("data") or find_review_list(state) or []
        if not data:
            if page == 1:
                print("   ! ulasan tidak ditemukan di halaman produk ini")
            break

        for rv in data:
            user = rv.get("user") or {}
            skin = user.get("skin") or {}
            rows.append({
                "review_id": rv.get("reviewer_id"),
                "kategori": kategori,
                "brand": product["brand"],
                "produk": product["name"],
                "product_slug": product["slug"],
                "tanggal": (rv.get("date") or "")[:10],
                "rating": (rv.get("rating") or {}).get("user"),
                "recommended": rv.get("is_recommended"),
                "lama_pemakaian": rv.get("duration_of_use"),
                "skin_type": skin.get("type", ""),
                "skin_tone": skin.get("tone", ""),
                "skin_undertone": skin.get("undertone", ""),
                "age_range": user.get("age_range", ""),
                "review_text": (rv.get("text") or "").replace("\r", " ").replace("\n", " ").strip(),
            })

        pag = reviews.get("pagination") or find_key(state, "pagination") or {}
        total_page = pag.get("total_page") if isinstance(pag, dict) else None
        if total_page is not None and page >= total_page:
            break
        if total_page is None and len(data) < 10:   # perkiraan halaman terakhir
            break
        page += 1
        sleep()
    return rows


# 5. Program utama

def main():
    start = datetime.now()
    done = set()
    if os.path.exists(LOG_DONE):
        with open(LOG_DONE, encoding="utf-8") as f:
            done = {line.strip() for line in f if line.strip()}

    new_file = not os.path.exists(OUTPUT_CSV)
    out = open(OUTPUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    # Jumlah ulasan tersimpan per kategori dihitung untuk resume
    per_cat = {}
    if not new_file:
        with open(OUTPUT_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                per_cat[row["kategori"]] = per_cat.get(row["kategori"], 0) + 1

    total = 0
    for kategori, path in CATEGORIES.items():
        if per_cat.get(kategori, 0) >= TARGET_PER_CATEGORY:
            print(f"[{kategori}] sudah mencapai target ({per_cat[kategori]} ulasan)")
            continue
        if "ISI_SENDIRI" in path:
            print(f"[{kategori}] dilewati: URL kategori belum diisi")
            continue
        print(f"\n=== Kategori: {kategori} ===")
        products = get_products(path)
        print(f"   {len(products)} produk akan diambil ulasannya")

        for i, prod in enumerate(products, 1):
            if prod["path"] in done:
                continue
            rows = get_reviews(prod, kategori)
            writer.writerows(rows)
            out.flush()
            with open(LOG_DONE, "a", encoding="utf-8") as f:
                f.write(prod["path"] + "\n")
            total += len(rows)
            per_cat[kategori] = per_cat.get(kategori, 0) + len(rows)
            print(f"   [{i}/{len(products)}] {prod['brand']} - {prod['name']}: "
                  f"{len(rows)} ulasan (kategori ini: {per_cat[kategori]}, "
                  f"total sesi ini: {total})")
            if per_cat[kategori] >= TARGET_PER_CATEGORY:
                print(f"   Target {TARGET_PER_CATEGORY} ulasan tercapai, lanjut kategori berikutnya")
                break
            sleep()

    out.close()
    print(f"\nSelesai. {total} ulasan baru disimpan ke {OUTPUT_CSV}")
    print(f"Periode scraping: {start:%d-%m-%Y %H:%M} s/d {datetime.now():%d-%m-%Y %H:%M}")
    print("(Catat periode ini untuk laporan bagian Dataset.)")


if __name__ == "__main__":
    main()

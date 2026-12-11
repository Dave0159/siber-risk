# Deteksi & Klasifikasi Phishing Otomatis

MVP sesuai dokumen perencanaan: input URL, scraping metadata, ekstraksi fitur,
klasifikasi Random Forest dari dataset publik asli, riwayat dan statistik di satu dashboard.

## Struktur

```
app/
  main.py       # FastAPI: /, /scan, /history, /stats
  database.py   # engine + session (SQLite dev, PostgreSQL produksi)
  models.py     # SQLAlchemy: scanned_urls, page_metadata, extracted_features, predictions, users
  scraper.py    # requests + BeautifulSoup + whois + cek SSL/redirect/robots.txt
  features.py   # FEATURE_NAMES, MODEL_FEATURES, build_features, explain
  ml.py         # load models/model.pkl, prediksi + ambang label
  static/index.html  # dashboard HTML/JS + Chart.js
scripts/prepare_dataset.py  # unduh dataset publik -> dataset/phishing_url_features.csv
scripts/train_model.py      # latih + evaluasi model -> models/model.pkl
scripts/eval_external.py    # uji model pada OpenPhish + Tranco -> models/external_eval.json
dataset/        # data latih (fitur hasil ekstraksi, sudah di-commit)
models/         # model.pkl + model_meta.json (metrik evaluasi)
tests/          # unit test fitur + end-to-end API
```

## Dataset dan model

Data latih: **11.430 URL** (50% phishing dari PhishTank, 50% sah dari
Alexa/Common Crawl) dari benchmark Vrbančič et al. (2020), *Datasets for
phishing websites detection*, Data in Brief, lisensi CC BY 4.0.
Mirror: [pirocheto/phishing-url](https://huggingface.co/datasets/pirocheto/phishing-url).

Fitur model (13): panjang URL, jumlah subdomain, kata kunci mencurigakan,
rasio karakter spesial/digit, jumlah hyphen, IP/`@`, kedalaman path, HTTPS,
jumlah redirect, form password, dan umur domain. Status sertifikat SSL tetap
diambil dan ditampilkan, tetapi bukan input model karena dataset tidak punya
kolom itu.

Model: `RandomForestClassifier` (200 pohon, `class_weight="balanced"`).
Split uji: **GroupShuffleSplit per domain, 20%** supaya domain yang sama tidak
muncul di train dan test.

Hasil evaluasi (2.278 URL uji):

| | nilai |
|---|---|
| Akurasi | **0,8898 (88,98%)** |
| Precision aman / phishing | 0,91 / 0,87 |
| Recall aman / phishing | 0,88 / 0,90 |
| F1 aman / phishing | 0,90 / 0,88 |

Confusion matrix (baris = label asli, kolom = prediksi):

```
              aman  phishing
aman          1083       142
phishing       109       944
```

Angka lengkap ada di `models/model_meta.json`. Model biner (aman/phishing);
label `mencurigakan` dipakai saat P(phishing) berada di 0,35–0,65.

### Uji eksternal (URL di luar data latih)

`scripts/eval_external.py` menguji model yang tersimpan pada 300 URL phishing
terbaru dari feed publik **OpenPhish** dan 300 domain teratas **Tranco**
(domain yang ada di data latih dibuang). Metadata halaman diambil dengan
scraper yang sama seperti `/scan`; umur domain diambil dari RDAP dengan
fallback WHOIS. Hasil lengkap: `models/external_eval.json`.

```bash
.venv/bin/python scripts/eval_external.py --limit 300 --workers 16
```

Hasil pada 600 URL (300 aman, 300 phishing):

| aturan keputusan | akurasi | confusion matrix (aman/phishing) |
|---|---|---|
| P(phishing) ≥ 0,5 | **0,9533 (95,33%)** | `[[294, 6], [22, 278]]` |
| label `phishing` di `/scan` (≥ 0,65) | **0,9217 (92,17%)** | `[[297, 3], [44, 256]]` |

Pada ambang 0,5: precision phishing 0,98, recall 0,93. Pada ambang 0,65:
precision 0,99, recall 0,85, dan 47 URL masuk label `mencurigakan`.
Kesalahan yang tersisa didominasi halaman phishing di platform gratis
(`blogspot.com`, `pages.dev`, `weebly.com`): domain induknya berumur tua,
sehingga fitur umur domain tidak menolong. Tiga domain sah yang ditandai
phishing (mis. `w2rt6byl5nf1opmc-a.com`) berumur di bawah 30 hari.

Catatan: dataset UCI PhiUSIIL (967) juga diuji, tetapi semua URL sahnya berupa
halaman depan tanpa path. Modelnya jadi menandai setiap URL berpath sebagai
phishing, sehingga dataset itu tidak dipakai.

## Jalan lokal

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python scripts/train_model.py     # opsional, model sudah di-commit
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Buka http://localhost:8000. Tanpa `DATABASE_URL`, data masuk ke `phishing.db` (SQLite).
Untuk PostgreSQL: `DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/db`.

Buat ulang data latih (perlu `pyarrow`, hasilnya sudah di-commit):

```bash
.venv/bin/python scripts/prepare_dataset.py
```

## Endpoint

```bash
curl -X POST localhost:8000/scan -H 'Content-Type: application/json' \
  -d '{"url":"http://paypal-verify-login.xyz/account"}'
curl 'localhost:8000/history?limit=20'
curl 'localhost:8000/stats?days=7'
```

`/scan` mengembalikan label (`aman`/`mencurigakan`/`phishing`), `confidence`
(kekuatan keputusan aman/phishing), `probabilities`, metadata halaman, fitur,
dan `reasons`. Jika halaman tidak bisa diakses atau diblokir robots.txt, scan
tetap berjalan dengan fitur URL saja dan memberi `note`.

## Docker

```bash
docker compose up --build
```

API + PostgreSQL. Dashboard di http://localhost:8000; model dilatih saat build
dari CSV yang sudah di-commit (tidak perlu unduh dataset).

## Catatan / batasan

- Akurasi 88,98% berasal dari split per domain pada 11.430 URL. Dataset ini
  lebih kecil dari PhiUSIIL, jadi hasilnya bisa berbeda pada trafik nyata.
- Umur domain dari WHOIS sering gagal (-1 = tidak diketahui). Model dilatih
  dengan nilai -1 juga, dan hasil tanpa umur domain lebih berhati-hati.
- `users` sudah ada di model, tetapi belum ada endpoint login/auth.
- Tabel dibuat dengan `create_all`, belum ada Alembic.
- Host privat/loopback tidak di-scrape (pencegahan SSRF sederhana).
- Hasil bersifat advisory, bukan pemblokiran real-time.

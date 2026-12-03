# Backend Pantes Visual Search

Backend FastAPI ini memakai `facebook/dinov2-base`, satu view gambar, dan Qdrant embedded untuk membandingkan fitur visual foto upload dengan seluruh aset. Tidak ada filter `kode_dept`, voting kategori, atau pemilihan berdasarkan nama file upload. Qdrant menyimpan vektor dan payload `barcode`, `filename`, `model_version`, serta `preprocessing_version`. Gambar asli tetap berada di `gambar/`.

Setelah similarity menghasilkan barcode, endpoint `POST /v1/product-details` membaca `tm_barang` dan `tm_dept` **hanya di MongoDB pusat** sesuai `.env`, lalu mendekripsi nama jenis di backend. Firebase dan database cabang tidak dipakai.

## Komponen dan Alur Backend

| Komponen | Tugas |
| --- | --- |
| `scripts/index_qdrant.py` | Membaca piksel foto katalog, membuat embedding DINOv2, lalu menyimpan vektor + barcode ke Qdrant. Tidak terhubung ke Mongo. |
| `app/local_catalog.py` | Menentukan barcode dari nama file dan mencari file gambar lokal yang aman untuk disajikan. |
| `app/image_utils.py` | Validasi file upload, orientasi EXIF, RGB, dan satu crop tengah 86%. Crop fokus tambahan dihapus; tidak ada segmentasi objek. |
| `app/embedder.py` | Menjalankan DINOv2 Base dan menormalisasi token CLS 768 dimensi. Small 384 dimensi dan CLIP single-view masih didukung jika dikonfigurasi, tetapi perlu indeks dan threshold tersendiri. |
| `app/qdrant_store.py` | Cek kesiapan model/preprocessing dan query cosine berdasarkan vektor gambar, dengan threshold dan pagination. |
| `app/search_service.py` | Mengatur proses query: preprocess foto, buat embedding, cari di Qdrant dengan threshold dan pagination, lalu susun hasil barcode dan skor. |
| `app/product_service.py` + `app/decryption.py` | Query barcode di `tm_barang` pusat, hubungkan `kode_dept` ke `tm_dept` pusat, decrypt nama jenis, dan batasi respons ke field katalog yang diminta. |
| `app/main.py` | Menyediakan API FastAPI untuk similarity, detail batch dari pusat, gambar lokal, dan health check. |

Saat **indexing**: `gambar/` -> Pillow -> DINOv2 Base -> Qdrant (`data/qdrant-base/`). Saat **request pencarian**: foto upload -> DINOv2 Base -> Qdrant berdasarkan vektor visual -> barcode + skor -> frontend -> `POST /v1/product-details` -> MongoDB pusat hanya untuk detail kartu. `kode_dept` tidak digunakan untuk menentukan atau mengubah ranking hasil. Browser mengambil gambar via `GET /v1/catalog-image/{barcode}`.

## Persiapan

Jalankan dari folder `backend/`, dengan Python 3.11+:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
test -f .env || cp .env.example .env
```

Variabel `.env` aktif:

| Variabel | Default | Kegunaan |
| --- | --- | --- |
| `APP_IMAGE_DIR` | `gambar` | Folder file gambar katalog. |
| `APP_QDRANT_PATH` | `data/qdrant-base` | Folder indeks Base, terpisah dari indeks Small lama. |
| `APP_QDRANT_COLLECTION` | `pantes_images_base` | Nama koleksi vektor Base. |
| `APP_MODEL_NAME` | `facebook/dinov2-base` | Model untuk indeks dan query, harus sama. Base memakai 768 dimensi; Small 384 dimensi. |
| `APP_MODEL_REVISION` | kosong | Revisi model opsional; jika diubah, rebuild indeks. |
| `APP_DEVICE` | `auto` | `auto`, `cpu`, `mps`, atau `cuda`. |
| `APP_DEFAULT_PAGE_SIZE` | `10` | Jumlah model yang dikirim pada halaman pertama dan setiap `Load more`. |
| `APP_MAX_PAGE_SIZE` | `50` | Batas maksimum `page_size` yang boleh diminta client. |
| `APP_MAX_SEARCH_OFFSET` | `10000` | Batas offset pagination untuk mencegah request tidak wajar. |
| `APP_SIMILARITY_THRESHOLD` | `0.75` | Skor cosine minimum, bukan angka akurasi. Nilai dipertahankan sebagai titik uji awal; Small dan Base punya distribusi skor berbeda sehingga perlu evaluasi ulang. |
| `APP_SEARCH_TIMEOUT_MS` | `15000` | Batas waktu pencarian. |
| `APP_CORS_ALLOWED_ORIGINS` | localhost:1754 | Origin frontend yang diizinkan. |
| `APP_MONGO_URI` | kosong | URI MongoDB yang bisa dijangkau **host backend**. Jika memakai VPN/WireGuard/tunnel, koneksi harus aktif di host ini. |
| `APP_MONGO_CENTER_DB` | kosong | Nama DB pusat berisi `tm_barang` dan `tm_dept`; tidak dipakai sebagai pola nama DB cabang. |
| `APP_MONGO_TM_BARANG_COLLECTION` | `tm_barang` | Collection barang pusat. |
| `APP_MONGO_TM_DEPT_COLLECTION` | `tm_dept` | Collection nama jenis pusat. |
| `APP_MONGO_FIELD_BARCODE` | `kode_barcode` | Field barcode utama pada `tm_barang`; alias `barcode` dan `kode_barang` juga didukung. |
| `APP_MONGO_QUERY_TIMEOUT_MS` | `10000` | Batas waktu query Mongo. |
| `APP_PRODUCT_BATCH_MAX` | `50` | Jumlah barcode unik maksimal dalam satu request detail. |
| `APP_ENC_KEY_DEC` | kosong | Key dekripsi nama jenis di backend; jangan taruh di frontend atau commit. |

Isi Mongo dan key di `backend/.env`; jangan commit `.env`. Frontend/user tidak perlu akses Mongo langsung. Jika URI memakai `localhost:27017`, Mongo atau tunnel harus benar-benar mendengarkan di alamat itu pada host backend. Jika storage penuh, kosongkan ruang terlebih dahulu sebelum mengunduh bobot model.

## Indeks Katalog

Simpan foto di `gambar/`, misalnya `14991534.jpeg` untuk barcode `14991534`. Ekstensi yang diterima: JPG, JPEG, PNG, WEBP. Harus satu file per barcode; nama yang sama dengan ekstensi berbeda ditolak agar hasil tidak ambigu.

```bash
python scripts/index_qdrant.py
```

Indexing tidak membaca metadata dari MongoDB. Kode barcode berasal dari nama file aset untuk menghubungkan gambar hasil ke detail barang, bukan untuk menghitung similarity. Indexing dan similarity bisa berjalan tanpa akses database pusat; hanya pengambilan detail kartu yang memerlukan Mongo/VPN.

Script membuat satu embedding per gambar menggunakan crop tengah 86% yang sama seperti endpoint upload. Posisikan objek di tengah foto. Untuk rebuild setelah gambar, model, atau preprocessing berubah:

```bash
# Hentikan backend dahulu.
python scripts/index_qdrant.py --replace
# Jalankan ulang backend.
```

Script memakai batch default `4`; jika memori terbatas, gunakan `--batch-size 2`.

Tanpa `--replace`, koleksi lama tidak akan ditimpa. File gambar **tidak** disimpan di Qdrant. Jangan menjalankan dua proses yang membuka `APP_QDRANT_PATH` bersamaan.

Jika pencarian mengembalikan 503 atau `/v1/health` menunjukkan `degraded`, indeks mungkin belum ada, tidak cocok dengan model/preprocessing, atau model gagal dimuat. Periksa `readiness_reason` dan log startup. Script lama `build_index.py`/FAISS tidak dipakai jalur Qdrant ini.

### Migrasi dari CLIP atau Small

Vektor CLIP, DINOv2 Small, dan DINOv2 Base tidak boleh dicampur, bahkan jika dimensi kebetulan sama. Konfigurasi aktif dan contoh env sekarang menggunakan:

```dotenv
APP_MODEL_NAME=facebook/dinov2-base
APP_QDRANT_PATH=data/qdrant-base
APP_QDRANT_COLLECTION=pantes_images_base
APP_SIMILARITY_THRESHOLD=0.75
```

Hentikan backend, lalu dari folder `backend/`:

```bash
source .venv/bin/activate
python scripts/index_qdrant.py --batch-size 4
# Setelah muncul Ready, jalankan ulang backend.
```

Perintah tanpa `--replace` membuat indeks Base baru dan menolak menimpa koleksi yang sudah ada. Jika Base sudah pernah diindeks dan perlu dibangun ulang, gunakan `--replace`; ini hanya mengganti koleksi pada path aktif. Jangan menghentikan proses saat tahap penulisan koleksi. Setelah restart, `/v1/health` harus menampilkan `facebook/dinov2-base@main`, `pantes_images_base:<jumlah>`, dan `status=ok`.

Indeks Small lama di `data/qdrant/` tetap disimpan dan tidak dibuka oleh proses Base. Untuk kembali ke Small tanpa menimpa Base, isi konfigurasi berikut dan restart backend:

```dotenv
APP_MODEL_NAME=facebook/dinov2-small
APP_QDRANT_PATH=data/qdrant
APP_QDRANT_COLLECTION=pantes_images
```

Jika katalog berubah sejak indeks Small dibuat, indeks tersebut perlu diperbarui juga. Kedua folder Qdrant diabaikan oleh `.gitignore`.

### Kemiripan Visual

DINOv2 menghasilkan fitur visual dari piksel, bukan label departemen. Search memakai cosine antara fitur gambar user dan fitur aset. Pipeline single-view menghapus campuran crop fokus yang belum terbukti meningkatkan kemiripan bentuk. Satu model dan satu view dipakai saat inferensi; tidak ada classifier kategori tambahan.

Model umum ini tetap bisa memberi false positive, khususnya dengan background atau foto yang mirip. Base lebih besar daripada Small, tetapi bukan jaminan lebih akurat pada semua desain perhiasan. Threshold 0.75 adalah titik uji awal, bukan jaminan optimal. Kesamaan desain harus dievaluasi dengan foto user independen dan label pasangan desain, bukan cukup melihat skor atau keberhasilan menemukan foto katalog yang persis sama.

## Menjalankan

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

Jalankan dari `backend/` agar path relatif `gambar` dan `data/qdrant-base` benar. Di mesin development, `GET /v1/health` mengembalikan `degraded` sebelum indeks siap dan `ok` setelah model dan indeks termuat. Jika backend sudah hidup sebelum indeks dibuat atau model/konfigurasi diganti, **restart** backend.

## API

```bash
curl -F 'image=@foto.jpg' -F 'page_size=10' -F 'offset=0' http://127.0.0.1:8002/v1/search-by-image
```

Contoh respons:

```json
{
  "query_id": "a1b2c3",
  "latency_ms": 285.4,
  "model_version": "facebook/dinov2-base@main",
  "index_version": "pantes_images_base:42",
  "page_size": 10,
  "offset": 0,
  "has_more": true,
  "next_offset": 10,
  "similarity_threshold": 0.75,
  "results": [
    {"barcode_filename": "14944681", "score": 0.89},
    {"barcode_filename": "14997177", "score": 0.78}
  ]
}
```

`score` adalah cosine similarity mentah, bukan persentase kecocokan. Hasil diurutkan dari yang paling dekat. Backend hanya mengirim kandidat dengan `score >= APP_SIMILARITY_THRESHOLD`. Jika `has_more=true`, kirim foto yang sama dengan `offset=next_offset` untuk mengambil halaman berikutnya. Frontend menyediakan pilihan `10`, `20`, dan `50` per halaman. Parameter `top_k` lama masih diterima sebagai alias `page_size`, tetapi UI tidak lagi menampilkannya.

Nama jenis, `kode_dept`, dan stok hanya dibaca/dekripsi melalui endpoint detail setelah similarity selesai. Tidak ada data Mongo yang dimasukkan ke perhitungan skor atau filter hasil. Lihat [evaluasi lokal](docs/retrieval-evaluation.md) sebelum menganggap skor sebagai ukuran kesamaan bentuk.

Kirim barcode hasil similarity ke satu request batch untuk detail katalog pusat:

```bash
curl -X POST http://127.0.0.1:8002/v1/product-details \
  -H 'Content-Type: application/json' \
  -d '{"query_id":"a1b2c3","barcodes":["14991534","14997177"]}'
```

Contoh respons per barcode:

```json
{
  "query_id": "a1b2c3",
  "requested_count": 2,
  "deduplicated_count": 2,
  "results": [
    {"barcode":"14991534","status":"ok","total_items":1,"items":[{"kode_dept":"CN","nama_jenis":"Cincin","stock_on_hand":0}]},
    {"barcode":"14997177","status":"not_found","total_items":0,"items":[]}
  ]
}
```

Nama jenis diprioritaskan dari `tm_dept.nama_dept` berdasarkan `tm_barang.kode_dept`, dengan fallback `tm_barang.nama_jenis`; kedua collection berada di **DB pusat yang sama**. Semua catatan pusat untuk barcode tersebut dikembalikan sebagai `items[]` (maksimal 20 per barcode), stok tidak dijumlahkan antarbaris. `partial` berarti ada field yang belum tersedia/gagal didekripsi atau catatan terpotong. Jika koneksi pusat gagal, endpoint mengembalikan 503, tetapi hasil similarity dan gambar tetap dapat ditampilkan frontend. Hanya operasi `find` yang dilakukan, tanpa menulis ke MongoDB.

Gambar hasil dibaca dari file lokal:

```bash
curl -o 14991534.jpeg http://127.0.0.1:8002/v1/catalog-image/14991534
curl http://127.0.0.1:8002/v1/health
```

Upload maksimal 10 MB, `page_size` antara 1 dan `APP_MAX_PAGE_SIZE`, dan `offset` tidak boleh negatif. Barcode yang tidak valid ditolak; gambar yang tidak ada mengembalikan 404.

## Test dan Deployment

```bash
python -m pytest -q
npm run build --prefix ../frontend
```

Tes memakai vektor buatan, Mongo palsu, dan Qdrant embedded temporer; tidak menghubungi Mongo/Firebase produksi dan tidak mengunduh model. Untuk deployment, pakai **satu proses backend** yang menulis/membaca path Qdrant embedded. Jika butuh beberapa worker/instance atau indeks diperbarui tanpa downtime, migrasikan ke server Qdrant bersama. Pasang autentikasi/rate limit di reverse proxy sebelum API dipublikasikan.

Script `scripts/build_index.py`, `scripts/sync_firebase_catalog.py`, serta modul Firebase lama tidak dipakai oleh flow aktif dan hanya disimpan sebagai referensi.

# Evaluasi Retrieval Lokal

Tanggal: 2 Desember 2026. Tujuan: memeriksa keluhan cincin menarik bandul sebelum menerapkan perubahan baru.

## Metode dan Batasan

- Katalog lokal berisi 41 gambar. Label jenis diperoleh dari `tm_barang.kode_dept` pusat secara read-only, bukan ditebak dari nama file.
- Bandingkan CLIP ViT-B/16 dengan campuran view lama (65% crop normal + 35% crop fokus) terhadap DINOv2 Small satu view. Query dan katalog memakai crop normal tengah 86% yang sama.
- Untuk Precision@5 jenis, setiap gambar menjadi query; gambar dengan barcode yang sama dikeluarkan dari ranking. Hit dianggap tepat hanya jika `kode_dept` sama. Threshold dan filter jenis tidak diterapkan pada metrik ini.
- Ini evaluasi kategori pada katalog kecil, bukan pengukuran kesamaan desain. Belum ada label pasangan desain serupa dan belum ada set foto user independen. Jangan menyebut angka berikut sebagai akurasi produksi atau persentase kecocokan bentuk.

## Hasil Model Tanpa Filter

| Pengukuran | CLIP B/16 dua view lama | DINOv2 Small satu view |
| --- | --- | --- |
| Rata-rata Precision@5 jenis, tanpa self-match | 0.6927 | 0.7366 |
| Cosine cincin 14944681 vs bandul 14944726 | 0.9008 | 0.6103 |

Menghapus crop fokus saja pada CLIP menghasilkan Precision@5 jenis 0.6780. Jadi eksperimen ini tidak membuktikan crop fokus sebagai penyebab tunggal keluhan. Hasil menunjukkan perbedaan kemampuan fitur visual pada contoh katalog, bukan alasan untuk membatasi pencarian memakai metadata departemen.

Skor antar-model tidak langsung sebanding. Threshold lama 0.90 tidak disalin ke DINOv2; 0.75 dipakai sebagai titik awal konservatif, bukan threshold yang sudah optimal untuk semua foto.

## Verifikasi Pipeline Visual Murni

Semua 41 foto di-embed ulang ke Qdrant sementara, terpisah dari indeks aktif. Query memakai byte foto asli, tanpa memanfaatkan nama file sebagai jawaban. Threshold 0.75. Tidak ada filter kategori dan tidak ada metadata `kode_dept` di indeks uji. Label departemen hanya dipakai setelah pencarian untuk audit tabel ini, bukan memilih hasil:

| Query | Jenis query (audit) | Jumlah lolos | Lintas jenis |
| --- | --- | --- | --- |
| 14944681 | BC | 5 | 0 |
| 14944690 | BC | 7 | 0 |
| 14944726 | BB | 3 | 0 |
| 14913664 | BK | 3 | 2 |

Query di tabel ini berasal dari katalog sendiri, sehingga terutama memverifikasi konsistensi embedding dan contoh keluhan; ini bukan bukti generalisasi pada foto baru atau jaminan jenis tidak akan pernah bercampur. Pada query kalung 14913664, dua hasil lain berlabel gelang rantai masih lolos. Itu dicatat, bukan disembunyikan: beda jenis tidak otomatis berarti desain visual tidak mirip, dan jenis yang sama juga bukan bukti desain mirip. Pencarian tetap memperbolehkan semua aset bersaing berdasarkan fitur visualnya.

Unit/integration test memastikan ranking dan threshold tidak berubah ketika `kode_dept` pada payload diganti, serta memeriksa token CLS DINOv2, normalisasi vektor, dan pagination. Tahap berikutnya untuk menilai desain adalah melabeli pasangan foto user dengan desain yang diharapkan, lalu mengukur Recall@1/5 dan false positives pada set terpisah. Metadata tidak boleh dipakai untuk menyembunyikan false positive.

## Referensi Model

[DINOv2 model card resmi Meta](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) menjelaskan penggunaan feature visual untuk nearest-neighbor image retrieval. Tidak ada klaim dari sumber tersebut bahwa model ini sudah dilatih khusus atau dijamin akurat pada katalog perhiasan ini.

## Percobaan DINOv2 Base

Model `facebook/dinov2-base` sudah diunduh dan diuji dengan pipeline single-view yang sama. Embedding 768 dimensi telah dicek panjang dan normalisasinya. Indeks percobaan disimpan pada `data/qdrant-base/`, koleksi `pantes_images_base`; indeks Small di `data/qdrant/` tidak ditimpa. Backend tidak dijalankan atau direstart oleh proses pengujian.

Katalog saat uji Base berisi 42 gambar. Agar audit model dapat dibandingkan dengan eksperimen Small sebelumnya, metrik berikut dihitung pada irisan 41 barcode yang sama. Gambar query dengan barcode yang sama tetap dikeluarkan untuk Precision@5. Departemen hanya label audit, tidak masuk ke ranking atau filter.

| Pengukuran pada 41 aset yang sama | Small | Base |
| --- | --- | --- |
| Precision@5 jenis, bukan akurasi desain | 0.7366 | 0.7220 |
| Cosine cincin 14944681 vs cincin 14997182 | 0.8965 | 0.8592 |
| Cosine cincin 14944681 vs bandul 14944726 | 0.6103 | 0.5311 |

Base memisahkan pasangan cincin/bandul contoh lebih jauh dalam ruang fiturnya, tetapi audit jenis keseluruhan tidak meningkat. Ini tidak cukup untuk menyatakan Base lebih baik atau lebih buruk dalam kesamaan desain; belum tersedia label desain dan foto user independen. Jangan mengartikan perubahan cosine antar-model sebagai perubahan persentase akurasi.

Dengan threshold uji 0.75 pada 42 aset, query 14944681 menghasilkan 4 kandidat, query 14944690 menghasilkan 9 kandidat, sedangkan 14944726 dan 14913664 masing-masing hanya menghasilkan foto dirinya sendiri. Hal ini menunjukkan tradeoff precision/recall: threshold yang sama dapat membuat Base lebih ketat dan menghilangkan kandidat yang sebelumnya muncul. Nilai 0.75 dipertahankan untuk percobaan, belum ditetapkan sebagai optimum.

Konfigurasi dan instruksi kembali ke Small tersedia di [README backend](../README.md#migrasi-dari-clip-atau-small). Test loader mencakup dimensi Small dan Base, sedangkan verifikasi indeks nyata memeriksa 42 vektor Base dan pagination tanpa filter departemen.

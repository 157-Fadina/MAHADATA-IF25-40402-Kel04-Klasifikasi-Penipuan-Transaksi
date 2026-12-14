# Dokumentasi Data — Kelompok 04 (Mahadata IF25-40402)

## 1. Informasi Umum Dataset

- **Nama Dataset:** Credit Card Fraud Detection
- **Penyedia & Sumber:** ULB Machine Learning Group (Université Libre de Bruxelles), diakses melalui Kaggle (`https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`)
- **Tahun Akses:** 2026 (periode transaksi asli: September 2013 selama 48 jam)
- **Lisensi / Izin:** Open Data Commons Database License (DbCL) v1.0
- **Ukuran & Format Asli:** `284.807` baris × `31` kolom (`~150 MB`), format CSV (`creditcard.csv`)
- **Distribusi Kelas:**
  - Data mentah (`284.807` baris): `284.315` transaksi sah (`Class = 0`) dan `492` transaksi penipuan (`Class = 1`, proporsi `0,173%`).
  - Data bersih setelah deduplikasi (`283.726` baris): `283.253` transaksi sah (`Class = 0`) dan `473` transaksi penipuan (`Class = 1`, rasio `598,8 : 1`).

## 2. Cara Memperoleh Data dan Struktur Folder Lokal

Berkas data mentah berukuran besar (`creditcard.csv`) dan hasil antara (Parquet, simulasi partisi MongoDB) tidak disimpan di repositori Git dan dikecualikan melalui `.gitignore`.

1. **Uji Cepat dengan Data Sampel (Tersedia di Repositori):**
   Jalankan `bash scripts/get_data.sh` untuk menyalin `data/sample/creditcard_sample.csv` ke `data/raw/creditcard.csv`.
2. **Eksekusi Dataset Penuh:**
   Unduh `creditcard.csv` dari tautan Kaggle di atas (atau melalui `kagglehub.dataset_download("mlg-ulb/creditcardfraud")`) dan simpan ke jalur lokal `data/raw/creditcard.csv`.

## 3. Skema Kolom

### A. Kolom Dataset Mentah (`31` Kolom)

| Nama Kolom | Tipe Data (Spark) | Rentang / Nilai | Deskripsi |
|------------|-------------------|-----------------|-----------|
| `Time` | `DoubleType` | `0` – `172.792` | Selisih waktu dalam satuan detik sejak transaksi pertama dalam dataset (durasi 48 jam). |
| `V1` – `V28` | `DoubleType` | Kontinu (sekitar `±1` s.d. puluhan) | `28` fitur numerik hasil transformasi *Principal Component Analysis* (PCA) untuk menjaga kerahasiaan atribut asli. |
| `Amount` | `DoubleType` | `0,00` – `25.691,16` | Nominal transaksi kartu kredit. |
| `Class` | `IntegerType` | `0` atau `1` | Variabel target klasifikasi (`0` = transaksi normal/sah, `1` = transaksi penipuan/fraud). |

### B. Kolom Metadata Ingesti & Fitur Rekayasa Domain (`14` Kolom Tambahan)

| Nama Kolom | Tahap Pembuatan | Tipe Data | Deskripsi |
|------------|-----------------|-----------|-----------|
| `_id`, `_ingested_at`, `_batch_id`, `_source` | Ingesti | `String` / `Timestamp` | Hash SHA-256 seluruh kolom untuk deduplikasi serta metadata audit *batch* (tidak dipakai sebagai fitur model). |
| `Hour`, `HourOfDay` | Pemrosesan | `DoubleType` | Jam ke-`0..47` sejak transaksi pertama dan jam dalam siklus `0..23`. |
| `Hour_sin`, `Hour_cos` | Pemrosesan | `DoubleType` | Representasi siklik 24 jam ($\sin(2\pi \cdot \text{HourOfDay}/24)$ dan $\cos(2\pi \cdot \text{HourOfDay}/24)$). |
| `IsNightTx` | Pemrosesan | `DoubleType` | Indikator biner `1.0` jika transaksi terjadi pada pukul `00:00–05:00`, selain itu `0.0`. |
| `LogAmount` | Pemrosesan | `DoubleType` | Transformasi $\ln(1 + \text{Amount})$ untuk meredam kemiringan (*skewness*) nominal transaksi. |
| `V_top_l2` | Pemrosesan | `DoubleType` | Norma Euclidean ($L_2$) dari 4 komponen PCA paling diskriminatif (`V14`, `V10`, `V12`, `V17`). |
| `V14_x_V10`, `V14_x_V12`, `V17_x_V14` | Pemrosesan | `DoubleType` | Fitur interaksi perkalian antar-komponen PCA utama untuk menangkap pola non-linear. |

## 4. Praproses dan Pernyataan Data Sintetis

- **Validasi & Karantina:** Baris dengan nilai `NULL`/`NaN`, `Time < 0`, `Amount < 0`, atau `Class` di luar `{0, 1}` dipisahkan ke folder karantina lokal (`0` baris terkarantina pada dataset ini).
- **Deduplikasi:** Sebanyak `1.081` baris duplikat identik (`1.062` transaksi sah dan `19` transaksi penipuan) dihapus menggunakan kunci hash SHA-256 (`_id`) pada tahap ingesti untuk mencegah *data leakage* antara himpunan latih dan uji.
- **Penanganan Pencilan (*Outlier*) & Skala:** Nilai ekstrem pada `Amount` dan `V1`–`V28` dipertahankan karena merupakan sinyal transaksi nyata dan algoritma Random Forest berbasis pemisahan ambang (*threshold split*) invarian terhadap skala fitur.
- **Pemisahan Data (*Anti-Data Leakage*):** Data bersih dibagi secara terstratifikasi `80:20` (`SEED = 42`) menjadi data latih dan data uji sebelum perhitungan bobot kelas (`classWeight`) dan *tuning* ambang probabilitas.
- **Pernyataan Data Sintetis:** Dataset ini **tidak menggunakan data sintetis maupun teknik *oversampling* (seperti SMOTE)**; seluruh data yang diproses merupakan rekaman asli dari dataset sumber.

## 5. Etika dan Pelindungan Data Pribadi

- **Kandungan Data Pribadi:** Tidak ada informasi identitas pribadi (*Personally Identifiable Information*) yang dapat ditelusuri kembali ke individu tertentu.
- **Tindakan Anonimisasi:** Seluruh atribut asli nasabah, nomor kartu, dan lokasi telah dianonimisasi oleh penyedia dataset menggunakan proyeksi ortogonal PCA (`V1`–`V28`) tanpa menyertakan matriks transformasi baliknya, sehingga memenuhi prinsip pelindungan data pribadi sebagaimana diatur dalam Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi.
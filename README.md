# Penerapan Pipeline PySpark untuk Klasifikasi Penipuan Transaksi Kartu Kredit Menggunakan Algoritma Random Forest

Tugas Besar Mahadata (IF25-40402) — Program Studi Teknik Informatika, Institut Teknologi Sumatera.  
Kelompok 04 — Dosen pengampu: Meida Cahyo Untoro, S.Kom., M.Kom.

## 1. Ringkasan

Proyek ini menyelesaikan permasalahan ketidakseimbangan kelas ekstrem (`0,17%` kasus penipuan) dan tingginya alarm palsu (*False Positive*) dalam deteksi penipuan transaksi kartu kredit yang membebani investigasi manual bank. Data yang digunakan adalah dataset publik *Credit Card Fraud Detection* dari ULB Machine Learning Group (Kaggle) yang mencakup `284.807` transaksi selama 48 jam (`492` kasus penipuan dan `284.315` transaksi sah) dengan `30` fitur numerik (`Time`, `Amount`, dan komponen PCA `V1–V28`). Pendekatan yang diterapkan berupa *end-to-end batch pipeline* pada **Apache Spark (PySpark MLlib)** yang mengintegrasikan simulasi penyimpanan lokal MongoDB (prinsip CP), pemfilteran berkas metadata partisi, ekstraksi variabel waktu (`Hour` dan `HourOfDay`), penggabungan vektor fitur melalui `VectorAssembler`, skema *stratified split* `80:20` anti-*data leakage* (`SEED = 42`), serta klasifikasi menggunakan algoritma **Random Forest** berbobot kelas (`classWeight = 302,89`) yang dikalibrasi ambang batas probabilitasnya. Hasil pengujian menunjukkan capaian **ROC-AUC uji sebesar `0,9767`** (melampaui target `≥ 0,97`), sedangkan kalibrasi ambang batas dari `0,5` ke `0,8` berhasil **menekan alarm palsu (*False Positive*) sebesar `90,4%`** (turun dari `94` menjadi `9` transaksi salah blokir) dan meningkatkan **F1-Score dari `0,6036` menjadi `0,8432`** serta **Precision dari `0,4689` menjadi `0,8966`**.

## 2. Anggota dan Peran

| Nama | NIM | Peran | Akun Git |
|------|-----|-------|----------|
| Fadina Mustika Ratnaningsih | 123140157 | Data Engineer (Ingesti, penyimpanan, dan pembersihan data) | [157-Fadina](https://github.com/157-Fadina) |
| Firman H Gultom | 123140171 | Koordinator dan Etika (Manajemen proyek, tata kelola, dan privasi data) | [Firmanhg](https://github.com/Firmanhg) |
| Atika Adelia | 123140172 | Analis dan Model (Arsitektur MLlib, tuning, dan metrik evaluasi) | [Atika-Adelia](https://github.com/Atika-Adelia) |
| Najwa Syahirah Rosyan | 123140178 | Visualisasi dan Kinerja (Rancangan dasbor, pemantauan memori, dan waktu eksekusi) | [syaheera90s](https://github.com/syaheera90s) |

## 3. Arsitektur Pipeline

![Arsitektur Pipeline Deteksi Fraud](docs/arsitektur.png)

Alur pemrosesan dirancang secara *end-to-end* dengan memanfaatkan eksekusi *lazy evaluation* Apache Spark sehingga komputasi fisik di memori ditunda hingga perintah *action* pelatihan dan inferensi dijalankan:

1. **Ingesti**: Memuat dataset transaksi kartu kredit berformat CSV (`284.807` baris × `31` kolom) secara *batch* menggunakan *PySpark Batch Reader* dengan inferensi skema otomatis serta mengecualikan berkas metadata `_meta/commit_log.json` agar terhindar dari anomali baris *null*.
2. **Penyimpanan**: Menyusun lapisan penyimpanan menggunakan arsitektur simulasi lokal MongoDB berbasis prinsip *Consistency* dan *Partition Tolerance* (CP) dari Teorema CAP untuk menjaga integritas catatan transaksi finansial.
3. **Pemrosesan**: Mengolah data melalui *Spark DataFrame* dengan menurunkan fitur temporal (`Hour` dan `HourOfDay` dari kolom `Time`), mempertahankan nilai pencilan tanpa *feature scaling* karena sifat pohon keputusan yang invarian terhadap skala, lalu menggabungkan fitur menjadi vektor tunggal melalui `VectorAssembler`.
4. **Analitik dan ML**: Membagi data secara terstratifikasi `80:20` (`226.981` data latih dan `56.745` data uji) sebelum menghitung bobot kelas (`302,89`) untuk mencegah *data leakage*, melatih `RandomForestClassifier` pada PySpark MLlib, dan melakukan kalibrasi ambang batas probabilitas (`0,5` ke `0,8`).
5. **Visualisasi**: Menyajikan metrik evaluasi model, kontribusi fitur dominan (`V14`, `V10`, `V11`, `V12`, dan `V4`), simulasi penggeseran ambang probabilitas (*threshold slider*), serta daftar antrean investigasi prioritas (*Fraud Alert Queue*) pada rancangan dasbor Streamlit.

| Tahap | Teknologi | Berkas utama |
|-------|-----------|--------------|
| Ingesti | PySpark Batch Reader (`SparkSession`) & SHA-256 | `src/ingest/ingest_data.py` |
| Penyimpanan | Simulasi Lokal MongoDB (Prinsip CAP: CP) | `config/pipeline_config.yaml` |
| Pemrosesan | Spark DataFrame (38 Fitur) & `VectorAssembler` | `src/processing/preprocess.py` |
| Analitik dan ML | PySpark MLlib (`RandomForestClassifier`) | `src/modeling/train_evaluate.py` |
| Visualisasi | Dasbor Streamlit & Simulasi *Fraud Alert Queue* | `src/dashboard/app.py` |

**Tautan Dashboard Streamlit:** [Buka Dashboard Deteksi Fraud Kartu Kredit – Kelompok 04](https://mahadata-if25-40402-kel04-klasifikasi-penipuan-transaksi.streamlit.app/) *(catatan: dasbor menampilkan hasil evaluasi prediksi pada data uji yang diekspor dari pipeline, bukan aliran transaksi bank secara real-time).*

## 4. Data

- **Sumber**: *Credit Card Fraud Detection* — ULB Machine Learning Group (Université Libre de Bruxelles), diakses melalui Kaggle (`https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`), tahun akses 2026.
- **Lisensi atau izin**: Open Data Commons Database License (DbCL) v1.0 (terbuka untuk keperluan akademik dan penelitian).
- **Ukuran dan format**: `284.807` baris × `31` kolom (`284.315` transaksi sah dan `492` transaksi penipuan dengan rasio `0,17%`), ukuran berkas sekitar `150 MB` dalam format CSV (`creditcard.csv`).
- **Cara memperoleh data**: Diunduh melalui skrip `bash scripts/get_data.sh` ke direktori `data/raw/` yang diabaikan oleh `.gitignore`. Berkas data mentah berukuran besar (`~150 MB`) tidak disimpan di dalam repositori Git; repositori hanya menyertakan sampel ringkas (`500` baris) pada `data/sample/creditcard_sample.csv` untuk pengujian cepat.
- **Data pribadi**: Ya, dataset berasal dari transaksi kartu kredit riil pemegang kartu Eropa pada September 2013, tetapi seluruh identitas nasabah dan atribut sensitif telah dianonimisasi menggunakan transformasi *Principal Component Analysis* (PCA) menjadi `28` fitur numerik (`V1`–`V28`) sesuai prinsip pelindungan data pribadi (UU No. 27 Tahun 2022). Hanya kolom `Time` (selisih detik dari transaksi pertama), `Amount` (nominal transaksi), dan label biner `Class` (`0` = sah, `1` = penipuan) yang dipertahankan dalam bentuk asli.

## 5. Lingkungan dan Versi

| Komponen | Versi |
|----------|-------|
| Sistem operasi | Ubuntu 22.04 LTS (Google Colaboratory) / Windows 11 / macOS |
| Python | 3.10+ (Google Colaboratory) / 3.11+ (lokal) |
| Apache Spark | 3.5.x (`pyspark`) |
| Pustaka lain | lihat `requirements.txt` (`pyspark`, `pandas`, `numpy`, `scikit-learn`, `streamlit`, `plotly`, `matplotlib`, `seaborn`, `pyyaml`, `pytest`) |

## 6. Cara Menjalankan Ulang

```bash
# 1. Klon repositori
git clone https://github.com/157-fadina/mahadata-if25-40402-kel04-deteksi-fraud.git
cd mahadata-if25-40402-kel04-deteksi-fraud

# 2. Siapkan lingkungan
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Ambil atau siapkan data
bash scripts/get_data.sh

# 4. Jalankan pipeline
bash scripts/run_pipeline.sh

# 5. Jalankan evaluasi
bash scripts/run_eval.sh
```

* **Perkiraan waktu eksekusi**: Sekitar `15–30 detik` menggunakan data sampel (`500` baris) atau `2–4 menit` menggunakan dataset penuh (`284.807` baris) pada konfigurasi `local[*]`.
* **Keluaran yang diharapkan**: Berkas hasil prediksi uji (`results/prediksi_dashboard.csv.gz`), kontribusi fitur (`results/feature_importance_improved.csv`), metadata model (`results/model_metadata_improved.json`), tabel perbandingan metrik (`results/tabel_komparasi_baseline_vs_improved.csv`), dan tabel uji kinerja paralel (`results/benchmark_kinerja_paralel.csv`).
* **Seed acak yang dipakai**: `42` (`SEED = 42` pada pemisahan data terstratifikasi dan pelatihan `RandomForestClassifier`).

## 7. Hasil Utama

| Model atau konfigurasi | Precision | Recall | F1-Score | ROC-AUC | False Positive (FP) | Waktu (detik) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline Random Forest (Threshold `0,50`) | `0,4689` | `0,8469` | `0,6036` | `0,9767` | `94` | `[isi dari results/]` |
| Improved Random Forest (Threshold `0,80`) | `0,8966` | `0,7959` | `0,8432` | `0,9767` | `9` | `[isi dari results/]` |

Hasil lengkap, evaluasi native PySpark, dan analisis kinerja paralel (`speedup`): lihat folder `results/` serta laporan akhir pada `docs/Tubes_Mahadata_R_Kelompok04.pdf`.

## 8. Struktur Repositori

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── config/
│   └── pipeline_config.yaml   # konfigurasi jalur relatif dan parameter (tanpa kredensial)
├── data/
│   ├── README.md              # asal, lisensi, dan skema data
│   └── sample/                # contoh kecil untuk uji cepat
├── src/
│   ├── ingest/                # ingesti batch & simulasi penyimpanan CP
│   ├── processing/            # rekayasa fitur domain & stratified split
│   ├── modeling/              # pelatihan Random Forest & kalibrasi threshold
│   ├── evaluation/            # evaluasi multikelas PySpark & benchmark paralel
│   ├── dashboard/             # antarmuka dasbor interaktif Streamlit
│   └── utils.py               # utilitas konfigurasi dan SparkSession
├── notebooks/                 # eksplorasi (keluaran sel sudah dibersihkan)
├── scripts/                   # skrip menjalankan ulang
├── tests/                     # uji sederhana
├── results/                   # tabel dan gambar hasil
└── docs/                      # laporan, slide, diagram
```

## 9. Etika, Keamanan, dan Lisensi

* **Privasi dan Keamanan Data**: Dataset yang digunakan telah dianonimisasi melalui transformasi PCA (`V1–V28`) sehingga tidak memuat identitas pribadi nasabah sesuai Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi. Tidak ada kata sandi, kunci API, maupun data mentah berukuran besar yang disimpan di repositori maupun riwayat *commit*.
* **Potensi Bias dan Keterbatasan**: Ketidakseimbangan kelas ekstrem (`0,17%` kasus penipuan) membuat pola penipuan baru di luar distribusi September 2013 berpotensi terlewat (*False Negative*). Dasbor yang dikembangkan berfungsi sebagai alat bantu simulasi evaluasi berbasis *batch*, bukan pemblokiran transaksi secara *real-time*.
* **Lisensi Kode**: MIT License (lihat berkas `LICENSE`).

## 10. Pustaka dan Ucapan Terima Kasih

* **Dataset**: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, dan Gianluca Bontempi (2015), *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE Symposium Series on Computational Intelligence (SSCI) — Dataset *Credit Card Fraud Detection* (ULB Machine Learning Group, lisensi ODC DbCL v1.0).
* **Kerangka Kerja dan Pustaka**: Apache Spark (`PySpark`), `scikit-learn`, `pandas`, `numpy`, `Plotly`, dan `Streamlit`.
* **Pernyataan Penggunaan Alat Bantu AI**: Alat bantu berbasis kecerdasan artifisial digunakan untuk membantu penataan struktur dokumentasi repositori dan refaktorisasi modular kode; seluruh logika pemrosesan, parameter model, serta hasil evaluasi telah diverifikasi dan dapat dijelaskan oleh seluruh anggota Kelompok 04.

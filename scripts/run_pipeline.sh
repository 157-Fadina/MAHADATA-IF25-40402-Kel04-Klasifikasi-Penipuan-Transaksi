#!/usr/bin/env bash
set -e

echo "[1/3] Menjalankan ingesti dan simulasi penyimpanan CP..."
python src/ingest/ingest_data.py

echo "[2/3] Menjalankan rekayasa fitur dan stratified split 80:20..."
python src/processing/preprocess.py

echo "[3/3] Menjalankan pelatihan model Random Forest dan ekspor hasil..."
python src/modeling/train_evaluate.py

echo "[SELESAI] Pipeline end-to-end berhasil dijalankan."
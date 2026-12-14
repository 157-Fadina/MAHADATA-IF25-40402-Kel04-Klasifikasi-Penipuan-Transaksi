#!/usr/bin/env bash
set -e

mkdir -p data/raw results

if [ -f "data/raw/creditcard.csv" ]; then
  echo "[INFO] Dataset sudah tersedia di data/raw/creditcard.csv."
elif [ -f "data/sample/creditcard_sample.csv" ]; then
  cp data/sample/creditcard_sample.csv data/raw/creditcard.csv
  echo "[INFO] Menyalin data sampel (500 baris) ke data/raw/creditcard.csv untuk pengujian cepat."
  echo "[INFO] Untuk dataset penuh (284.807 baris), unduh dari Kaggle sesuai petunjuk di data/README.md."
else
  echo "[ERROR] Tidak ditemukan data/raw/creditcard.csv maupun data/sample/creditcard_sample.csv."
  exit 1
fi
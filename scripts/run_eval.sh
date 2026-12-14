#!/usr/bin/env bash
set -e

echo "[INFO] Menjalankan evaluasi PySpark dan benchmark kinerja paralel (local[1], local[2], local[4])..."
python src/evaluation/evaluate.py

echo "[SELESAI] Tabel evaluasi dan benchmark tersimpan di folder results/."
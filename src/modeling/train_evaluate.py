import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.ingest.ingest_data import FEATURE_COLS
from src.processing.preprocess import (
    BASELINE_FEATURES,
    ENGINEERED_FEATURES,
    IMPROVED_FEATURES,
    LABEL,
)
from src.utils import create_spark_session, get_project_root, load_config


RF_PARAM_CANDIDATES = [
    {"name": "RF_T60_D8_Leaf3", "numTrees": 60, "maxDepth": 8,
     "minInstancesPerNode": 3, "featureSubsetStrategy": "sqrt", "maxBins": 32},
    {"name": "RF_T100_D8_Leaf2", "numTrees": 100, "maxDepth": 8,
     "minInstancesPerNode": 2, "featureSubsetStrategy": "sqrt", "maxBins": 32},
    {"name": "RF_T100_D10_Leaf3", "numTrees": 100, "maxDepth": 10,
     "minInstancesPerNode": 3, "featureSubsetStrategy": "sqrt", "maxBins": 32},
    {"name": "RF_T100_D10_Leaf5", "numTrees": 100, "maxDepth": 10,
     "minInstancesPerNode": 5, "featureSubsetStrategy": "log2", "maxBins": 32},
    {"name": "RF_T120_D12_Leaf4", "numTrees": 120, "maxDepth": 12,
     "minInstancesPerNode": 4, "featureSubsetStrategy": "sqrt", "maxBins": 32},
    {"name": "RF_T150_D12_Leaf5", "numTrees": 150, "maxDepth": 12,
     "minInstancesPerNode": 5, "featureSubsetStrategy": "sqrt", "maxBins": 32},
]


def compute_class_weights(df_train: DataFrame, scale_factor: float = 1.0) -> tuple[DataFrame, dict]:
    counts = {int(r[LABEL]): r["count"] for r in df_train.groupBy(LABEL).count().collect()}
    n_total = sum(counts.values())
    w0 = n_total / (2.0 * max(counts.get(0, 1), 1))
    w1 = scale_factor * (n_total / (2.0 * max(counts.get(1, 1), 1)))
    df_weighted = df_train.withColumn(
        "classWeight",
        F.when(F.col(LABEL) == 1, F.lit(float(w1))).otherwise(F.lit(float(w0))),
    )
    return df_weighted, {0: float(w0), 1: float(w1)}


def compute_threshold_metrics(y_true: np.ndarray, p_fraud: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (p_fraud >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    beta2 = 1.5 ** 2
    f15 = ((1 + beta2) * precision * recall / (beta2 * precision + recall)) if (beta2 * precision + recall) > 0 else 0.0

    return {
        "Threshold": round(float(threshold), 4),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "F1.5": float(f15),
    }


def evaluate_spark_predictions(pred_df: DataFrame, threshold: float = 0.5) -> tuple[dict, pd.DataFrame]:
    ev_roc = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    ev_pr = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderPR")

    roc_auc = float(ev_roc.evaluate(pred_df))
    pr_auc = float(ev_pr.evaluate(pred_df))

    keep_cols = [c for c in ["row_id", "Amount", "HourOfDay", *FEATURE_COLS, LABEL] if c in pred_df.columns]
    pdf = pred_df.select(*keep_cols, vector_to_array("probability")[1].alias("p_fraud")).toPandas()

    metrics = compute_threshold_metrics(pdf[LABEL].to_numpy(), pdf["p_fraud"].to_numpy(), threshold=threshold)
    metrics["ROC-AUC"] = roc_auc
    metrics["PR-AUC"] = pr_auc
    return metrics, pdf


def run_stratified_cv(df_folded: DataFrame, feature_cols: list[str], rf_params: dict,
                      weight_scale: float = 1.0, n_folds: int = 5, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    ev_roc = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    ev_pr = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderPR")

    fold_roc, fold_pr = [], []
    oof_parts = []

    for k in range(n_folds):
        tr_k = df_folded.filter(F.col("fold") != k)
        va_k = df_folded.filter(F.col("fold") == k)

        if va_k.filter(F.col(LABEL) == 1).count() == 0 or tr_k.filter(F.col(LABEL) == 1).count() == 0:
            continue

        tr_k_w, _ = compute_class_weights(tr_k, scale_factor=weight_scale)
        pipe = Pipeline(stages=[
            VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="error"),
            RandomForestClassifier(
                labelCol=LABEL,
                featuresCol="features",
                weightCol="classWeight",
                seed=seed + k,
                **rf_params,
            ),
        ])
        model_k = pipe.fit(tr_k_w)
        pred_va = model_k.transform(va_k)

        fold_roc.append(float(ev_roc.evaluate(pred_va)))
        fold_pr.append(float(ev_pr.evaluate(pred_va)))

        oof_parts.append(
            pred_va.select("row_id", "fold", LABEL, vector_to_array("probability")[1].alias("p_fraud")).toPandas()
        )

    oof_df = pd.concat(oof_parts, ignore_index=True)
    m_oof = compute_threshold_metrics(oof_df[LABEL].to_numpy(), oof_df["p_fraud"].to_numpy(), threshold=0.5)
    summary = {
        "CV_PR_AUC_mean": float(np.mean(fold_pr)),
        "CV_PR_AUC_std": float(np.std(fold_pr)),
        "CV_ROC_AUC_mean": float(np.mean(fold_roc)),
        "OOF_F1@0.5": m_oof["F1"],
    }
    return summary, oof_df


def run_training_and_export(quick_mode: bool = False) -> None:
    root = get_project_root()
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    n_folds = int(cfg["model"]["n_folds"])

    processed_dir = root / cfg["paths"]["processed_dir"]
    models_dir = root / cfg["paths"]["models_dir"]
    results_dir = root / cfg["paths"]["results_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session(
        app_name=f"{cfg['spark']['app_name']}-Modeling",
        master=cfg["spark"]["master"],
        driver_memory=cfg["spark"]["driver_memory"],
        shuffle_partitions=cfg["spark"]["shuffle_partitions"],
    )

    try:
        train_folded = spark.read.parquet(str(processed_dir / "train_folded.parquet")).persist()
        test_df = spark.read.parquet(str(processed_dir / "test.parquet")).persist()
        train_count = train_folded.count()

        is_sample = quick_mode or (train_count < 5000)

        t0 = time.perf_counter()
        train_base_w, _ = compute_class_weights(train_folded, scale_factor=1.0)
        base_pipe = Pipeline(stages=[
            VectorAssembler(inputCols=BASELINE_FEATURES, outputCol="features", handleInvalid="error"),
            RandomForestClassifier(
                labelCol=LABEL,
                featuresCol="features",
                weightCol="classWeight",
                seed=seed,
                **cfg["model"]["baseline_rf"],
            ),
        ])
        baseline_model = base_pipe.fit(train_base_w)
        pred_test_base = baseline_model.transform(test_df)
        metrik_base, _ = evaluate_spark_predictions(pred_test_base, threshold=0.50)
        metrik_base["Waktu_detik"] = round(time.perf_counter() - t0, 2)

        weight_candidates = [0.20, 0.50] if is_sample else cfg["model"]["weight_scale_candidates"]
        rf_candidates = RF_PARAM_CANDIDATES[:2] if is_sample else RF_PARAM_CANDIDATES

        best_alpha = weight_candidates[0]
        best_pr_stage1 = -1.0
        for alpha in weight_candidates:
            res_s1, _ = run_stratified_cv(
                train_folded, IMPROVED_FEATURES,
                rf_params={"numTrees": 60, "maxDepth": 8, "minInstancesPerNode": 3,
                           "featureSubsetStrategy": "sqrt", "maxBins": 32},
                weight_scale=alpha, n_folds=n_folds, seed=seed,
            )
            if res_s1["CV_PR_AUC_mean"] > best_pr_stage1:
                best_pr_stage1 = res_s1["CV_PR_AUC_mean"]
                best_alpha = float(alpha)

        best_cfg = rf_candidates[0]
        best_pr_stage2 = -1.0
        oof_best_df = None
        for candidate in rf_candidates:
            params_clean = {k: v for k, v in candidate.items() if k != "name"}
            res_s2, oof_df = run_stratified_cv(
                train_folded, IMPROVED_FEATURES,
                rf_params=params_clean, weight_scale=best_alpha,
                n_folds=n_folds, seed=seed,
            )
            if res_s2["CV_PR_AUC_mean"] > best_pr_stage2:
                best_pr_stage2 = res_s2["CV_PR_AUC_mean"]
                best_cfg = candidate
                oof_best_df = oof_df

        best_rf_params = {k: v for k, v in best_cfg.items() if k != "name"}

        thresholds = np.round(np.arange(0.15, 0.96, 0.025), 3)
        rows_thresh = [
            compute_threshold_metrics(oof_best_df[LABEL].to_numpy(), oof_best_df["p_fraud"].to_numpy(), threshold=t)
            for t in thresholds
        ]
        df_thresh = pd.DataFrame(rows_thresh)
        df_thresh.to_csv(results_dir / "optimasi_ambang_oof.csv", index=False)

        best_threshold_f1 = float(df_thresh.loc[int(df_thresh["F1"].idxmax()), "Threshold"])
        best_threshold_f15 = float(df_thresh.loc[int(df_thresh["F1.5"].idxmax()), "Threshold"])
        final_threshold = best_threshold_f1 if best_threshold_f1 > 0.5 else float(cfg["model"]["fallback_calibrated_threshold"])

        t1 = time.perf_counter()
        train_final_w, final_weights = compute_class_weights(train_folded, scale_factor=best_alpha)
        final_pipe = Pipeline(stages=[
            VectorAssembler(inputCols=IMPROVED_FEATURES, outputCol="features", handleInvalid="error"),
            RandomForestClassifier(
                labelCol=LABEL,
                featuresCol="features",
                weightCol="classWeight",
                seed=seed,
                **best_rf_params,
            ),
        ])
        final_model = final_pipe.fit(train_final_w)
        pred_test_imp = final_model.transform(test_df).persist()
        metrik_imp, pdf_test_imp = evaluate_spark_predictions(pred_test_imp, threshold=final_threshold)
        metrik_imp["Waktu_detik"] = round(time.perf_counter() - t1, 2)

        final_model.write().overwrite().save(str(models_dir / "rf_improved_pipeline_model"))

        pdf_test_imp.to_csv(results_dir / "prediksi_dashboard.csv.gz", index=False, compression="gzip")

        rf_stage = final_model.stages[-1]
        fi_df = (
            pd.DataFrame({
                "Fitur": IMPROVED_FEATURES,
                "Importance": rf_stage.featureImportances.toArray(),
                "Kategori": ["Rekayasa Baru" if f in ENGINEERED_FEATURES else "Fitur Awal" for f in IMPROVED_FEATURES],
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        fi_df.to_csv(results_dir / "feature_importance_improved.csv", index=False)

        metadata = {
            "seed": seed,
            "best_weight_scale_alpha": best_alpha,
            "calibrated_class_weights": final_weights,
            "best_rf_params": best_rf_params,
            "optimal_threshold_f1": final_threshold,
            "optimal_threshold_f15": best_threshold_f15,
            "features": IMPROVED_FEATURES,
            "test_metrics_final": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrik_imp.items()},
        }
        with open(results_dir / "model_metadata_improved.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        tabel_komparasi = pd.DataFrame([
            {"Model": "Baseline RF (Threshold 0.50)", **metrik_base},
            {"Model": f"Improved RF Final (Threshold {final_threshold:.3f})", **metrik_imp},
        ])
        tabel_komparasi.to_csv(results_dir / "tabel_komparasi_baseline_vs_improved.csv", index=False)

        print(f"[MODELING] Selesai | Threshold optimal: {final_threshold:.3f}")
        print(f"[MODELING] ROC-AUC Uji: {metrik_imp['ROC-AUC']:.4f} | F1: {metrik_imp['F1']:.4f} | FP: {metrik_imp['FP']}")

        pred_test_imp.unpersist()
        train_folded.unpersist()
        test_df.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pelatihan dan evaluasi model deteksi fraud Kelompok 04.")
    parser.add_argument("--quick", action="store_true", help="Gunakan grid CV ringkas untuk pengujian cepat.")
    args = parser.parse_args()
    run_training_and_export(quick_mode=args.quick)
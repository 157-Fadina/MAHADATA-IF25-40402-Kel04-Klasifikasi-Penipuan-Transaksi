import json
from pathlib import Path
import sys
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.modeling.train_evaluate import compute_class_weights
from src.processing.preprocess import IMPROVED_FEATURES, LABEL
from src.utils import create_spark_session, get_project_root, load_config


def run_parallel_benchmark() -> None:
    root = get_project_root()
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    processed_dir = root / cfg["paths"]["processed_dir"]
    results_dir = root / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    meta_path = results_dir / "model_metadata_improved.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        rf_params = meta["best_rf_params"]
        alpha = float(meta["best_weight_scale_alpha"])
        threshold = float(meta["optimal_threshold_f1"])
    else:
        rf_params = {"numTrees": 60, "maxDepth": 8, "minInstancesPerNode": 3,
                     "featureSubsetStrategy": "sqrt", "maxBins": 32}
        alpha = 0.20
        threshold = 0.80

    core_configs = [
        ("Konfigurasi 1 (Sekuensial / 1 Core)", "local[1]", 1),
        ("Konfigurasi 2 (Paralel / 2 Core)", "local[2]", 2),
        ("Konfigurasi 3 (Paralel / 4 Core)", "local[4]", 4),
    ]

    benchmark_rows = []
    baseline_time = None

    for label_cfg, master_str, num_cores in core_configs:
        spark = create_spark_session(
            app_name=f"Benchmark-{num_cores}Core",
            master=master_str,
            driver_memory=cfg["spark"]["driver_memory"],
            shuffle_partitions=str(max(num_cores * 2, 2)),
        )
        try:
            train_df = spark.read.parquet(str(processed_dir / "train_folded.parquet")).cache()
            test_df = spark.read.parquet(str(processed_dir / "test.parquet")).cache()
            _ = train_df.count()
            _ = test_df.count()

            train_w, _ = compute_class_weights(train_df, scale_factor=alpha)
            pipe = Pipeline(stages=[
                VectorAssembler(inputCols=IMPROVED_FEATURES, outputCol="features", handleInvalid="error"),
                RandomForestClassifier(
                    labelCol=LABEL,
                    featuresCol="features",
                    weightCol="classWeight",
                    seed=seed,
                    **rf_params,
                ),
            ])

            t0 = time.perf_counter()
            model = pipe.fit(train_w)
            train_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            preds = model.transform(test_df)
            _ = preds.select("prediction").count()
            infer_sec = time.perf_counter() - t1

            total_sec = train_sec + infer_sec
            if baseline_time is None:
                baseline_time = total_sec
            speedup = baseline_time / max(total_sec, 1e-6)
            efficiency = speedup / num_cores

            if num_cores == 4:
                ev_roc = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderROC")
                roc_auc = float(ev_roc.evaluate(preds))

                eval_df = preds.withColumn("label_double", F.col(LABEL).cast("double")).withColumn(
                    "custom_pred", F.when(vector_to_array("probability")[1] >= threshold, 1.0).otherwise(0.0)
                )
                mc_eval = MulticlassClassificationEvaluator(labelCol="label_double", predictionCol="custom_pred")
                prec_1 = mc_eval.evaluate(eval_df, {mc_eval.metricName: "precisionByLabel", mc_eval.metricLabel: 1.0})
                rec_1 = mc_eval.evaluate(eval_df, {mc_eval.metricName: "recallByLabel", mc_eval.metricLabel: 1.0})
                f1_1 = mc_eval.evaluate(eval_df, {mc_eval.metricName: "fMeasureByLabel", mc_eval.metricLabel: 1.0})

                pd.DataFrame([{
                    "Threshold": threshold,
                    "ROC-AUC": round(roc_auc, 4),
                    "Precision_Fraud": round(prec_1, 4),
                    "Recall_Fraud": round(rec_1, 4),
                    "F1_Fraud": round(f1_1, 4),
                }]).to_csv(results_dir / "evaluasi_native_pyspark.csv", index=False)

            benchmark_rows.append({
                "Konfigurasi": label_cfg,
                "Master": master_str,
                "Jumlah Core": num_cores,
                "Waktu Latih (detik)": round(train_sec, 2),
                "Waktu Inferensi (detik)": round(infer_sec, 2),
                "Total Waktu (detik)": round(total_sec, 2),
                "Speedup": round(speedup, 2),
                "Efisiensi (%)": round(efficiency * 100, 1),
            })

            train_df.unpersist()
            test_df.unpersist()
        finally:
            spark.stop()

    df_bench = pd.DataFrame(benchmark_rows)
    df_bench.to_csv(results_dir / "benchmark_kinerja_paralel.csv", index=False)
    print("[EVAL] Hasil Benchmark Kinerja Paralel:")
    print(df_bench.to_string(index=False))


if __name__ == "__main__":
    run_parallel_benchmark()
import json
import math
from pathlib import Path
import sys

from pyspark.sql import DataFrame, Window, functions as F

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.ingest.ingest_data import FEATURE_COLS, compute_dir_checksum
from src.utils import create_spark_session, get_project_root, load_config


LABEL = "Class"
RAW_COLS = ["Time"] + FEATURE_COLS + ["Amount", LABEL]
BASELINE_FEATURES = FEATURE_COLS + ["Amount", "Hour", "HourOfDay"]
ENGINEERED_FEATURES = [
    "LogAmount",
    "Hour_sin",
    "Hour_cos",
    "IsNightTx",
    "V_top_l2",
    "V14_x_V10",
    "V14_x_V12",
    "V17_x_V14",
]
IMPROVED_FEATURES = BASELINE_FEATURES + ENGINEERED_FEATURES


def add_domain_features(df: DataFrame) -> DataFrame:
    return (
        df
        .withColumn("Hour", F.floor(F.col("Time") / 3600.0).cast("double"))
        .withColumn("HourOfDay", (F.floor(F.col("Time") / 3600.0) % 24).cast("double"))
        .withColumn("Hour_sin", F.sin(F.lit(2.0 * math.pi) * F.col("HourOfDay") / F.lit(24.0)))
        .withColumn("Hour_cos", F.cos(F.lit(2.0 * math.pi) * F.col("HourOfDay") / F.lit(24.0)))
        .withColumn(
            "IsNightTx",
            F.when((F.col("HourOfDay") >= 0) & (F.col("HourOfDay") <= 5), 1.0).otherwise(0.0),
        )
        .withColumn("LogAmount", F.log1p(F.col("Amount")))
        .withColumn(
            "V_top_l2",
            F.sqrt(
                F.pow(F.col("V14"), 2)
                + F.pow(F.col("V10"), 2)
                + F.pow(F.col("V12"), 2)
                + F.pow(F.col("V17"), 2)
            ),
        )
        .withColumn("V14_x_V10", F.col("V14") * F.col("V10"))
        .withColumn("V14_x_V12", F.col("V14") * F.col("V12"))
        .withColumn("V17_x_V14", F.col("V17") * F.col("V14"))
    )


def run_preprocessing() -> None:
    root = get_project_root()
    cfg = load_config()

    seed = int(cfg["project"]["random_seed"])
    train_frac = float(cfg["model"]["train_ratio"])
    n_folds = int(cfg["model"]["n_folds"])

    mdb_dir = root / cfg["paths"]["mongodb_sim_dir"]
    processed_dir = root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    commit_log_path = mdb_dir / "_meta" / "commit_log.json"
    if not commit_log_path.exists():
        raise FileNotFoundError("commit_log.json tidak ditemukan. Jalankan src/ingest/ingest_data.py terlebih dahulu.")

    with open(commit_log_path, "r", encoding="utf-8") as f:
        last_commit = json.load(f)[-1]

    read_node = last_commit["nodes"][0]
    col_path = mdb_dir / read_node / cfg["mongodb_sim"]["db_name"] / cfg["mongodb_sim"]["collection_name"]

    if compute_dir_checksum(col_path) != last_commit["checksums"]:
        raise ValueError(f"Checksum node {read_node} tidak cocok dengan commit_log.json.")

    spark = create_spark_session(
        app_name=f"{cfg['spark']['app_name']}-Preprocess",
        master=cfg["spark"]["master"],
        driver_memory=cfg["spark"]["driver_memory"],
        shuffle_partitions=cfg["spark"]["shuffle_partitions"],
    )

    try:
        part_files = [str(p) for p in sorted(col_path.glob("part-*.json"))]
        df_raw = spark.read.json(part_files)

        df_clean = (
            df_raw.select(
                [F.col(c).cast("double").alias(c) for c in RAW_COLS if c != LABEL]
                + [F.col(LABEL).cast("int").alias(LABEL)]
            )
            .dropna(subset=RAW_COLS)
            .dropDuplicates()
        )

        df_feat = add_domain_features(df_clean)
        df_feat = df_feat.withColumn("row_id", F.monotonically_increasing_id()).persist()
        total_rows = df_feat.count()

        train_df = df_feat.sampleBy(LABEL, fractions={0: train_frac, 1: train_frac}, seed=seed).persist()
        test_df = df_feat.join(train_df.select("row_id"), on="row_id", how="left_anti").persist()

        train_count = train_df.count()
        test_count = test_df.count()
        overlap = train_df.join(test_df.select("row_id"), on="row_id", how="inner").count()
        assert overlap == 0, "Terdeteksi kebocoran baris antara data latih dan data uji!"

        w_strat = Window.partitionBy(LABEL).orderBy(F.rand(seed=seed))
        train_folded = (
            train_df
            .withColumn("_rn", F.row_number().over(w_strat) - 1)
            .withColumn("fold", (F.col("_rn") % n_folds).cast("int"))
            .drop("_rn")
        )

        train_out = processed_dir / "train_folded.parquet"
        test_out = processed_dir / "test.parquet"
        train_folded.write.mode("overwrite").parquet(str(train_out))
        test_df.write.mode("overwrite").parquet(str(test_out))

        print(f"[PREPROCESS] Total bersih : {total_rows:,} | Fitur: {len(IMPROVED_FEATURES)}")
        print(f"[PREPROCESS] Data Latih   : {train_count:,} ({n_folds}-fold stratified)")
        print(f"[PREPROCESS] Data Uji     : {test_count:,} (0 overlap)")

        df_feat.unpersist()
        train_df.unpersist()
        test_df.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    run_preprocessing()
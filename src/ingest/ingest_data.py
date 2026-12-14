from datetime import datetime
from functools import reduce
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

from pyspark.sql import functions as F, types as T

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils import create_spark_session, get_project_root, load_config


FEATURE_COLS = [f"V{i}" for i in range(1, 29)]


def get_raw_schema() -> T.StructType:
    return T.StructType(
        [T.StructField("Time", T.DoubleType())]
        + [T.StructField(c, T.DoubleType()) for c in FEATURE_COLS]
        + [
            T.StructField("Amount", T.DoubleType()),
            T.StructField("Class", T.IntegerType()),
        ]
    )


def compute_dir_checksum(folder_path: Path) -> dict:
    checksums = {}
    if not folder_path.exists():
        return checksums
    for name in sorted(os.listdir(folder_path)):
        if name.startswith("part-") and name.endswith(".json"):
            hasher = hashlib.sha256()
            with open(folder_path / name, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    hasher.update(chunk)
            checksums[name] = hasher.hexdigest()
    return checksums


def run_ingestion() -> None:
    root = get_project_root()
    cfg = load_config()

    raw_csv = root / cfg["paths"]["raw_data"]
    if not raw_csv.exists():
        raise FileNotFoundError(
            f"Berkas dataset tidak ditemukan di {raw_csv}. Jalankan 'bash scripts/get_data.sh' terlebih dahulu."
        )

    mdb_dir = root / cfg["paths"]["mongodb_sim_dir"]
    quar_dir = root / cfg["paths"]["quarantine_dir"]
    commit_log_path = mdb_dir / "_meta" / "commit_log.json"

    db_name = cfg["mongodb_sim"]["db_name"]
    col_name = cfg["mongodb_sim"]["collection_name"]
    nodes = cfg["mongodb_sim"]["nodes"]
    majority = len(nodes) // 2 + 1
    source_tag = cfg["mongodb_sim"]["source_tag"]

    batch_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    staging_dir = root / cfg["paths"]["processed_dir"] / "_staging" / batch_id

    for folder in (mdb_dir, quar_dir, staging_dir.parent):
        folder.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session(
        app_name=f"{cfg['spark']['app_name']}-Ingest",
        master=cfg["spark"]["master"],
        driver_memory=cfg["spark"]["driver_memory"],
        shuffle_partitions=cfg["spark"]["shuffle_partitions"],
    )

    try:
        df_raw = spark.read.csv(str(raw_csv), header=True, schema=get_raw_schema()).cache()
        raw_count = df_raw.count()

        is_valid = F.coalesce(
            reduce(lambda a, b: a & b, [F.col(c).isNotNull() for c in FEATURE_COLS])
            & F.col("Time").isNotNull() & (F.col("Time") >= 0)
            & F.col("Amount").isNotNull() & (F.col("Amount") >= 0)
            & F.col("Class").isin(0, 1),
            F.lit(False),
        )

        df_ok = df_raw.filter(is_valid)
        df_bad = df_raw.filter(~is_valid)
        bad_count = df_bad.count()

        if bad_count > 0:
            df_bad.write.mode("overwrite").json(str(quar_dir / batch_id))

        ok_count = raw_count - bad_count
        df_doc = (
            df_ok
            .withColumn("_id", F.sha2(F.concat_ws("|", *[F.col(c).cast("string") for c in df_ok.columns]), 256))
            .dropDuplicates(["_id"])
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_batch_id", F.lit(batch_id))
            .withColumn("_source", F.lit(source_tag))
        )

        df_doc.coalesce(4).write.mode("overwrite").json(str(staging_dir))
        staged_rows = spark.read.json(str(staging_dir)).count()

        print(f"[INGEST] Batch ID           : {batch_id}")
        print(f"[INGEST] Baris mentah       : {raw_count:,}")
        print(f"[INGEST] Ditolak/Quarantine : {bad_count:,}")
        print(f"[INGEST] Duplikat dibuang   : {ok_count - staged_rows:,}")
        print(f"[INGEST] Dokumen bersih     : {staged_rows:,}")

        expected_ck = compute_dir_checksum(staging_dir)
        assert expected_ck, "Staging kosong: tidak ada part-file JSON yang dihasilkan."

        committed_nodes = []
        for node in nodes:
            target = mdb_dir / node / db_name / col_name
            if target.exists():
                shutil.rmtree(target)
            try:
                shutil.copytree(staging_dir, target, ignore=shutil.ignore_patterns(".*.crc"))
                if compute_dir_checksum(target) != expected_ck:
                    raise ValueError("Checksum partisi tidak cocok dengan staging.")
                committed_nodes.append(node)
            except Exception as exc:
                shutil.rmtree(target, ignore_errors=True)
                print(f"[INGEST][WARN] Node {node} gagal replikasi: {exc}")

        if len(committed_nodes) < majority:
            for node in committed_nodes:
                shutil.rmtree(mdb_dir / node / db_name / col_name, ignore_errors=True)
            raise RuntimeError(
                f"Kuorum mayoritas tidak tercapai ({len(committed_nodes)}/{len(nodes)}): write ditolak."
            )

        commit_log_path.parent.mkdir(parents=True, exist_ok=True)
        entries = []
        if commit_log_path.exists():
            with open(commit_log_path, "r", encoding="utf-8") as f:
                entries = json.load(f)

        entries.append({
            "batch": batch_id,
            "rows": staged_rows,
            "nodes": committed_nodes,
            "source": source_tag,
            "ts": datetime.now().isoformat(timespec="seconds"),
            "checksums": expected_ck,
        })
        tmp_log = commit_log_path.with_suffix(".json.tmp")
        with open(tmp_log, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)
        os.replace(tmp_log, commit_log_path)

        shutil.rmtree(staging_dir, ignore_errors=True)
        df_raw.unpersist()
        print(f"[INGEST] COMMIT sukses pada {len(committed_nodes)}/{len(nodes)} node.")
    finally:
        spark.stop()


if __name__ == "__main__":
    run_ingestion()
from pathlib import Path
import yaml
from pyspark.sql import SparkSession


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(config_rel_path: str = "config/pipeline_config.yaml") -> dict:
    config_path = get_project_root() / config_rel_path
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def create_spark_session(app_name: str, master: str = "local[*]",
                         driver_memory: str = "4g",
                         shuffle_partitions: str = "8") -> SparkSession:
    spark = (
        SparkSession.builder
        .master(master)
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
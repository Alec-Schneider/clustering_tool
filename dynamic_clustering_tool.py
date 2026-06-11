"""
Dynamic clustering tool for Databricks + Spark.

Features:
- Reads a source Spark table from config.
- Supports optional user-provided feature list.
- Can preview table and allow runtime manual feature selection.
- Handles numeric + non-numeric features.
- Saves clustered output to a configured Unity Catalog location.
- Produces cluster evaluation tables.
- Produces nearest-neighbor comparisons for input IDs.

Run (Databricks notebook):
    from dynamic_clustering_tool import run_from_config
    run_from_config("/dbfs/FileStore/configs/clustering_config.json")

Run (python):
    python dynamic_clustering_tool.py --config /dbfs/FileStore/configs/clustering_config.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import (
    BucketedRandomProjectionLSH,
    Imputer,
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window


@dataclass
class ClusteringConfig:
    source_table: str
    n_clusters: int
    output_catalog: str
    output_schema: str
    output_table: str = "clustered_output"
    id_column: Optional[str] = None
    features: Optional[List[str]] = None
    preview_rows: int = 20
    enable_preview: bool = True
    allow_runtime_feature_selection: bool = False
    runtime_feature_selection_mode: str = "input"  # input | widget
    seed: int = 42
    max_iter: int = 50

    # Evaluation / explainability
    enable_evaluations: bool = True
    top_categories_per_feature: int = 3

    # Nearest neighbors
    enable_neighbors: bool = True
    neighbors_k: int = 5
    neighbors_sample_size: int = 200
    neighbors_bucket_length: float = 2.0


# -----------------------------
# Config loading
# -----------------------------

def _load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required for YAML config files. Install with `%pip install pyyaml` "
            "or use a JSON config."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(config_path: str) -> ClusteringConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    ext = path.suffix.lower()
    if ext == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    elif ext in {".yaml", ".yml"}:
        payload = _load_yaml(path)
    else:
        raise ValueError("Config file must be .json, .yaml, or .yml")

    return ClusteringConfig(**payload)


# -----------------------------
# Feature logic
# -----------------------------

NUMERIC_TYPES = (
    T.ByteType,
    T.ShortType,
    T.IntegerType,
    T.LongType,
    T.FloatType,
    T.DoubleType,
    T.DecimalType,
)


def _is_numeric(dtype: T.DataType) -> bool:
    return isinstance(dtype, NUMERIC_TYPES)


def split_feature_types(df: DataFrame, features: List[str]) -> Tuple[List[str], List[str]]:
    schema_map = {f.name: f.dataType for f in df.schema.fields}

    missing = [c for c in features if c not in schema_map]
    if missing:
        raise ValueError(f"Feature columns not found in source table: {missing}")

    numeric = [c for c in features if _is_numeric(schema_map[c])]
    categorical = [c for c in features if not _is_numeric(schema_map[c])]
    return numeric, categorical


def infer_default_features(df: DataFrame, id_column: Optional[str]) -> List[str]:
    excluded = {id_column} if id_column else set()
    return [c for c in df.columns if c not in excluded]


def preview_table(df: DataFrame, rows: int = 20) -> None:
    print("\n=== Table Preview ===")
    df.show(rows, truncate=False)

    print("\n=== Columns ===")
    for i, field in enumerate(df.schema.fields, 1):
        print(f"{i:>3}. {field.name:<35} {field.dataType.simpleString()}")


def select_features_interactively(df: DataFrame, suggested: List[str], mode: str = "input") -> List[str]:
    print("\nSuggested features:")
    print(", ".join(suggested))

    mode = (mode or "input").lower()

    if mode == "widget":
        # Databricks notebook flow
        try:
            # dbutils is available in Databricks notebooks
            dbutils.widgets.remove("cluster_features")
        except Exception:
            pass

        try:
            dbutils.widgets.text("cluster_features", ",".join(suggested), "Clustering features (comma-separated)")
            user_input = dbutils.widgets.get("cluster_features").strip()
        except NameError:
            raise RuntimeError(
                "runtime_feature_selection_mode='widget' requested, but dbutils is not available. "
                "Use mode='input' outside Databricks notebooks."
            )
    else:
        user_input = input(
            "\nEnter comma-separated feature columns to use for clustering\n"
            "(or press Enter to use suggested features): "
        ).strip()

    if not user_input:
        return suggested

    selected = [c.strip() for c in user_input.split(",") if c.strip()]
    invalid = [c for c in selected if c not in df.columns]
    if invalid:
        raise ValueError(f"Invalid selected columns: {invalid}")

    return selected


# -----------------------------
# Pipeline build
# -----------------------------

def build_pipeline(numeric_cols: List[str], categorical_cols: List[str], k: int, seed: int, max_iter: int) -> Pipeline:
    stages = []

    # Numeric preprocessing
    numeric_assembled_col = None
    if numeric_cols:
        imputed_numeric = [f"{c}__imputed" for c in numeric_cols]
        imputer = Imputer(inputCols=numeric_cols, outputCols=imputed_numeric)
        stages.append(imputer)
        numeric_assembled_col = "__numeric_vec"
        stages.append(
            VectorAssembler(
                inputCols=imputed_numeric,
                outputCol=numeric_assembled_col,
                handleInvalid="keep",
            )
        )

    # Categorical preprocessing
    cat_feature_cols: List[str] = []
    for c in categorical_cols:
        idx_col = f"{c}__idx"
        ohe_col = f"{c}__ohe"
        stages.append(StringIndexer(inputCol=c, outputCol=idx_col, handleInvalid="keep"))
        stages.append(OneHotEncoder(inputCols=[idx_col], outputCols=[ohe_col], handleInvalid="keep"))
        cat_feature_cols.append(ohe_col)

    assembled_inputs = []
    if numeric_assembled_col:
        assembled_inputs.append(numeric_assembled_col)
    assembled_inputs.extend(cat_feature_cols)

    if not assembled_inputs:
        raise ValueError("No usable features available after preprocessing.")

    assembled_col = "features_raw"
    stages.append(VectorAssembler(inputCols=assembled_inputs, outputCol=assembled_col, handleInvalid="keep"))

    scaled_col = "features"
    stages.append(StandardScaler(inputCol=assembled_col, outputCol=scaled_col, withMean=False, withStd=True))

    kmeans = KMeans(
        featuresCol=scaled_col,
        predictionCol="cluster_id",
        k=k,
        seed=seed,
        maxIter=max_iter,
    )
    stages.append(kmeans)

    return Pipeline(stages=stages)


# -----------------------------
# Evaluation helpers
# -----------------------------

def _fqn(cfg: ClusteringConfig, suffix: str) -> str:
    return f"{cfg.output_catalog}.{cfg.output_schema}.{cfg.output_table}__{suffix}"


def _write_table(df: DataFrame, fqn: str) -> None:
    (
        df.write.mode("overwrite")
        .format("delta")
        .saveAsTable(fqn)
    )


def _build_cluster_numeric_profile(result_df: DataFrame, numeric_cols: List[str]) -> DataFrame:
    if not numeric_cols:
        return result_df.sparkSession.createDataFrame([], schema="cluster_id int, feature string, mean double, stddev double, min double, max double")

    per_feature = []
    for c in numeric_cols:
        per_feature.append(
            result_df.groupBy("cluster_id").agg(
                F.lit(c).alias("feature"),
                F.avg(F.col(c).cast("double")).alias("mean"),
                F.stddev(F.col(c).cast("double")).alias("stddev"),
                F.min(F.col(c).cast("double")).alias("min"),
                F.max(F.col(c).cast("double")).alias("max"),
            )
        )

    out = per_feature[0]
    for d in per_feature[1:]:
        out = out.unionByName(d)
    return out


def _build_cluster_categorical_profile(result_df: DataFrame, categorical_cols: List[str], top_n: int) -> DataFrame:
    if not categorical_cols:
        return result_df.sparkSession.createDataFrame([], schema="cluster_id int, feature string, category string, cnt long, pct_in_cluster double, rank int")

    all_parts = []
    cluster_sizes = result_df.groupBy("cluster_id").agg(F.count(F.lit(1)).alias("cluster_size"))

    for c in categorical_cols:
        base = (
            result_df
            .select("cluster_id", F.coalesce(F.col(c).cast("string"), F.lit("<NULL>")).alias("category"))
            .groupBy("cluster_id", "category")
            .agg(F.count(F.lit(1)).alias("cnt"))
            .join(cluster_sizes, on="cluster_id", how="left")
            .withColumn("pct_in_cluster", F.col("cnt") / F.col("cluster_size"))
            .withColumn("feature", F.lit(c))
        )

        w = Window.partitionBy("cluster_id", "feature").orderBy(F.desc("cnt"), F.asc("category"))
        top = (
            base
            .withColumn("rank", F.row_number().over(w))
            .filter(F.col("rank") <= F.lit(top_n))
            .select("cluster_id", "feature", "category", "cnt", "pct_in_cluster", "rank")
        )
        all_parts.append(top)

    out = all_parts[0]
    for d in all_parts[1:]:
        out = out.unionByName(d)
    return out


def _numeric_feature_importance(result_df: DataFrame, numeric_cols: List[str]) -> DataFrame:
    rows = []
    total_n = result_df.count()
    if total_n == 0 or not numeric_cols:
        return result_df.sparkSession.createDataFrame([], schema="feature string, importance_score double, method string")

    cluster_sizes_df = result_df.groupBy("cluster_id").agg(F.count(F.lit(1)).alias("n_k"))

    for c in numeric_cols:
        global_stats = result_df.select(
            F.avg(F.col(c).cast("double")).alias("mu"),
            F.var_pop(F.col(c).cast("double")).alias("var_pop"),
        ).first()

        mu = global_stats["mu"]
        var_pop = global_stats["var_pop"]

        if mu is None or var_pop is None or var_pop <= 0:
            rows.append((c, None, "between_cluster_variance_ratio"))
            continue

        cluster_means = result_df.groupBy("cluster_id").agg(F.avg(F.col(c).cast("double")).alias("mu_k"))
        joined = cluster_means.join(cluster_sizes_df, on="cluster_id", how="left")
        between = (
            joined
            .select(F.sum(F.col("n_k") * F.pow(F.col("mu_k") - F.lit(float(mu)), 2.0)).alias("between_ss"))
            .first()["between_ss"]
        )

        score = float(between) / float(total_n * var_pop) if between is not None else None
        rows.append((c, score, "between_cluster_variance_ratio"))

    return result_df.sparkSession.createDataFrame(rows, schema="feature string, importance_score double, method string")


def _categorical_feature_importance(result_df: DataFrame, categorical_cols: List[str]) -> DataFrame:
    rows = []
    total_n = result_df.count()
    if total_n == 0 or not categorical_cols:
        return result_df.sparkSession.createDataFrame([], schema="feature string, importance_score double, method string")

    for c in categorical_cols:
        x_col = F.coalesce(F.col(c).cast("string"), F.lit("<NULL>"))

        pxy = (
            result_df
            .select("cluster_id", x_col.alias("category"))
            .groupBy("cluster_id", "category")
            .agg(F.count(F.lit(1)).alias("cnt"))
            .withColumn("p_xy", F.col("cnt") / F.lit(total_n))
        )

        px = pxy.groupBy("category").agg(F.sum("p_xy").alias("p_x"))
        py = pxy.groupBy("cluster_id").agg(F.sum("p_xy").alias("p_y"))

        mi_df = (
            pxy.join(px, on="category", how="left")
            .join(py, on="cluster_id", how="left")
            .withColumn("ratio", F.col("p_xy") / (F.col("p_x") * F.col("p_y")))
            .withColumn("term", F.when(F.col("ratio") > 0, F.col("p_xy") * F.log(F.col("ratio"))).otherwise(F.lit(0.0)))
            .agg(F.sum("term").alias("mi"), F.countDistinct("cluster_id").alias("k_obs"))
        )

        mi_row = mi_df.first()
        mi = float(mi_row["mi"]) if mi_row and mi_row["mi"] is not None else 0.0
        k_obs = int(mi_row["k_obs"]) if mi_row and mi_row["k_obs"] is not None else 1

        # Normalize by log(#clusters) to keep scores roughly in [0,1].
        denom = math.log(k_obs) if k_obs > 1 else None
        nmi = (mi / denom) if denom and denom > 0 else None

        rows.append((c, nmi, "normalized_mutual_information_with_cluster"))

    return result_df.sparkSession.createDataFrame(rows, schema="feature string, importance_score double, method string")


def _build_feature_importance(result_df: DataFrame, numeric_cols: List[str], categorical_cols: List[str]) -> DataFrame:
    n_df = _numeric_feature_importance(result_df, numeric_cols)
    c_df = _categorical_feature_importance(result_df, categorical_cols)
    if n_df.rdd.isEmpty():
        return c_df
    if c_df.rdd.isEmpty():
        return n_df
    return n_df.unionByName(c_df)


def _build_neighbors(
    result_df: DataFrame,
    id_column: str,
    neighbors_k: int,
    sample_size: int,
    bucket_length: float,
    seed: int,
) -> DataFrame:
    spark = result_df.sparkSession

    base = result_df.select(
        F.col(id_column).cast("string").alias("entity_id"),
        F.col("cluster_id").cast("int").alias("cluster_id"),
        F.col("features").alias("features"),
    ).filter(F.col("entity_id").isNotNull())

    anchors = base.orderBy(F.rand(seed)).limit(sample_size).cache()
    lsh = BucketedRandomProjectionLSH(
        inputCol="features",
        outputCol="features_hash",
        bucketLength=float(bucket_length),
        numHashTables=3,
    )
    lsh_model = lsh.fit(base)

    anchor_rows = anchors.select("entity_id", "cluster_id", "features").collect()
    if not anchor_rows:
        return spark.createDataFrame([], schema="anchor_id string, anchor_cluster int, neighbor_rank int, neighbor_id string, neighbor_cluster int, distance double, same_cluster boolean")

    out: Optional[DataFrame] = None
    for r in anchor_rows:
        a_id = r["entity_id"]
        a_cluster = r["cluster_id"]
        a_features = r["features"]

        knn = (
            lsh_model
            .approxNearestNeighbors(base, a_features, int(neighbors_k) + 1, distCol="distance")
            .filter(F.col("entity_id") != F.lit(a_id))
            .orderBy(F.asc("distance"))
            .limit(int(neighbors_k))
            .withColumn("anchor_id", F.lit(a_id))
            .withColumn("anchor_cluster", F.lit(int(a_cluster)))
            .withColumn("same_cluster", F.col("cluster_id") == F.lit(int(a_cluster)))
            .select(
                "anchor_id",
                "anchor_cluster",
                F.col("entity_id").alias("neighbor_id"),
                F.col("cluster_id").alias("neighbor_cluster"),
                "distance",
                "same_cluster",
            )
        )

        w = Window.partitionBy("anchor_id").orderBy(F.asc("distance"), F.asc("neighbor_id"))
        knn = knn.withColumn("neighbor_rank", F.row_number().over(w)).select(
            "anchor_id",
            "anchor_cluster",
            "neighbor_rank",
            "neighbor_id",
            "neighbor_cluster",
            "distance",
            "same_cluster",
        )

        out = knn if out is None else out.unionByName(knn)

    return out if out is not None else spark.createDataFrame([], schema="anchor_id string, anchor_cluster int, neighbor_rank int, neighbor_id string, neighbor_cluster int, distance double, same_cluster boolean")


def run_clustering(spark: SparkSession, config: ClusteringConfig) -> Dict[str, Any]:
    print(f"Reading source table: {config.source_table}")
    df = spark.table(config.source_table)

    if config.enable_preview:
        preview_table(df, rows=config.preview_rows)

    features = config.features or infer_default_features(df, config.id_column)

    if config.allow_runtime_feature_selection:
        features = select_features_interactively(
            df,
            suggested=features,
            mode=config.runtime_feature_selection_mode,
        )

    if config.id_column and config.id_column not in df.columns:
        raise ValueError(f"id_column `{config.id_column}` not found in source table")

    if not features:
        raise ValueError("Feature list is empty. Provide features in config or enable default inference.")

    numeric_cols, categorical_cols = split_feature_types(df, features)

    print("\nSelected feature summary:")
    print(f"- Total features: {len(features)}")
    print(f"- Numeric: {len(numeric_cols)}")
    print(f"- Categorical/non-numeric: {len(categorical_cols)}")

    pipeline = build_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        k=config.n_clusters,
        seed=config.seed,
        max_iter=config.max_iter,
    )

    model = pipeline.fit(df)
    result_df = model.transform(df).cache()

    keep_cols = []
    if config.id_column:
        keep_cols.append(config.id_column)
    keep_cols += features
    keep_cols += ["cluster_id"]

    # Keep unique order
    seen = set()
    keep_cols = [c for c in keep_cols if not (c in seen or seen.add(c))]

    output_df = result_df.select(*[F.col(c) for c in keep_cols])

    output_fqn = f"{config.output_catalog}.{config.output_schema}.{config.output_table}"
    print(f"\nWriting clustered output to: {output_fqn}")
    _write_table(output_df, output_fqn)

    metrics: Dict[str, Any] = {
        "source_table": config.source_table,
        "output_table": output_fqn,
        "n_clusters": config.n_clusters,
        "row_count": output_df.count(),
        "feature_count": len(features),
        "numeric_feature_count": len(numeric_cols),
        "categorical_feature_count": len(categorical_cols),
    }

    # Core clustering metrics
    evaluator = ClusteringEvaluator(predictionCol="cluster_id", featuresCol="features", metricName="silhouette")
    metrics["silhouette"] = float(evaluator.evaluate(result_df))

    # trainingCost from the fitted KMeans stage (sum of squared distances)
    try:
        kmeans_model = model.stages[-1]
        metrics["training_cost_wssse"] = float(kmeans_model.summary.trainingCost)
    except Exception:
        metrics["training_cost_wssse"] = None

    # Evaluation outputs
    if config.enable_evaluations:
        print("\nBuilding evaluation outputs...")

        cluster_sizes_df = result_df.groupBy("cluster_id").agg(F.count(F.lit(1)).alias("cluster_size"))
        cluster_sizes_fqn = _fqn(config, "cluster_sizes")
        _write_table(cluster_sizes_df, cluster_sizes_fqn)

        numeric_profile_df = _build_cluster_numeric_profile(result_df, numeric_cols)
        numeric_profile_fqn = _fqn(config, "cluster_numeric_profile")
        _write_table(numeric_profile_df, numeric_profile_fqn)

        categorical_profile_df = _build_cluster_categorical_profile(
            result_df,
            categorical_cols,
            top_n=config.top_categories_per_feature,
        )
        categorical_profile_fqn = _fqn(config, "cluster_categorical_profile")
        _write_table(categorical_profile_df, categorical_profile_fqn)

        feature_importance_df = _build_feature_importance(result_df, numeric_cols, categorical_cols).orderBy(
            F.desc_nulls_last("importance_score")
        )
        feature_importance_fqn = _fqn(config, "feature_importance")
        _write_table(feature_importance_df, feature_importance_fqn)

        metrics["evaluation_tables"] = {
            "cluster_sizes": cluster_sizes_fqn,
            "cluster_numeric_profile": numeric_profile_fqn,
            "cluster_categorical_profile": categorical_profile_fqn,
            "feature_importance": feature_importance_fqn,
        }

    # Neighbors output
    if config.enable_neighbors:
        if not config.id_column:
            metrics["neighbors_table"] = None
            metrics["neighbors_note"] = "Skipped neighbor comparisons because id_column is required."
        else:
            print("\nBuilding nearest-neighbor comparisons...")
            neighbors_df = _build_neighbors(
                result_df=result_df,
                id_column=config.id_column,
                neighbors_k=config.neighbors_k,
                sample_size=config.neighbors_sample_size,
                bucket_length=config.neighbors_bucket_length,
                seed=config.seed,
            )
            neighbors_fqn = _fqn(config, "nearest_neighbors")
            _write_table(neighbors_df, neighbors_fqn)
            metrics["neighbors_table"] = neighbors_fqn

    print("\nDone.")
    print(json.dumps(metrics, indent=2))
    return metrics


def run_from_config(config_path: str, spark: Optional[SparkSession] = None) -> Dict[str, Any]:
    cfg = load_config(config_path)
    spark = spark or SparkSession.builder.getOrCreate()
    return run_clustering(spark=spark, config=cfg)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dynamic clustering tool (Databricks + Spark)")
    parser.add_argument("--config", required=True, help="Path to config JSON/YAML file")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    spark = SparkSession.builder.getOrCreate()
    run_from_config(args.config, spark)


if __name__ == "__main__":
    main()

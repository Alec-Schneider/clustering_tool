# Databricks notebook source
# MAGIC %md
# MAGIC # Clustering Evaluation + Explainability Helper
# MAGIC
# MAGIC This notebook helps users and leaders understand:
# MAGIC - how clusters look,
# MAGIC - what features matter,
# MAGIC - why an input_id belongs to a cluster,
# MAGIC - and nearest-neighbor comparisons.

# COMMAND ----------
# Widgets

dbutils.widgets.text("catalog", "main", "Output catalog")
dbutils.widgets.text("schema", "ml_outputs", "Output schema")
dbutils.widgets.text("base_table", "customer_clusters", "Base output_table")
dbutils.widgets.text("id_column", "customer_id", "ID column")
dbutils.widgets.text("input_id", "", "Input ID for drilldown")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
BASE = dbutils.widgets.get("base_table").strip()
ID_COLUMN = dbutils.widgets.get("id_column").strip()
INPUT_ID = dbutils.widgets.get("input_id").strip()

from pyspark.sql import functions as F


def fqn(suffix: str | None = None) -> str:
    t = f"{CATALOG}.{SCHEMA}.{BASE}"
    return t if not suffix else f"{t}__{suffix}"


def table_exists(name: str) -> bool:
    return spark.catalog.tableExists(name)


TABLES = {
    "clustered_output": fqn(),
    "cluster_sizes": fqn("cluster_sizes"),
    "cluster_numeric_profile": fqn("cluster_numeric_profile"),
    "cluster_categorical_profile": fqn("cluster_categorical_profile"),
    "feature_importance": fqn("feature_importance"),
    "nearest_neighbors": fqn("nearest_neighbors"),
}

print("Resolved tables:")
for k, v in TABLES.items():
    print(f"- {k}: {v} | exists={table_exists(v)}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1) Cluster health + size overview

# COMMAND ----------

if table_exists(TABLES["cluster_sizes"]):
    display(spark.table(TABLES["cluster_sizes"]).orderBy("cluster_id"))
else:
    print("cluster_sizes table not found.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2) Most important features for segmentation

# COMMAND ----------

if table_exists(TABLES["feature_importance"]):
    display(
        spark.table(TABLES["feature_importance"]).orderBy(F.desc_nulls_last("importance_score"))
    )
else:
    print("feature_importance table not found.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3) Cluster profiles (numeric + categorical)

# COMMAND ----------

if table_exists(TABLES["cluster_numeric_profile"]):
    print("Numeric profile:")
    display(
        spark.table(TABLES["cluster_numeric_profile"]).orderBy("cluster_id", F.desc("mean"))
    )
else:
    print("cluster_numeric_profile table not found.")

if table_exists(TABLES["cluster_categorical_profile"]):
    print("Categorical profile:")
    display(
        spark.table(TABLES["cluster_categorical_profile"]).orderBy("cluster_id", "feature", "rank")
    )
else:
    print("cluster_categorical_profile table not found.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4) Input-ID drilldown: why this entity belongs in this cluster

# COMMAND ----------

if not INPUT_ID:
    print("Set widget 'input_id' to run drilldown.")
else:
    base_df = spark.table(TABLES["clustered_output"])

    entity_df = base_df.filter(F.col(ID_COLUMN).cast("string") == F.lit(INPUT_ID))
    entity_count = entity_df.count()

    if entity_count == 0:
        print(f"No row found for {ID_COLUMN}={INPUT_ID}")
    elif entity_count > 1:
        print(f"Multiple rows found for {ID_COLUMN}={INPUT_ID}. Showing all matches.")
        display(entity_df)
    else:
        print("Selected entity:")
        display(entity_df)

        if table_exists(TABLES["nearest_neighbors"]):
            nn = spark.table(TABLES["nearest_neighbors"])
            neigh = nn.filter(F.col("anchor_id") == F.lit(INPUT_ID)).orderBy("neighbor_rank")
            print("Nearest neighbors:")
            display(neigh)

            print("Neighbor details from clustered output:")
            neighbor_ids = neigh.select(F.col("neighbor_id").cast("string").alias("nid")).distinct()
            display(
                base_df.join(
                    neighbor_ids,
                    base_df[ID_COLUMN].cast("string") == neighbor_ids["nid"],
                    "inner",
                ).drop("nid")
            )
        else:
            print("nearest_neighbors table not found.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5) Cluster label drafting (LLM-ready prompts)
# MAGIC
# MAGIC This creates/updates a draft table for business-facing labels and commentary.

# COMMAND ----------

label_table = fqn("cluster_label_drafts")

if table_exists(TABLES["cluster_sizes"]):
    clusters = spark.table(TABLES["cluster_sizes"]).select("cluster_id").distinct()
else:
    clusters = spark.table(TABLES["clustered_output"]).select("cluster_id").distinct()

empty_labels = (
    clusters
    .withColumn("label", F.lit(None).cast("string"))
    .withColumn("commentary", F.lit(None).cast("string"))
    .withColumn("llm_model", F.lit(None).cast("string"))
    .withColumn("prompt_version", F.lit("v1"))
    .withColumn("updated_at", F.current_timestamp())
)

(
    empty_labels.write.mode("overwrite")
    .format("delta")
    .saveAsTable(label_table)
)

print(f"Initialized label draft table: {label_table}")
display(spark.table(label_table).orderBy("cluster_id"))

# COMMAND ----------
# MAGIC %md
# MAGIC ### Prompt template (use with your LLM)

# COMMAND ----------

PROMPT_TEMPLATE = """
You are a business analyst. Create a concise business label and explanation for cluster {cluster_id}.

Context:
- Cluster size:
{cluster_size}

- Top numeric signals:
{numeric_summary}

- Top categorical signals:
{categorical_summary}

Requirements:
1) label: short and executive-friendly.
2) commentary: 3-6 sentences explaining why entities in this cluster are grouped together.
3) why_membership: explain why an entity belongs here vs likely neighboring clusters.
4) cautions: mention uncertainty, overlap, and data quality caveats.

Return JSON with keys: label, commentary, why_membership, cautions.
""".strip()

print(PROMPT_TEMPLATE)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 6) Suggested next step
# MAGIC
# MAGIC Build a small job that:
# MAGIC 1. loops over cluster_id,
# MAGIC 2. fills prompt context from profile tables,
# MAGIC 3. calls your LLM,
# MAGIC 4. writes final labels/commentary to `...__cluster_label_drafts`.

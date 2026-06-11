# Databricks notebook source
# MAGIC %md
# MAGIC # Cluster Labeling Notebook (LLM-assisted)
# MAGIC
# MAGIC This notebook generates business-friendly cluster labels + commentary and writes
# MAGIC results to `...__cluster_label_drafts`.

# COMMAND ----------
# Widgets

dbutils.widgets.text("catalog", "main", "Output catalog")
dbutils.widgets.text("schema", "ml_outputs", "Output schema")
dbutils.widgets.text("base_table", "customer_clusters", "Base output_table")
dbutils.widgets.dropdown("provider", "databricks_ai_gateway", ["databricks_ai_gateway", "openai", "mock"], "LLM provider")
dbutils.widgets.text("ai_gateway_endpoint", "", "Databricks AI Gateway endpoint name")
dbutils.widgets.text("model", "databricks-meta-llama-3-1-70b-instruct", "Model label (metadata)")
dbutils.widgets.text("max_clusters", "50", "Max clusters to label")
dbutils.widgets.dropdown("dry_run", "true", ["true", "false"], "Dry run (no table write)")
dbutils.widgets.text("sleep_seconds", "1.0", "Pause between API calls")

# Databricks provider auth
# Option A: secret scope/key (recommended)
dbutils.widgets.text("workspace_instance_url", "", "Workspace instance url (adb-...databricks.com)")
dbutils.widgets.text("dbx_secret_scope", "", "Databricks secret scope for token")
dbutils.widgets.text("dbx_secret_key", "", "Databricks secret key for token")

# Option B: env vars fallback
# DATABRICKS_HOST / DATABRICKS_TOKEN
# OPENAI_API_KEY / OPENAI_BASE_URL for provider=openai

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
BASE = dbutils.widgets.get("base_table").strip()
PROVIDER = dbutils.widgets.get("provider").strip().lower()
AI_GATEWAY_ENDPOINT = dbutils.widgets.get("ai_gateway_endpoint").strip()
MODEL = dbutils.widgets.get("model").strip()
MAX_CLUSTERS = int(dbutils.widgets.get("max_clusters"))
DRY_RUN = dbutils.widgets.get("dry_run").strip().lower() == "true"
SLEEP_SECONDS = float(dbutils.widgets.get("sleep_seconds"))
WORKSPACE_INSTANCE_URL = dbutils.widgets.get("workspace_instance_url").strip()
DBX_SECRET_SCOPE = dbutils.widgets.get("dbx_secret_scope").strip()
DBX_SECRET_KEY = dbutils.widgets.get("dbx_secret_key").strip()

from pyspark.sql import functions as F
from pyspark.sql import types as T
import json
import os
import time


def fqn(suffix: str | None = None) -> str:
    t = f"{CATALOG}.{SCHEMA}.{BASE}"
    return t if not suffix else f"{t}__{suffix}"


def table_exists(name: str) -> bool:
    return spark.catalog.tableExists(name)


BASE_TABLE = fqn()
SIZES_TABLE = fqn("cluster_sizes")
NUMERIC_PROFILE_TABLE = fqn("cluster_numeric_profile")
CATEGORICAL_PROFILE_TABLE = fqn("cluster_categorical_profile")
IMPORTANCE_TABLE = fqn("feature_importance")
LABEL_DRAFTS_TABLE = fqn("cluster_label_drafts")

required = [BASE_TABLE]
missing = [t for t in required if not table_exists(t)]
if missing:
    raise ValueError(f"Missing required table(s): {missing}")

print("Resolved tables:")
for t in [BASE_TABLE, SIZES_TABLE, NUMERIC_PROFILE_TABLE, CATEGORICAL_PROFILE_TABLE, IMPORTANCE_TABLE, LABEL_DRAFTS_TABLE]:
    print(f"- {t} | exists={table_exists(t)}")

# COMMAND ----------
# Build context per cluster

if table_exists(SIZES_TABLE):
    cluster_sizes = spark.table(SIZES_TABLE)
else:
    cluster_sizes = spark.table(BASE_TABLE).groupBy("cluster_id").agg(F.count(F.lit(1)).alias("cluster_size"))

importance_df = spark.table(IMPORTANCE_TABLE) if table_exists(IMPORTANCE_TABLE) else None
numeric_df = spark.table(NUMERIC_PROFILE_TABLE) if table_exists(NUMERIC_PROFILE_TABLE) else None
categorical_df = spark.table(CATEGORICAL_PROFILE_TABLE) if table_exists(CATEGORICAL_PROFILE_TABLE) else None

cluster_ids = [r["cluster_id"] for r in cluster_sizes.select("cluster_id").orderBy("cluster_id").limit(MAX_CLUSTERS).collect()]
print(f"Will label {len(cluster_ids)} clusters")


def summarize_numeric(cluster_id: int, top_n: int = 8) -> str:
    if numeric_df is None:
        return "(numeric profile unavailable)"
    rows = (
        numeric_df
        .filter(F.col("cluster_id") == F.lit(cluster_id))
        .orderBy(F.desc(F.abs(F.col("mean"))))
        .limit(top_n)
        .collect()
    )
    if not rows:
        return "(no numeric summary)"
    return "\n".join([
        f"- {r['feature']}: mean={r['mean']}, stddev={r['stddev']}, min={r['min']}, max={r['max']}"
        for r in rows
    ])


def summarize_categorical(cluster_id: int, top_n: int = 12) -> str:
    if categorical_df is None:
        return "(categorical profile unavailable)"
    rows = (
        categorical_df
        .filter(F.col("cluster_id") == F.lit(cluster_id))
        .orderBy("feature", "rank")
        .limit(top_n)
        .collect()
    )
    if not rows:
        return "(no categorical summary)"
    return "\n".join([
        f"- {r['feature']} => {r['category']} (pct={r['pct_in_cluster']}, rank={r['rank']})"
        for r in rows
    ])


def summarize_importance(top_n: int = 12) -> str:
    if importance_df is None:
        return "(feature importance unavailable)"
    rows = importance_df.orderBy(F.desc_nulls_last("importance_score")).limit(top_n).collect()
    if not rows:
        return "(no importance summary)"
    return "\n".join([
        f"- {r['feature']} | score={r['importance_score']} | method={r['method']}"
        for r in rows
    ])


GLOBAL_IMPORTANCE_SUMMARY = summarize_importance()

PROMPT_TEMPLATE = """
You are a business analyst. Label and explain cluster {cluster_id}.

Context:
- cluster size: {cluster_size}
- top feature importance signals (global):
{global_importance}

- cluster numeric profile:
{numeric_summary}

- cluster categorical profile:
{categorical_summary}

Requirements:
1) label: short executive-friendly label.
2) commentary: 3-6 sentences that explain what defines this cluster.
3) why_membership: explain why an input entity belongs here vs likely adjacent clusters.
4) cautions: include overlap/uncertainty/data-quality caveats.
5) key_features: array of up to 8 features most relevant to this cluster.

Return VALID JSON with keys:
label, commentary, why_membership, cautions, key_features
""".strip()


def _get_dbx_token() -> str:
    if DBX_SECRET_SCOPE and DBX_SECRET_KEY:
        return dbutils.notebook.entry_point.getDbutils().secret().get(
            scope=DBX_SECRET_SCOPE,
            key=DBX_SECRET_KEY,
        )

    env_token = os.environ.get("DATABRICKS_TOKEN")
    if env_token:
        return env_token

    raise ValueError(
        "No Databricks token found. Set dbx_secret_scope/dbx_secret_key widgets "
        "or DATABRICKS_TOKEN env var."
    )


def _get_dbx_workspace_url() -> str:
    if WORKSPACE_INSTANCE_URL:
        return WORKSPACE_INSTANCE_URL.replace("https://", "").rstrip("/")

    host = os.environ.get("DATABRICKS_HOST", "").strip()
    if host:
        return host.replace("https://", "").rstrip("/")

    raise ValueError(
        "No Databricks workspace URL found. Set workspace_instance_url widget "
        "or DATABRICKS_HOST env var."
    )


def call_llm(prompt: str) -> dict:
    """Simple provider adapter.

    provider='databricks_ai_gateway' -> OpenAI SDK pointed to Databricks AI Gateway endpoint
    provider='openai'                -> regular OpenAI endpoint
    provider='mock'                  -> local deterministic response
    """
    if PROVIDER == "mock":
        return {
            "label": "Needs business naming",
            "commentary": "Mock response. Configure provider=databricks_ai_gateway or provider=openai for real labels.",
            "why_membership": "Mock response.",
            "cautions": "Mock response.",
            "key_features": [],
        }

    if PROVIDER in {"databricks_ai_gateway", "openai"}:
        from openai import OpenAI

        request_model = MODEL

        if PROVIDER == "databricks_ai_gateway":
            if not AI_GATEWAY_ENDPOINT:
                raise ValueError("ai_gateway_endpoint widget is required for provider=databricks_ai_gateway")
            workspace_url = _get_dbx_workspace_url()
            client = OpenAI(
                base_url=f"https://{workspace_url}/serving-endpoints",
                api_key=_get_dbx_token(),
            )
            request_model = AI_GATEWAY_ENDPOINT
        else:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            client = OpenAI(
                api_key=api_key,
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            )

        response = client.chat.completions.create(
            model=request_model,
            messages=[
                {"role": "system", "content": "You are a precise clustering analyst. Always return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1200,
        )

        content = response.choices[0].message.content
        if not content:
            raise ValueError("Empty LLM response content")

        # Be tolerant of fenced JSON responses.
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            cleaned = cleaned.replace("json\n", "", 1).strip()

        return json.loads(cleaned)

    raise ValueError(f"Unsupported provider: {PROVIDER}")


rows_out = []
for cid in cluster_ids:
    cluster_size_row = cluster_sizes.filter(F.col("cluster_id") == F.lit(cid)).select("cluster_size").first()
    cluster_size = cluster_size_row["cluster_size"] if cluster_size_row else None

    numeric_summary = summarize_numeric(cid)
    categorical_summary = summarize_categorical(cid)

    prompt = PROMPT_TEMPLATE.format(
        cluster_id=cid,
        cluster_size=cluster_size,
        global_importance=GLOBAL_IMPORTANCE_SUMMARY,
        numeric_summary=numeric_summary,
        categorical_summary=categorical_summary,
    )

    try:
        result = call_llm(prompt)
        label = result.get("label")
        commentary = result.get("commentary")
        why_membership = result.get("why_membership")
        cautions = result.get("cautions")
        key_features = result.get("key_features")
        raw = json.dumps(result)
        err = None
    except Exception as e:
        label = None
        commentary = None
        why_membership = None
        cautions = f"LLM call failed: {e}"
        key_features = []
        raw = None
        err = str(e)

    rows_out.append({
        "cluster_id": int(cid),
        "label": label,
        "commentary": commentary,
        "why_membership": why_membership,
        "cautions": cautions,
        "key_features": key_features if isinstance(key_features, list) else [],
        "llm_provider": PROVIDER,
        "llm_model": MODEL,
        "llm_endpoint": AI_GATEWAY_ENDPOINT if PROVIDER == "databricks_ai_gateway" else None,
        "prompt_version": "v1",
        "prompt_text": prompt,
        "raw_response": raw,
        "error": err,
        "updated_at": None,
    })

    time.sleep(max(0.0, SLEEP_SECONDS))

schema = T.StructType([
    T.StructField("cluster_id", T.IntegerType(), False),
    T.StructField("label", T.StringType(), True),
    T.StructField("commentary", T.StringType(), True),
    T.StructField("why_membership", T.StringType(), True),
    T.StructField("cautions", T.StringType(), True),
    T.StructField("key_features", T.ArrayType(T.StringType()), True),
    T.StructField("llm_provider", T.StringType(), True),
    T.StructField("llm_model", T.StringType(), True),
    T.StructField("llm_endpoint", T.StringType(), True),
    T.StructField("prompt_version", T.StringType(), True),
    T.StructField("prompt_text", T.StringType(), True),
    T.StructField("raw_response", T.StringType(), True),
    T.StructField("error", T.StringType(), True),
    T.StructField("updated_at", T.TimestampType(), True),
])

result_df = spark.createDataFrame(rows_out, schema=schema).withColumn("updated_at", F.current_timestamp())

display(result_df.orderBy("cluster_id"))

if DRY_RUN:
    print("Dry run enabled; skipped writing table.")
else:
    (
        result_df.write.mode("overwrite")
        .format("delta")
        .saveAsTable(LABEL_DRAFTS_TABLE)
    )
    print(f"Wrote labels to: {LABEL_DRAFTS_TABLE}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Optional: Join labels back to clustered output for leadership-ready views

# COMMAND ----------

if not DRY_RUN and table_exists(LABEL_DRAFTS_TABLE):
    labeled = (
        spark.table(BASE_TABLE)
        .join(spark.table(LABEL_DRAFTS_TABLE).select("cluster_id", "label", "commentary"), on="cluster_id", how="left")
    )
    display(labeled)
else:
    print("Set dry_run=false to persist and then preview labeled output.")

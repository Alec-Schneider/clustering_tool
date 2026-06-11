# Dynamic Clustering Tool (Databricks + Spark)

## Files
- `dynamic_clustering_tool.py` – main clustering implementation
- `clustering_config.example.json` – config template
- `CLUSTERING_HELPER_NOTEBOOK.py` – Databricks notebook for evaluation, drilldown, and label drafting
- `CLUSTER_LABELING_NOTEBOOK.py` – Databricks notebook to generate LLM-assisted cluster labels/commentary

## What it does
- Reads a source Spark table from config
- Supports both numeric and non-numeric/categorical features
- Uses Spark ML pipeline:
  - Numeric: imputation + scaling
  - Categorical: string indexing + one-hot encoding
  - Clustering: KMeans
- Saves predictions to `output_catalog.output_schema.output_table`
- Writes evaluation tables (silhouette, cluster profiles, feature-importance signals)
- Writes nearest-neighbor comparison table for input IDs
- Optional preview + runtime feature selection

## Config fields
Required:
- `source_table` (string) – e.g. `main.analytics.customer_features`
- `n_clusters` (int)
- `output_catalog` (string)
- `output_schema` (string)

Optional:
- `output_table` (string, default: `clustered_output`)
- `id_column` (string)
- `features` (list[string])
- `preview_rows` (int, default: 20)
- `enable_preview` (bool, default: true)
- `allow_runtime_feature_selection` (bool, default: false)
- `runtime_feature_selection_mode` (string: `input` or `widget`, default: `input`)
- `seed` (int, default: 42)
- `max_iter` (int, default: 50)
- `enable_evaluations` (bool, default: true)
- `top_categories_per_feature` (int, default: 3)
- `enable_neighbors` (bool, default: true)
- `neighbors_k` (int, default: 5)
- `neighbors_sample_size` (int, default: 200)
- `neighbors_bucket_length` (float, default: 2.0)

## Notebook usage
```python
from dynamic_clustering_tool import run_from_config
run_from_config("/dbfs/FileStore/configs/clustering_config.json")
```

## Script usage
```bash
python dynamic_clustering_tool.py --config /dbfs/FileStore/configs/clustering_config.json
```

## Runtime feature selection
If `allow_runtime_feature_selection=true`:
- `runtime_feature_selection_mode="input"`: prompt with `input(...)`
- `runtime_feature_selection_mode="widget"`: Databricks widget (`dbutils.widgets`)

If `features` is omitted, all columns except `id_column` are used by default.

## Evaluation outputs (saved as Delta tables)
If `output_table = customer_clusters`, the tool writes:
- `...customer_clusters` (base clustered output)
- `...customer_clusters__cluster_sizes`
- `...customer_clusters__cluster_numeric_profile`
- `...customer_clusters__cluster_categorical_profile`
- `...customer_clusters__feature_importance`
- `...customer_clusters__nearest_neighbors` (when `enable_neighbors=true` and `id_column` exists)

`feature_importance` scores are unsupervised proxy signals:
- Numeric: between-cluster variance ratio
- Categorical: normalized mutual information vs cluster assignment

## Helper notebook
Import `CLUSTERING_HELPER_NOTEBOOK.py` into Databricks and run it to:
- review cluster health and profiles,
- drill into a specific `input_id` with nearest neighbors,
- initialize a `...__cluster_label_drafts` table,
- generate LLM-ready prompt templates for business labels/commentary.

## LLM labeling notebook
Import `CLUSTER_LABELING_NOTEBOOK.py` into Databricks to generate cluster labels/commentary.

Provider options in notebook widgets:
- `databricks_ai_gateway` (default): uses OpenAI SDK against Databricks AI Gateway endpoint
- `openai`: uses OpenAI-compatible endpoint
- `mock`: no external API call

Databricks AI Gateway inputs/auth in the notebook:
- `ai_gateway_endpoint` (required when provider is `databricks_ai_gateway`)
- Recommended auth: `dbx_secret_scope` + `dbx_secret_key` widgets
- Fallback auth: `DATABRICKS_HOST` + `DATABRICKS_TOKEN` env vars

Output table written (when `dry_run=false`):
- `...__cluster_label_drafts`

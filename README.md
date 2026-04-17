# Customs enrichment (single-prompt pipeline)

This repository now includes `customs_enrichment_single_prompt.py`, a rewritten extraction pipeline that:

- uses **one robust prompt template** (instead of many prompt variants),
- processes data **per document** (not per row) for better throughput,
- supports **multiple LLM backends**:
  - Azure OpenAI
  - OpenAI
  - OpenAI-compatible endpoints (OpenRouter, Groq, local vLLM, etc.)

## Input format

Input CSV must have these columns:

- `SC` (stock code)
- `CD` (declaration/document number)
- `Year`

## Run with Azure OpenAI

```bash
export AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=...;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net"
export AZURE_STORAGE_CONTAINER_NAME="container_name"
export AZURE_OPENAI_API_KEY="..."
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export AZURE_OPENAI_API_VERSION="2024-12-01-preview"

python3 customs_enrichment_single_prompt.py \
  --input-csv prod-llm-app-789-lines.csv \
  --output-csv df_rr_single_prompt.csv \
  --provider azure \
  --model gpt-4o-gs-2024-11-20
```

## Run with OpenAI

```bash
export OPENAI_API_KEY="..."

python3 customs_enrichment_single_prompt.py \
  --input-csv prod-llm-app-789-lines.csv \
  --output-csv df_rr_single_prompt.csv \
  --provider openai \
  --model gpt-4.1-mini
```

## Run with OpenAI-compatible endpoint

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://openrouter.ai/api/v1"

python3 customs_enrichment_single_prompt.py \
  --input-csv prod-llm-app-789-lines.csv \
  --output-csv df_rr_single_prompt.csv \
  --provider openai_compatible \
  --base-url "$OPENAI_BASE_URL" \
  --model openai/gpt-4.1-mini
```

## Optional local JSON mode (no Blob access)

If you already have JSON files downloaded locally:

```bash
python3 customs_enrichment_single_prompt.py \
  --input-csv prod-llm-app-789-lines.csv \
  --output-csv df_rr_single_prompt.csv \
  --local-json-dir /path/to/jsons \
  --provider openai \
  --model gpt-4.1-mini
```

## Run from Jupyter Notebook without ipykernel argparse conflicts

If you run script code directly inside a notebook kernel, prefer calling `main([...])`:

```python
from customs_enrichment_single_prompt import main

main([
    "--input-csv", "prod-llm-app-789-lines.csv",
    "--output-csv", "df_rr_single_prompt.csv",
    "--provider", "azure",
    "--model", "gpt-4o-gs-2024-11-20",
])
```

Alternative: set env vars and run with `%run`:

```python
import os
os.environ["INPUT_CSV"] = "prod-llm-app-789-lines.csv"
os.environ["MODEL"] = "gpt-4o-gs-2024-11-20"

%run customs_enrichment_single_prompt.py --provider azure
```

## Running from Jupyter / Notebook

If you run the script from a notebook kernel, pass arguments explicitly:

```python
!python3 customs_enrichment_single_prompt.py \
  --input-csv prod-llm-app-789-lines.csv \
  --output-csv df_rr_single_prompt.csv \
  --provider azure \
  --model gpt-4o-gs-2024-11-20
```

Alternatively, set environment variables for required args:

```python
import os
os.environ["INPUT_CSV"] = "prod-llm-app-789-lines.csv"
os.environ["MODEL"] = "gpt-4o-gs-2024-11-20"
```

Then run:

```python
%run customs_enrichment_single_prompt.py --provider azure
```

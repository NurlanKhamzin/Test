#!/usr/bin/env python3
"""Single-prompt customs stock-code enrichment pipeline.

This script replaces prompt-variant experimentation with a single robust prompt.
It improves performance by:
1) grouping input rows by declaration/document,
2) loading each document only once,
3) making one LLM call per document (for all stock codes in that document).

It supports multiple model backends:
- Azure OpenAI
- OpenAI
- Any OpenAI-compatible endpoint (OpenRouter, Groq, local vLLM, etc.)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - minimal fallback for environments without tqdm.
    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable


SYSTEM_PROMPT = (
    "You are an expert in customs invoice extraction. "
    "Return only valid JSON."
)

USER_PROMPT_TEMPLATE = """Extract manufacturer and part number for all requested stock codes.

Rules:
1. Return JSON only (no markdown, no explanations).
2. Use this exact schema:
{{
  "results": [
    {{
      "stock_code": "string",
      "manufacturer": "string",
      "part_number": "string"
    }}
  ]
}}
3. Include every requested stock code exactly once.
4. If manufacturer is missing, set "manufacturer": "Not found".
5. If part number is missing, set "part_number": "Not found".
6. Part number can also be labeled as PN, PART, PART NO, vendor number, supplier number.
7. Do not add extra fields.
8. Keep stock_code as provided in the requested list.

Requested stock codes:
{stock_codes}

Document context:
{context}
"""


def normalize_token(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", str(value or "")).upper()


def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def parse_json_loose(raw: str) -> Dict[str, Any]:
    """Parse model output into a dictionary with best-effort recovery."""
    raw = (raw or "").strip()
    if not raw:
        return {}

    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"results": parsed}
    except json.JSONDecodeError:
        pass

    # Try to recover the first JSON object in the response.
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = raw[start : end + 1]
        try:
            parsed = json.loads(candidate)
            return parsed if isinstance(parsed, dict) else {"results": parsed}
        except json.JSONDecodeError:
            return {}
    return {}


def safe_str(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def clean_stock_code(value: Any) -> str:
    """Normalize CSV stock code formatting (e.g. 123456.0 -> 123456)."""
    stock = safe_str(value)
    if re.fullmatch(r"\d+\.0+", stock):
        return stock.split(".", maxsplit=1)[0]
    return stock


def build_table_rows(table: Dict[str, Any]) -> List[str]:
    row_to_cells: Dict[int, Dict[int, str]] = defaultdict(dict)
    col_count = int(table.get("columnCount", 0) or 0)
    for cell in table.get("cells", []):
        row = int(cell.get("rowIndex", 0) or 0)
        col = int(cell.get("columnIndex", 0) or 0)
        row_to_cells[row][col] = safe_str(cell.get("content", ""))

    rows: List[str] = []
    for row_idx in sorted(row_to_cells):
        cols = row_to_cells[row_idx]
        width = max(col_count, (max(cols) + 1) if cols else 0)
        row_text = " | ".join(cols.get(col_idx, "") for col_idx in range(width))
        rows.append(row_text)
    return rows


def build_context_for_document(
    json_obj: Dict[str, Any],
    stock_codes: Sequence[str],
    line_window: int = 15,
    max_context_chars: int = 45000,
) -> str:
    analyze = json_obj.get("analyzeResult", {})
    full_text = safe_str(analyze.get("content", ""))
    lines = full_text.splitlines()

    # 1) Line-based windows around stock code mentions.
    matched_lines: List[str] = []
    for idx, line in enumerate(lines):
        if any(code in line for code in stock_codes):
            start = max(0, idx - line_window)
            end = min(len(lines), idx + line_window + 1)
            matched_lines.extend(lines[start:end])

    matched_lines = dedupe_preserve_order([safe_str(line) for line in matched_lines if safe_str(line)])
    line_context = "\n".join(matched_lines)

    # 2) Table snippets around rows mentioning stock codes.
    table_snippets: List[str] = []
    for table_idx, table in enumerate(analyze.get("tables", [])):
        rows = build_table_rows(table)
        if not rows:
            continue

        hit_positions = [i for i, row in enumerate(rows) if any(code in row for code in stock_codes)]
        if not hit_positions:
            continue

        local_rows: List[str] = []
        for pos in hit_positions:
            for local in (pos - 1, pos, pos + 1):
                if 0 <= local < len(rows):
                    local_rows.append(rows[local])
        local_rows = dedupe_preserve_order(local_rows)

        page = "?"
        regions = table.get("boundingRegions") or []
        if regions and isinstance(regions, list):
            page = str(regions[0].get("pageNumber", "?"))
        snippet = f"[Table {table_idx + 1}, page {page}]\n" + "\n".join(local_rows)
        table_snippets.append(snippet)

    table_context = "\n\n".join(table_snippets)

    # 3) Fallback if no direct matches were found.
    if not line_context and not table_context:
        fallback = "\n".join(lines[:800])
        line_context = fallback

    combined = (
        "=== RELEVANT LINES ===\n"
        + line_context
        + "\n\n=== RELEVANT TABLES ===\n"
        + table_context
    )

    if len(combined) > max_context_chars:
        combined = combined[: max_context_chars - 200] + "\n...[TRUNCATED]"
    return combined


@dataclass
class LLMConfig:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    azure_endpoint: Optional[str] = None
    azure_api_version: Optional[str] = None


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

        if cfg.provider == "azure":
            from openai import AzureOpenAI

            api_key = cfg.api_key or os.getenv("AZURE_OPENAI_API_KEY")
            endpoint = cfg.azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
            api_version = cfg.azure_api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
            if not api_key or not endpoint:
                raise ValueError("Azure provider requires AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT.")

            self.client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint,
            )
        elif cfg.provider in {"openai", "openai_compatible"}:
            from openai import OpenAI

            api_key = cfg.api_key or os.getenv("OPENAI_API_KEY")
            base_url = cfg.base_url or os.getenv("OPENAI_BASE_URL")
            if not api_key:
                raise ValueError("OPENAI_API_KEY (or --api-key) is required for non-Azure providers.")

            kwargs: Dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self.client = OpenAI(**kwargs)
        else:
            raise ValueError(f"Unsupported provider: {cfg.provider}")

    def extract(self, stock_codes: Sequence[str], context: str) -> Dict[str, Dict[str, str]]:
        stock_codes_str = "\n".join(f"- {code}" for code in stock_codes)
        prompt = USER_PROMPT_TEMPLATE.format(stock_codes=stock_codes_str, context=context)

        response = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
        )
        text = response.choices[0].message.content or ""
        payload = parse_json_loose(text)

        results = payload.get("results", [])
        if not isinstance(results, list):
            results = []

        extracted: Dict[str, Dict[str, str]] = {}
        for item in results:
            if not isinstance(item, dict):
                continue
            stock_code = clean_stock_code(item.get("stock_code"))
            if not stock_code:
                continue
            extracted[normalize_token(stock_code)] = {
                "manufacturer": safe_str(item.get("manufacturer")) or "Not found",
                "part number": safe_str(item.get("part_number")) or "Not found",
            }
        return extracted


class DocumentSource:
    def __init__(
        self,
        local_json_dir: Optional[str],
        connection_string: Optional[str],
        container_name: Optional[str],
    ):
        self.local_json_dir = Path(local_json_dir).resolve() if local_json_dir else None
        self.container_client = None
        self.entries: Dict[str, str] = {}

        if self.local_json_dir:
            self._init_local()
            return

        if not connection_string or not container_name:
            raise ValueError(
                "Provide either --local-json-dir or both --connection-string and --container-name."
            )
        from azure.storage.blob import BlobServiceClient

        blob_service_client = BlobServiceClient.from_connection_string(connection_string)
        self.container_client = blob_service_client.get_container_client(container_name)
        self._init_blob()

    def _add_index_entry(self, blob_name: str):
        stem = Path(blob_name).stem
        candidate_keys = {
            normalize_token(stem),
            normalize_token(stem.split("_")[0]),
        }
        for key in candidate_keys:
            if key and key not in self.entries:
                self.entries[key] = blob_name

    def _init_local(self):
        if not self.local_json_dir or not self.local_json_dir.exists():
            raise FileNotFoundError(f"Local JSON directory not found: {self.local_json_dir}")
        for path in self.local_json_dir.glob("*.json"):
            self._add_index_entry(path.name)

    def _init_blob(self):
        assert self.container_client is not None
        for blob in self.container_client.list_blobs():
            self._add_index_entry(blob.name)

    def resolve(self, declaration_number: str) -> Optional[str]:
        key = normalize_token(declaration_number)
        if key in self.entries:
            return self.entries[key]

        # Best-effort fallback: prefix match on normalized values.
        for indexed_key, blob_name in self.entries.items():
            if indexed_key.startswith(key) or key.startswith(indexed_key):
                return blob_name
        return None

    def load_json(self, blob_name: str) -> Dict[str, Any]:
        if self.local_json_dir:
            path = self.local_json_dir / blob_name
            return json.loads(path.read_text(encoding="utf-8"))

        assert self.container_client is not None
        blob_client = self.container_client.get_blob_client(blob_name)
        raw = blob_client.download_blob().readall().decode("utf-8-sig")
        return json.loads(raw)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-prompt customs enrichment pipeline")
    parser.add_argument(
        "--input-csv",
        default=os.getenv("INPUT_CSV"),
        help="CSV with columns: SC, CD, Year (or set INPUT_CSV env var)",
    )
    parser.add_argument("--output-csv", default="df_rr_single_prompt.csv")

    parser.add_argument("--local-json-dir", default=None, help="Use local JSON files instead of Azure Blob")
    parser.add_argument("--connection-string", default=os.getenv("AZURE_STORAGE_CONNECTION_STRING"))
    parser.add_argument("--container-name", default=os.getenv("AZURE_STORAGE_CONTAINER_NAME"))

    parser.add_argument("--provider", choices=["azure", "openai", "openai_compatible"], default="azure")
    parser.add_argument("--model", default=os.getenv("MODEL"), help="Model/deployment name (or set MODEL env var)")
    parser.add_argument("--api-key", default=None, help="API key for selected provider")
    parser.add_argument("--base-url", default=None, help="Base URL for openai_compatible providers")
    parser.add_argument("--azure-endpoint", default=None, help="Azure endpoint")
    parser.add_argument("--azure-api-version", default=None, help="Azure API version")

    parser.add_argument("--line-window", type=int, default=15, help="Context window around stock code lines")
    parser.add_argument("--max-context-chars", type=int, default=45000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=3000)

    # parse_known_args keeps notebook/ipykernel launcher flags from failing execution.
    args, _unknown = parser.parse_known_args(argv)

    missing: List[str] = []
    if not safe_str(args.input_csv):
        missing.append("--input-csv (or INPUT_CSV env var)")
    if not safe_str(args.model):
        missing.append("--model (or MODEL env var)")
    if missing:
        parser.error("Missing required arguments: " + ", ".join(missing))

    return args


def read_input_rows(csv_path: str) -> List[Dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames:
            raise ValueError("Input CSV has no header row.")
        required_cols = {"SC", "CD", "Year"}
        missing = required_cols - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
        return [dict(row) for row in reader]


def group_rows_by_declaration(rows: Sequence[Dict[str, str]]) -> List[Tuple[str, List[Dict[str, str]]]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        declaration = safe_str(row.get("CD", ""))
        grouped[declaration].append(row)
    return list(grouped.items())


def dedupe_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for rec in records:
        key = (
            safe_str(rec.get("stock code")),
            safe_str(rec.get("manufacturer")),
            safe_str(rec.get("part number")),
            safe_str(rec.get("declaration number")),
            safe_str(rec.get("year")),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def write_output_rows(csv_path: str, rows: Sequence[Dict[str, Any]]) -> None:
    headers = ["stock code", "manufacturer", "part number", "declaration number", "year"]
    with Path(csv_path).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in headers})


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run pipeline; pass argv list when calling from notebooks/programmatically."""
    args = parse_args(argv)

    rows = read_input_rows(args.input_csv)

    source = DocumentSource(
        local_json_dir=args.local_json_dir,
        connection_string=args.connection_string,
        container_name=args.container_name,
    )
    llm = LLMClient(
        LLMConfig(
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            azure_endpoint=args.azure_endpoint,
            azure_api_version=args.azure_api_version,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    )

    results: List[Dict[str, Any]] = []

    grouped = group_rows_by_declaration(rows)
    for declaration_number, group_rows in tqdm(grouped, total=len(grouped), desc="Processing documents"):
        declaration_number_str = safe_str(declaration_number)
        blob_name = source.resolve(declaration_number_str)

        if not blob_name:
            for row in group_rows:
                results.append(
                    {
                        "stock code": clean_stock_code(row.get("SC")),
                        "manufacturer": "File not found",
                        "part number": "File not found",
                        "declaration number": declaration_number_str,
                        "year": row.get("Year", ""),
                    }
                )
            continue

        try:
            json_obj = source.load_json(blob_name)
            stock_codes = dedupe_preserve_order([clean_stock_code(row.get("SC")) for row in group_rows])
            context = build_context_for_document(
                json_obj,
                stock_codes=stock_codes,
                line_window=args.line_window,
                max_context_chars=args.max_context_chars,
            )
            extracted = llm.extract(stock_codes=stock_codes, context=context)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Error processing {blob_name}: {exc}")
            extracted = {}

        doc_id = Path(blob_name).stem
        for row in group_rows:
            sc = clean_stock_code(row.get("SC"))
            record = extracted.get(
                normalize_token(sc),
                {"manufacturer": "Not found", "part number": "Not found"},
            )
            results.append(
                {
                    "stock code": sc,
                    "manufacturer": record.get("manufacturer", "Not found"),
                    "part number": record.get("part number", "Not found"),
                    "declaration number": doc_id,
                    "year": row.get("Year", ""),
                }
            )

    deduped = dedupe_records(results)
    deduped_sorted = sorted(deduped, key=lambda x: safe_str(x.get("stock code")))
    write_output_rows(args.output_csv, deduped_sorted)

    found_count = sum(
        1
        for row in deduped_sorted
        if safe_str(row.get("manufacturer")) != "Not found"
        or safe_str(row.get("part number")) != "Not found"
    )
    print(f"Saved: {args.output_csv}")
    print(f"Total rows: {len(deduped_sorted)}")
    print(f"Rows with any enrichment: {found_count}")


if __name__ == "__main__":
    main()

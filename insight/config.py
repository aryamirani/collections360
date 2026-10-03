"""Paths, constants and settings for Layer 2 (Insight and NLP).

Everything that depends on the environment is read here once, so the rest of the
package can import plain constants. The business "today" is the snapshot date, never
the wall clock.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env", override=False)

RAW = REPO / "maple_data" / "maple_collections_release"
RAW_DATA = RAW / "data"
RAW_FILES = RAW / "files"
DOCS_DIR = RAW_FILES / "docs"
TRANSCRIPTS_DIR = RAW_FILES / "transcripts"
SCHEMA_JSON = RAW / "schema" / "schema.json"
DICTIONARY_XLSX = RAW / "DATA_DICTIONARY.xlsx"
LABELS = RAW / "labels"

DATA = REPO / "data"
SILVER = DATA / "silver"
CACHE = DATA / "cache" / "insight"  # typed Parquet copies of the raw CSVs (gitignored)
TMP = DATA / "tmp"

SNAPSHOT_DATE = date(2026, 9, 28)
SNAPSHOT_ISO = SNAPSHOT_DATE.isoformat()

# DuckDB limits for the shared 8 GB dev machine.
DUCKDB_MEMORY = os.environ.get("INSIGHT_DUCKDB_MEMORY", "2GB")
DUCKDB_THREADS = int(os.environ.get("INSIGHT_DUCKDB_THREADS", "2"))
QUERY_TIMEOUT_S = float(os.environ.get("INSIGHT_QUERY_TIMEOUT_S", "90"))

# Which physical source the views read: "raw" (default: typed Parquet cache of the release files,
# else the files themselves), "auto"/"silver" (Layer 1 silver first), "csv" (release files only).
# Default is raw because the organisers' reference answers reproduce exactly on the release
# tables, while silver deduplicates contact_history (~6% fewer contacts) and changes
# account_monthly_snapshot, which moves benchmark numbers (see docs/handoff/layer2_insight.md).
SOURCE_MODE = os.environ.get("INSIGHT_SOURCE", "raw").lower()
SOURCE_MODE = {"raw_parity": "raw", "dq": "silver", "dq_corrected": "silver"}.get(SOURCE_MODE, SOURCE_MODE)
# Re-run metric SQL on the DQ-corrected silver tables and report a differing result as a caveat
# (never in the scored answer). Off automatically when silver is missing or already the source.
DQ_COMPARE = os.environ.get("INSIGHT_DQ_COMPARE", "1") not in ("0", "false", "no")

# LLM settings. Model ids come from HANDOFF.md.
MODEL_MAIN = os.environ.get("INSIGHT_MODEL_MAIN", "claude-sonnet-5-5")
MODEL_ROUTER = os.environ.get("INSIGHT_MODEL_ROUTER", "claude-sonnet-5-5")
EFFORT_SQL = os.environ.get("INSIGHT_EFFORT_SQL", "medium")
EFFORT_ROUTER = os.environ.get("INSIGHT_EFFORT_ROUTER", "low")
# Skip the LLM scope router when the rules / heuristic router are confident (certified metric, policy keywords, ...).
SKIP_ROUTER = os.environ.get("INSIGHT_SKIP_ROUTER", "1") not in ("0", "false", "no")
EFFORT_DOCS = os.environ.get("INSIGHT_EFFORT_DOCS", "low")
USE_FALLBACKS = os.environ.get("INSIGHT_LLM_FALLBACKS", "1") not in ("0", "false", "no")
LLM_LOG = DATA / "logs" / "insight_llm.jsonl"

# DeepInfra (OpenAI-compatible) provider, used when ANTHROPIC_API_KEY is absent and DEEPINFRA_API_KEY is set.
# Pricing and the cumulative-spend cap live in insight/llm.py; the key is read from the environment only.
DEEPINFRA_URL = os.environ.get("DEEPINFRA_URL", "https://api.deepinfra.com/v1/openai/chat/completions")
DEEPINFRA_MODEL_DEFAULT = "openai/gpt-oss-120b-Turbo"
DEEPINFRA_MAX_TOKENS = int(os.environ.get("INSIGHT_MAX_TOKENS_CAP", "3000"))  # per-call output cap on DeepInfra
LLM_CACHE_DIR = DATA / "cache" / "llm"        # data/cache/llm/<sha256(model+messages)>.json
LLM_SPEND_FILE = DATA / "llm_spend.json"      # cumulative spend ledger (hard cap LLM_BUDGET_USD)

# Result shaping
MAX_RESULT_ROWS = int(os.environ.get("INSIGHT_MAX_RESULT_ROWS", "200"))
DEFAULT_LIMIT = 1000
K_ANON = int(os.environ.get("INSIGHT_K_ANON", "5"))  # small-group suppression for non-agent roles


def llm_provider() -> str:
    """'anthropic' (ANTHROPIC_API_KEY) first, else 'deepinfra' (DEEPINFRA_API_KEY), else 'none' (offline path).
    INSIGHT_OFFLINE=1 forces 'none' (rules / templates only)."""
    if os.environ.get("INSIGHT_OFFLINE", "") not in ("", "0", "false", "no"):
        return "none"
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "anthropic"
    if os.environ.get("DEEPINFRA_API_KEY"):
        return "deepinfra"
    return "none"


def has_api_key() -> bool:
    """True when an LLM provider is configured (the name is historical: it covers DeepInfra too)."""
    return llm_provider() != "none"


def llm_model() -> str:
    """Model id of the active provider (INSIGHT_LLM_MODEL overrides the DeepInfra default)."""
    if llm_provider() == "deepinfra":
        return os.environ.get("INSIGHT_LLM_MODEL") or DEEPINFRA_MODEL_DEFAULT
    return MODEL_MAIN

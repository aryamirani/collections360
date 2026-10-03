# Collections360 build and run targets. `make help` lists them.
# Every target calls the owning layer's documented entry point (docs/handoff/<area>.md).

UV      ?= uv run
QUESTIONS ?= maple_data/maple_collections_release/data/benchmark_questions.csv
ANSWERS   ?= submission/benchmark_answers.csv
API_PORT  ?= 8000
APP_PORT  ?= 8501

.DEFAULT_GOAL := help
.PHONY: help setup build bronze silver dq identity gold tags contract-check features train nba \
        benchmark score-dev api app test test-governance test-api lint

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## Install the Python 3.12 env (uv sync)
	uv sync

# ---------------------------------------------------------------- Layer 1 (Arya)
build: bronze silver dq identity ## Layer 1 end to end: bronze -> silver -> DQ -> identity

bronze: ## Raw -> data/bronze (Parquet + batch_id, record_hash, extract_ts)
	$(UV) python -m ingest.bronze

silver: ## dbt silver models + tests -> data/silver, data/quarantine
	$(UV) dbt build --project-dir dbt --profiles-dir dbt

dq: ## DQ issue register -> data/dq/dq_issues.parquet + docs/data_quality_report.md
	$(UV) python -m dq.report

identity: ## Identity resolution -> data/identity (crosswalk, golden_summary, steward_queue)
	$(UV) python -m identity.run

gold: ## Gold C360 -> data/gold/c360_customer.parquet (Layer 1, per contracts/c360_customer.yaml)
	@if [ -f gold/build.py ]; then $(UV) python -m gold.build; \
	else $(UV) dbt build --project-dir dbt --profiles-dir dbt --select gold; fi

# ---------------------------------------------------------------- governance and contract (glue)
tags: ## Regenerate governance/column_tags.yaml from the data dictionary
	$(UV) python governance/build_tags.py

contract-check: ## Run the gold contract's quality rules (Q1-Q10) on data/gold/c360_customer.parquet
	$(UV) python -m contracts.validate

# ---------------------------------------------------------------- Layer 3 (Naman) and Layer 4 (Shardul)
features: ## TODO(Naman): build offline + online feature store (features/)
	@if [ -f features/build.py ]; then $(UV) python -m features.build; \
	else echo "TODO(Naman): features/build.py not written yet (see docs/handoff/glue.md)"; fi

train: ## TODO(Shardul): train and calibrate models (models/)
	@if [ -f models/train.py ]; then $(UV) python -m models.train; \
	else echo "TODO(Shardul): models/train.py not written yet (see docs/handoff/glue.md)"; fi

nba: ## TODO(Shardul): score open cases / build the nightly plan (decisioning/)
	@if [ -f decisioning/nightly.py ]; then $(UV) python -m decisioning.nightly; \
	else echo "TODO(Shardul): decisioning/nightly.py not written yet (see docs/handoff/glue.md)"; fi

# ---------------------------------------------------------------- Layer 2 (Arya)
benchmark: ## Answer every benchmark question -> submission/benchmark_answers.csv
	$(UV) python eval/run_benchmark.py --questions $(QUESTIONS) --out $(ANSWERS)

score-dev: ## Score the answers against the dev gold answers
	$(UV) python eval/score_dev.py --answers $(ANSWERS)

# ---------------------------------------------------------------- serve
api: ## FastAPI on :8000 (docs at /docs)
	$(UV) uvicorn api.main:app --host 127.0.0.1 --port $(API_PORT)

app: ## Streamlit app on :8501
	$(UV) streamlit run app/Home.py --server.port $(APP_PORT) --browser.gatherUsageStats false \
	  --theme.base light --theme.primaryColor "#1f5f99" --theme.font "sans serif"

# ---------------------------------------------------------------- quality
test: ## All tests (data-dependent ones skip when maple_data/ or data/ is absent)
	$(UV) pytest -q

test-governance: ## CI blocker: no protected attribute / proxy in decisions or the gold C360
	$(UV) pytest -q tests/test_governance.py tests/test_governance_views.py tests/test_governance_contract.py

test-api: ## API tests on synthetic data
	$(UV) pytest -q tests/test_api.py

lint: ## ruff (advisory)
	-$(UV) ruff check .

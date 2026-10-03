# Collections360 build and run targets. `make help` lists them.
# Every target calls the owning layer's documented entry point (docs/handoff/<area>.md).

UV      ?= uv run
QUESTIONS ?= maple_data/maple_collections_release/data/benchmark_questions.csv
ANSWERS   ?= submission/benchmark_answers.csv
API_PORT  ?= 8000
APP_PORT  ?= 8501

.DEFAULT_GOAL := help
.PHONY: help setup bootstrap data-raw data-pull data-push data-status rebuild insight-cache build bronze profile drift identity-steward \
        silver dq identity gold tags contract-check features train nba backtest fairness decisions benchmark score-dev api app test \
        test-governance test-api lint

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## Install the Python 3.12 env (uv sync)
	uv sync

# ---------------------------------------------------------------- one-command bootstrap (fresh clone)
RAW_DIR := maple_data/maple_collections_release
bootstrap: setup data-raw ## Fresh clone -> ready: env, raw data, prebuilt gold/identity/dq + local silver, L2 cache
	@$(UV) python scripts/data_bundle.py pull --partial || true
	@if [ ! -f data/gold/c360_customer.parquet ] || [ ! -f data/identity/identity_crosswalk.parquet ]; then \
	  echo "prebuilt gold/identity not available -> full rebuild from raw (~25 min)"; $(MAKE) rebuild; \
	elif [ ! -f data/silver/collections_cases.parquet ]; then \
	  echo "building silver locally from raw (~10 min, deterministic)"; $(MAKE) bronze silver; fi
	$(MAKE) insight-cache
	@echo "ready: data/{silver,gold,identity,dq} built. Try: make app"

data-raw: ## Download + unzip the public raw dataset from HuggingFace (skips if present; no voice pack)
	@if [ -d $(RAW_DIR)/data ]; then echo "raw data present: $(RAW_DIR)"; else \
	  $(UV) hf download nuxsh/maple-collections-hackathon --repo-type dataset --local-dir maple_data \
	    --exclude "maple_collections_voice.zip" && cd maple_data && unzip -q -o maple_collections_release.zip; fi

data-pull: ## Fetch prebuilt gold/identity/dq from the GitHub release (gh auth required; silver is built locally)
	$(UV) python scripts/data_bundle.py pull --partial

data-push: ## Maintainers: pack data/ and upload it to the GitHub release
	$(UV) python scripts/data_bundle.py pack && $(UV) python scripts/data_bundle.py push

data-status: ## What the prebuilt-data release currently holds
	$(UV) python scripts/data_bundle.py status

rebuild: ## Rebuild all derived data from raw, in dependency order (~25 min on an 8 GB laptop)
	$(UV) python -m ingest.bronze
	$(UV) python -m ingest.profile
	$(UV) python -m identity.run
	$(UV) dbt build --project-dir dbt --profiles-dir dbt
	$(UV) python -m dq.report

insight-cache: ## Layer 2: typed Parquet cache of the raw tables (data/cache/insight)
	$(UV) python -m insight.catalog --build-cache

# ---------------------------------------------------------------- Layer 1 (Arya)
build: rebuild ## Layer 1 end to end (alias of rebuild)

bronze: ## Raw -> data/bronze (Parquet + batch_id, record_hash, extract_ts)
	$(UV) python -m ingest.bronze

profile: ## Column profile -> data/dq/profile.parquet
	$(UV) python -m ingest.profile

silver: ## dbt silver models + tests -> data/silver, data/quarantine (gold needs identity first)
	$(UV) dbt build --project-dir dbt --profiles-dir dbt --select silver quarantine staging --exclude "path:tests/gold"

dq: ## DQ issue register -> data/dq/dq_issues.parquet + docs/data_quality_report.md
	$(UV) python -m dq.report

identity: ## Identity resolution -> data/identity (crosswalk, golden_summary, steward_queue)
	$(UV) python -m identity.run

identity-steward: ## Apply steward decisions to identity (no Splink re-run) -> data/identity
	$(UV) python -m identity.apply_steward

drift: ## Drift + anomaly monitor -> data/dq/drift.parquet + docs/drift_report.md
	$(UV) python -m dq.drift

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

train: ## Layer 4: P(cure in 30 days) + action-response models -> data/models (+ docs/model_card.md)
	$(UV) python -m models.train
	$(UV) python -m models.response

nba: ## Layer 4: decide every open case + greedy plan under capacity -> data/decisions/nightly_plan_<as_of>.parquet
	$(UV) python -m decisioning.nightly

backtest: ## Layer 4: Collections360 vs the incumbent (today's book, off-policy on random cases) -> docs/backtest_report.md
	$(UV) python -m models.backtest

fairness: ## Layer 4: offline fairness check (model risk view, aggregates only) -> docs/fairness_report.md
	$(UV) python -m models.fairness

decisions: train nba backtest fairness ## Layer 4 end to end (after `make features`): models, plan, backtest, fairness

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

"""Run the gold contract's quality rules against the built table.

    uv run python -m contracts.validate                      # data/gold/c360_customer.parquet
    uv run python -m contracts.validate --path some.parquet --json out.json

For each rule with `sql` in contracts/c360_customer.yaml, counts failing rows. Also checks that every
contract column exists in the built table (and no undeclared column appears), plus Q8 (no protected attribute
or proxy column). Exit code 1 when a blocker rule fails or the table is missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import yaml

REPO = Path(__file__).resolve().parents[1]
CONTRACT = REPO / "contracts" / "c360_customer.yaml"
DEFAULT_PATH = REPO / "data" / "gold" / "c360_customer.parquet"


def load_contract(path: Path = CONTRACT) -> dict:
    return yaml.safe_load(path.read_text())


def validate(path: Path = DEFAULT_PATH, contract: dict | None = None) -> dict:
    from governance.checks import check_schema_columns

    contract = contract or load_contract()
    report: dict = {"contract_id": contract["contract_id"], "version": contract["version"], "path": str(path),
                    "rules": [], "schema": {}}
    if not path.exists():
        report["error"] = f"{path} not found: build gold first (make gold)"
        return report
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'; SET threads = 4; SET enable_progress_bar = false")
    table = "read_parquet('" + str(path).replace("'", "''") + "')"
    actual = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()]
    declared = [c["name"] for c in contract["schema"]["columns"]]
    rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    report["rows"] = rows
    report["schema"] = {
        "missing_columns": [c for c in declared if c not in actual],
        "undeclared_columns": [c for c in actual if c not in declared],
        "blocked_columns": [str(v) for v in check_schema_columns("c360_customer", actual)],
    }
    for rule in contract["quality_rules"]:
        res = {"id": rule["id"], "name": rule["name"], "severity": rule.get("severity"), "threshold": rule.get("threshold")}
        if rule["id"] == "Q8":
            n = len(report["schema"]["blocked_columns"])
            res.update(failing_rows=n, status="pass" if n == 0 else "fail")
        elif not rule.get("sql"):
            res.update(status="not_run", note=", ".join(rule.get("enforced_by", [])))
        else:
            try:
                n = con.execute(rule["sql"].replace("{table}", table)).fetchone()[0]
                res.update(failing_rows=int(n), failing_pct=round(100 * n / rows, 4) if rows else 0.0,
                           status="pass" if n == 0 else "fail")
            except duckdb.Error as e:
                res.update(status="error", error=str(e).splitlines()[0])
        report["rules"].append(res)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rep = validate(a.path)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=2, default=str))
    if "error" in rep:
        print(rep["error"])
        sys.exit(1)
    print(f"{rep['contract_id']} v{rep['version']}  {rep['path']}  rows={rep['rows']:,}")
    for k, v in rep["schema"].items():
        print(f"  {k}: {v if v else 'none'}")
    blocker_failed = False
    for r in rep["rules"]:
        extra = r.get("error") or r.get("note") or (f"{r['failing_rows']:,} rows" if "failing_rows" in r else "")
        print(f"  {r['id']:<4}{r['status']:<8}{r['name']:<34}{extra}")
        if r["status"] in ("fail", "error") and r.get("severity") == "blocker":
            blocker_failed = True
    sys.exit(1 if blocker_failed or rep["schema"]["blocked_columns"] else 0)


if __name__ == "__main__":
    main()

# Collections360

Read `HANDOFF.md` first (owners, rules, status, data gotchas), then `PLAN.md`, then `docs/handoff/<area>.md` for the area you are touching.

@HANDOFF.md

## Conventions

- Python 3.12 via `uv` (`uv run ...`). Never use the system Python 3.14.
- DuckDB/Polars only for big tables. Set DuckDB `memory_limit` to 3GB or less (the dev machine has 8 GB RAM).
- Layers exchange data through Parquet under `data/`. Don't share a writable `.duckdb` file across processes.
- Commit messages are plain, with **no Claude/AI co-author or attribution lines**.
- **Commit and push after every working step** (roughly every 30–60 min): `git add <only your paths> && git commit -m "Layer N: ..." && git pull --rebase && git push`. Teamwork is judged from git history, so each teammate needs many small commits under their **own** `git config user.name/email` (check with `git log -1 --format='%an <%ae>'`). Never save everything for one big commit. See `HANDOFF.md` §2a.
- Never commit `maple_data/`, `data/`, `.env`.
- When you finish a chunk of work, update the status board in `HANDOFF.md` §5 and your area's `docs/handoff/<area>.md`, so the next person's AI can pick it up.

# Collections360

TooManyCooks (Naman Aggarwal, Shardul Joshi, Arya Mirani) · CIBC Hackathon build phase.

One customer view and a Next Best Action, with reasons, for collections agents. Built on the Maple Bank synthetic dataset.

- Design: [`TooManyCooks_SystemDesign.pdf`](TooManyCooks_SystemDesign.pdf)
- Build plan and work split: [`PLAN.md`](PLAN.md)

## Setup

```bash
uv sync
cp .env.example .env   # add ANTHROPIC_API_KEY
uv run hf download nuxsh/maple-collections-hackathon --repo-type dataset --local-dir maple_data --exclude "maple_collections_voice.zip"
cd maple_data && unzip maple_collections_release.zip
```

## Running

_TBD as layers land._

## What changed from the design

See `PLAN.md` §10 (moves here at the end).

## AI tools used

_Filled in at the end._

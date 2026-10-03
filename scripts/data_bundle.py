"""Publish and fetch the prebuilt derived data (data/) as GitHub Release assets.

The raw dataset is public on HuggingFace and is downloaded by `make data-raw`. Everything under data/ is
derived from it and can be rebuilt with `make rebuild` (~25 min on an 8 GB laptop). To skip the rebuild,
teammates pull the prebuilt bundle published here.

    uv run python scripts/data_bundle.py pack                # data/ -> dist/bundle/*.tar parts + manifest
    uv run python scripts/data_bundle.py push                # upload parts to release `data-v1` (manifest last)
    uv run python scripts/data_bundle.py pull                # download + verify + extract into data/
    uv run python scripts/data_bundle.py status              # what the release holds

Groups are uploaded in priority order (gold/identity first, then silver). The manifest is uploaded last,
so its presence means the release is complete; `pull --partial` takes whatever groups are there.
Release assets have no storage or bandwidth quota (unlike Git LFS), and stay private with the repo.
Requires the GitHub CLI (`gh auth login`) with access to the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
DIST = REPO / "dist" / "bundle"
TAG = "data-v1"
PART_BYTES = 1_900_000_000  # GitHub release assets must be < 2 GiB

# group name -> paths under data/ (priority order: what teammates need first)
GROUPS: dict[str, list[str]] = {
    "gold": ["gold"],
    "identity": ["identity"],
    "dq": ["dq", "quarantine"],
    "silver": ["silver"],
}
EXCLUDE = ("_sample_",)


def _files(group: str) -> list[Path]:
    out = []
    for sub in GROUPS[group]:
        root = DATA / sub
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and not any(x in str(p) for x in EXCLUDE):
                out.append(p)
    return out


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pack() -> None:
    DIST.mkdir(parents=True, exist_ok=True)
    for old in DIST.glob("*"):
        old.unlink()
    manifest: dict = {"tag": TAG, "groups": {}}
    for group in GROUPS:
        files = _files(group)
        parts, cur, size = [], [], 0
        for f in files:
            s = f.stat().st_size
            if cur and size + s > PART_BYTES:
                parts.append(cur)
                cur, size = [], 0
            cur.append(f)
            size += s
        if cur:
            parts.append(cur)
        names = []
        for i, chunk in enumerate(parts):
            name = f"{group}.part{i:02d}.tar"
            with tarfile.open(DIST / name, "w") as tar:
                for f in chunk:
                    tar.add(f, arcname=str(f.relative_to(DATA)))
            names.append({"name": name, "sha256": _sha256(DIST / name), "bytes": (DIST / name).stat().st_size})
            print(f"packed {name}: {len(chunk)} files, {names[-1]['bytes'] / 1e6:.0f} MB")
        manifest["groups"][group] = names
    (DIST / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest written: {DIST / 'manifest.json'}")


def _gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], cwd=REPO, text=True, capture_output=True, check=check)


def _release_assets() -> set[str]:
    r = _gh("release", "view", TAG, "--json", "assets", check=False)
    if r.returncode != 0:
        return set()
    return {a["name"] for a in json.loads(r.stdout)["assets"]}


def push() -> None:
    manifest = json.loads((DIST / "manifest.json").read_text())
    if _gh("release", "view", TAG, check=False).returncode != 0:
        _gh("release", "create", TAG, "--title", "Prebuilt data (derived from the public Maple dataset)",
            "--notes", "Derived data under data/: gold, identity, dq/quarantine, silver. "
            "Fetch with `make data-pull`. Rebuild from raw with `make rebuild`.")
    have = _release_assets()
    for group, parts in manifest["groups"].items():
        for p in parts:
            if p["name"] in have:
                print(f"skip {p['name']} (already uploaded)")
                continue
            print(f"uploading {p['name']} ({p['bytes'] / 1e6:.0f} MB) ...", flush=True)
            _gh("release", "upload", TAG, str(DIST / p["name"]), "--clobber")
        # a per-group marker so partial pulls know the group is complete
        marker = DIST / f"{group}.complete.json"
        marker.write_text(json.dumps(parts))
        _gh("release", "upload", TAG, str(marker), "--clobber")
        print(f"group {group} complete", flush=True)
    _gh("release", "upload", TAG, str(DIST / "manifest.json"), "--clobber")
    print("release complete")


def pull(partial: bool) -> int:
    assets = _release_assets()
    if not assets:
        print(f"release {TAG} not found (or no gh access); run `make rebuild` instead", file=sys.stderr)
        return 1
    complete = [g for g in GROUPS if f"{g}.complete.json" in assets]
    if "manifest.json" not in assets and not partial:
        print(f"release {TAG} is still uploading (complete groups: {complete}); "
              "use `pull --partial` or `make rebuild`", file=sys.stderr)
        return 2
    tmp = REPO / "dist" / "pull"
    tmp.mkdir(parents=True, exist_ok=True)
    for group in complete:
        _gh("release", "download", TAG, "-p", f"{group}.complete.json", "-D", str(tmp), "--clobber")
        parts = json.loads((tmp / f"{group}.complete.json").read_text())
        for p in parts:
            dest = tmp / p["name"]
            if not (dest.exists() and _sha256(dest) == p["sha256"]):
                print(f"downloading {p['name']} ({p['bytes'] / 1e6:.0f} MB) ...", flush=True)
                _gh("release", "download", TAG, "-p", p["name"], "-D", str(tmp), "--clobber")
                if _sha256(dest) != p["sha256"]:
                    raise SystemExit(f"checksum mismatch for {p['name']}")
            with tarfile.open(dest) as tar:
                tar.extractall(DATA, filter="data")
            dest.unlink()
        print(f"extracted group {group}")
    missing = [g for g in GROUPS if g not in complete]
    if missing:
        print(f"not in release yet: {missing}; build them with `make rebuild`")
    return 0


def status() -> None:
    assets = _release_assets()
    print(f"release {TAG}: {'complete' if 'manifest.json' in assets else 'incomplete or missing'}")
    for g in GROUPS:
        print(f"  {g:9s} {'ready' if f'{g}.complete.json' in assets else 'not uploaded'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pack", "push", "pull", "status"])
    ap.add_argument("--partial", action="store_true", help="pull: take complete groups even if upload unfinished")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack()
    elif a.cmd == "push":
        push()
    elif a.cmd == "pull":
        sys.exit(pull(a.partial))
    else:
        status()


if __name__ == "__main__":
    main()

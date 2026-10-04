"""Publish and fetch the prebuilt derived data (data/) as GitHub Release assets.

The raw dataset is public on HuggingFace and is downloaded by `make data-raw`. Everything under data/ is
derived from it and can be rebuilt with `make rebuild` (~25 min on an 8 GB laptop). To skip the rebuild,
teammates pull the prebuilt bundle published here.

    uv run python scripts/data_bundle.py pack                # data/ -> dist/bundle/*.tar parts + manifest
    uv run python scripts/data_bundle.py push                # upload parts to release `data-v1` (manifest last)
    uv run python scripts/data_bundle.py pull                # download + verify + extract into data/
    uv run python scripts/data_bundle.py status              # what the release holds

Groups are uploaded in priority order (gold, identity, dq). Silver (~3 GB) is not published: `make bootstrap`
rebuilds it locally from raw with `make bronze silver` (~10 min, deterministic). The manifest is uploaded last,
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
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
DIST = REPO / "dist" / "bundle"
TAG = "data-v1"
CHUNK_BYTES = 48 * 1024 * 1024  # small chunks: a flaky link only ever re-sends one chunk (assets must be < 2 GiB)

# group name -> paths under data/ (priority order: what teammates need first)
GROUPS: dict[str, list[str]] = {
    "gold": ["gold"],
    "identity": ["identity"],
    "dq": ["dq", "quarantine"],
}
# Not published (too slow to upload, ~3 GB): rebuilt locally from raw, deterministically, in ~10 min.
# Silver uses fixed rules only (dedupe ties broken on the unique contact_id), so every rebuild is identical.
LOCAL_BUILD = {"silver": "make bronze silver"}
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
    """One tar per group, split into CHUNK_BYTES chunks (`<group>.tar.000`, ...) with checksums."""
    DIST.mkdir(parents=True, exist_ok=True)
    for old in DIST.glob("*"):
        old.unlink()
    manifest: dict = {"tag": TAG, "groups": {}}
    for group in GROUPS:
        tar_path = DIST / f"{group}.tar"
        files = _files(group)
        with tarfile.open(tar_path, "w") as tar:
            for f in files:
                tar.add(f, arcname=str(f.relative_to(DATA)))
        entry = {"tar_sha256": _sha256(tar_path), "tar_bytes": tar_path.stat().st_size, "chunks": []}
        with tar_path.open("rb") as src:
            for i, block in enumerate(iter(lambda: src.read(CHUNK_BYTES), b"")):
                name = f"{group}-{entry['tar_sha256'][:10]}.tar.{i:03d}"
                (DIST / name).write_bytes(block)
                entry["chunks"].append({"name": name, "sha256": hashlib.sha256(block).hexdigest(), "bytes": len(block)})
        tar_path.unlink()
        manifest["groups"][group] = entry
        print(f"packed {group}: {len(files)} files, {entry['tar_bytes'] / 1e6:.0f} MB in {len(entry['chunks'])} chunks")
    (DIST / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest written: {DIST / 'manifest.json'}")


def _gh(*args: str, check: bool = True, retries: int = 1) -> subprocess.CompletedProcess:
    for attempt in range(1, retries + 1):
        r = subprocess.run(["gh", *args], cwd=REPO, text=True, capture_output=True)
        if r.returncode == 0 or not check:
            return r
        print(f"gh {' '.join(args[:2])} failed (attempt {attempt}/{retries}): {r.stderr.strip()[:300]}", flush=True)
        if attempt < retries:
            time.sleep(min(60, 10 * attempt))
    raise SystemExit(f"gh {' '.join(args)} failed after {retries} attempts")


def _release_assets() -> set[str]:
    r = _gh("release", "view", TAG, "--json", "assets", check=False)
    if r.returncode != 0:
        return set()
    return {a["name"] for a in json.loads(r.stdout)["assets"]}


def push() -> None:
    manifest = json.loads((DIST / "manifest.json").read_text())
    if _gh("release", "view", TAG, check=False).returncode != 0:
        _gh("release", "create", TAG, "--title", "Prebuilt data (derived from the public Maple dataset)",
            "--notes", "Derived data under data/: gold, identity, dq/quarantine (silver is rebuilt locally). "
            "Fetch with `make data-pull`. Rebuild from raw with `make rebuild`.")
    have = _release_assets()
    manifest["groups"] = {g: v for g, v in manifest["groups"].items() if g in GROUPS}
    (DIST / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tmp = REPO / "dist" / "published"
    tmp.mkdir(parents=True, exist_ok=True)
    for group, entry in manifest["groups"].items():
        if f"{group}.complete.json" in have:
            _gh("release", "download", TAG, "-p", f"{group}.complete.json", "-D", str(tmp), "--clobber", retries=3)
            published = json.loads((tmp / f"{group}.complete.json").read_text())
            if published.get("tar_sha256") == entry["tar_sha256"]:
                print(f"{group}: unchanged, skipping upload", flush=True)
                continue
        n = len(entry["chunks"])
        for i, p in enumerate(entry["chunks"], 1):
            if p["name"] in have:
                continue
            print(f"uploading {p['name']} ({i}/{n}, {p['bytes'] / 1e6:.0f} MB) ...", flush=True)
            _gh("release", "upload", TAG, str(DIST / p["name"]), "--clobber", retries=40)
        # a per-group marker so partial pulls know the group is complete
        marker = DIST / f"{group}.complete.json"
        marker.write_text(json.dumps(entry))
        _gh("release", "upload", TAG, str(marker), "--clobber", retries=10)
        keep = {p["name"] for p in entry["chunks"]}
        for old in sorted(a for a in _release_assets() if a.startswith((f"{group}.tar.", f"{group}-")) and a not in keep):
            _gh("release", "delete-asset", TAG, old, "--yes", check=False)  # superseded chunks of this group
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
        entry = json.loads((tmp / f"{group}.complete.json").read_text())
        stamp = DATA / f".bundle_{group}.sha256"
        if stamp.exists() and stamp.read_text().strip() == entry["tar_sha256"]:
            print(f"{group}: already up to date")
            continue
        print(f"downloading {group} ({entry['tar_bytes'] / 1e6:.0f} MB, {len(entry['chunks'])} chunks) ...", flush=True)
        for i, p in enumerate(entry["chunks"], 1):
            chunk = tmp / p["name"]
            for _ in range(8):  # verify every chunk; re-fetch partial/corrupt ones (flaky networks)
                if chunk.exists() and _sha256(chunk) == p["sha256"]:
                    break
                chunk.unlink(missing_ok=True)
                _gh("release", "download", TAG, "-p", p["name"], "-D", str(tmp), "--clobber", retries=5)
            if not (chunk.exists() and _sha256(chunk) == p["sha256"]):
                raise SystemExit(f"could not fetch a valid {p['name']}; re-run `make data-pull`")
            print(f"  {p['name']} ok ({i}/{len(entry['chunks'])})", flush=True)
        tar_path = tmp / f"{group}.tar"
        with tar_path.open("wb") as out:
            for p in entry["chunks"]:
                out.write((tmp / p["name"]).read_bytes())
        if _sha256(tar_path) != entry["tar_sha256"]:
            raise SystemExit(f"checksum mismatch for {group}.tar; re-run `make data-pull`")
        with tarfile.open(tar_path) as tar:
            tar.extractall(DATA, filter="data")
        tar_path.unlink()
        for p in entry["chunks"]:
            (tmp / p["name"]).unlink()
        stamp.write_text(entry["tar_sha256"])
        print(f"extracted group {group}")
    missing = [g for g in GROUPS if g not in complete]
    if missing:
        print(f"not in release yet: {missing}; build them with `make rebuild`")
    for g, cmd in LOCAL_BUILD.items():
        print(f"{g} is not published; build it locally with `{cmd}` (`make bootstrap` does this)")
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

"""Build a run kit: the actor and the DeckLogic data files a driver reads, from one pin.

A driver needs four files that used to be picked out of a DeckLogic checkout by hand:
the actor binary, the FRA card pack and two deck lists. This script builds all four
from the simulator commit pinned in Cargo.toml and records what it built.

    python kit.py build [--out DIR]
        cargo build --release, then copy the actor and the data files into
        DIR (default kits/<sim rev>-<MagicLP commit>). The data files come from
        cargo's own checkout of the pinned DeckLogic commit, so they cannot drift
        from the engine and no separate DeckLogic clone is needed. Writes
        manifest.json: both commits, a sha256 per file, and a fingerprint (the
        sha256 of a small fixed-seed imitation shard, which is the same on every
        machine for one engine and one actor source).

    python kit.py data --decklogic CLONE MANIFEST
        Check a manifest's data files against a DeckLogic clone at the pinned
        commit (git show, no build). Run it wherever the clone lives.

    python kit.py same MANIFEST MANIFEST
        Check that two kits agree on the commits, the data files and the
        fingerprint. The binaries differ by platform and are not compared.

The kit keeps the layout of a DeckLogic checkout, so a driver takes it as `repo`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
EXE = ".exe" if os.name == "nt" else ""
# Where drivers look for the actor (the path it had as a DeckLogic example).
ACTOR = "target/release/examples/mlp_actor.exe"
DATA = (
    "etl/sim/sim_FRA.json.gz",
    "docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json",
    "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json",
)
FINGERPRINT = {"teacher": "deep-format-v20", "knowledge": "format-pool-v1", "games": 4, "seed": 1,
               "pack": DATA[0], "decks": DATA[1]}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def output(*command: str, cwd: Path = ROOT) -> str:
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def simulator(metadata: dict) -> tuple[str, Path]:
    """The pinned commit and the root of cargo's checkout of it, from `cargo metadata`."""
    found = [p for p in metadata["packages"] if p["name"] == "decklogic-sim"]
    if len(found) != 1 or "#" not in (found[0].get("source") or ""):
        raise RuntimeError("decklogic-sim is not a single git dependency pinned by commit")
    rev = found[0]["source"].rsplit("#", 1)[1]
    for folder in Path(found[0]["manifest_path"]).parents:
        if (folder / DATA[0]).exists():
            return rev, folder
    raise RuntimeError(f"no {DATA[0]} above {found[0]['manifest_path']}")


def fingerprint(actor: Path, kit: Path) -> str:
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) / "shard"
        subprocess.run([str(actor), "imitate", "--pack", str(kit / FINGERPRINT["pack"]),
                        "--decks", str(kit / FINGERPRINT["decks"]), "--teacher", FINGERPRINT["teacher"],
                        "--knowledge", FINGERPRINT["knowledge"], "--games", str(FINGERPRINT["games"]),
                        "--seed", str(FINGERPRINT["seed"]), "--workers", "1", "--out", str(out)], check=True)
        return digest(out.with_suffix(".bin").read_bytes())


def build(out: Path | None, jobs: int | None) -> Path:
    if output("git", "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("the MagicLP checkout has uncommitted changes; a kit names one commit")
    commit = output("git", "rev-parse", "HEAD")
    subprocess.run(["cargo", "build", "--release", "--locked", *(["-j", str(jobs)] if jobs else [])],
                   cwd=ROOT, check=True)
    metadata = json.loads(output("cargo", "metadata", "--format-version", "1", "--locked"))
    rev, source = simulator(metadata)
    kit = out or ROOT / "kits" / f"{rev[:9]}-{commit[:9]}"
    files = {}
    for name, origin in [(ACTOR, Path(metadata["target_directory"]) / "release" / f"mlp_actor{EXE}"),
                         *((name, source / name) for name in DATA)]:
        (kit / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, kit / name)
        files[name] = digest((kit / name).read_bytes())
    os.chmod(kit / ACTOR, 0o755)
    manifest = {"magiclp": commit, "simulator": rev, "rustc": output("rustc", "--version"),
                "platform": sys.platform, "files": files, "fingerprint_job": FINGERPRINT,
                "fingerprint": fingerprint(kit / ACTOR, kit)}
    (kit / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return kit


def data_differences(manifest: dict, show) -> list[str]:
    """`show(rev, name)` returns the file's bytes at that commit."""
    return [name for name in DATA if digest(show(manifest["simulator"], name)) != manifest["files"].get(name)]


def differences(a: dict, b: dict) -> list[str]:
    out = [key for key in ("magiclp", "simulator", "fingerprint_job", "fingerprint") if a.get(key) != b.get(key)]
    return out + [name for name in DATA if a["files"].get(name) != b["files"].get(name)]


def load(path: str) -> dict:
    target = Path(path)
    return json.loads((target / "manifest.json" if target.is_dir() else target).read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("build")
    one.add_argument("--out", type=Path)
    one.add_argument("--jobs", type=int)
    two = commands.add_parser("data")
    two.add_argument("--decklogic", type=Path, required=True)
    two.add_argument("manifest")
    three = commands.add_parser("same")
    three.add_argument("manifests", nargs=2)
    args = parser.parse_args()
    if args.command == "build":
        kit = build(args.out, args.jobs)
        print(f"{kit}\n{(kit / 'manifest.json').read_text()}", end="")
        return 0
    if args.command == "data":
        show = lambda rev, name: subprocess.run(["git", "show", f"{rev}:{name}"], cwd=args.decklogic,
                                                check=True, capture_output=True).stdout
        wrong = data_differences(load(args.manifest), show)
    else:
        wrong = differences(*map(load, args.manifests))
    print("differs: " + ", ".join(wrong) if wrong else "same")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())

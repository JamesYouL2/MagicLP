"""Engine cycle: move MagicLP to a newer DeckLogic, then baseline and retrain it on the box. Run locally.

    python engine_cycle.py bump [--rev REV] [--build box]   pin DeckLogic main (or REV), port the actor, check, commit, kit
    python engine_cycle.py kit [--build box]    build and check HEAD's kit on the current pin (after an actor change)
    python engine_cycle.py plan --kit KIT [--kind retrain|exploit|grow|league]   write and commit plans/eNN.json for
                                                the kit (next E, fresh seeds)
    python engine_cycle.py ship PLAN            upload the kit and the committed ml/ to the box; write the run script
    python engine_cycle.py launch PLAN          start the run script (it waits while another driver runs)
    python engine_cycle.py status PLAN          running or not, the log's tail, RESULT.md
    python engine_cycle.py stop PLAN            stop the run (launch resumes it)
    python engine_cycle.py fetch PLAN           copy RESULT.md, summary.json, manifest.json into docs/research/
    python engine_cycle.py promote PLAN         after a retrain verdict win: the best soup becomes the next magiclp-N.bin
    python engine_cycle.py cycle [--rev REV] [--launch]    bump, plan, ship (and launch)

bump ports the actor by a three-way merge per file: DeckLogic keeps its own copy of the actor and updates it
when the engine's questions and actions change, so the base is DeckLogic's copy at the old pin, theirs is
DeckLogic's copy at the new pin, and ours is MagicLP's. A conflict, a failed build, a changed encoding, or
a changed card list stops before anything is committed and leaves the tree for a person to finish. Then
kit.py builds the kit and check_actor.py checks the Rust actor against the torch net on it.

plan reads the engine and the seated Deep from the kit's actor, the incumbent (the highest magiclp-N.bin on
the box) and its sha256, and the Deep it was last measured against (the previous plan's, else E21-E23's
deep-format-v21). retrain.py runs the plan on the box. Promotion stays a separate, explicit step; the
README's Results table is updated by hand.

plan --kind exploit or grow writes a plan for train_arms.py instead, on the same kit and incumbent: exploit
trains one arm against the frozen incumbent only (does it have a hole a best response finds?), grow trains
the incumbent as is beside it grown deeper and wider (does size help now?). ship, launch, status, stop and
fetch run whichever driver the plan names; promote takes only retrain plans. league trains the incumbent
against an opponent pool (Deep, itself frozen, every past magiclp-N.bin, every finished exploit plan's nets)
beside a control arm on the plain recipe.

The box drops large TCP segments, so every ssh and scp here goes through mss_proxy.py.
Run with the project venv's python (bump runs check_actor.py, which needs torch).
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import kit as kits  # noqa: E402
import retrain  # noqa: E402
import seeds  # noqa: E402
import train_arms  # noqa: E402

BOX = "boxadmin"
WORK = "/home/james/work"
RUNS = f"{WORK}/runs"
GIT = "/home/james/git"  # the box's bare repos; its git and cargo fetch from these
PY = f"{WORK}/venv/bin/python"
ACTOR_DIR = "src-tauri/sim/examples/mlp_actor"
PIN = re.compile(r'(decklogic-sim = \{ git = "[^"]+", rev = ")([0-9a-f]{40})(")')
LEGACY_DEEP = "deep-format-v21"  # what E21-E23 measured against (train_long.DEEP)
# Any MagicLP driver, train.py run or game batch. Bracketed so pgrep never matches its own command line.
BUSY = "[t]rain[a-z0-9_]*\\.py|[m]lp_actor"
SSH = ["-o", f"ProxyCommand=python3 {HERE / 'mss_proxy.py'} %h %p", "-o", "ConnectTimeout=20"]
DRIVERS = {"retrain": retrain, "train_arms": train_arms}
TESTS = "test_retrain test_seeds test_train_arms"


# ---------- local helpers ----------

def run(*command: str, cwd: Path = ROOT, capture: bool = True) -> str:
    done = subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=capture)
    return done.stdout.strip() if capture else ""


def pinned(text: str) -> str:
    found = PIN.findall(text)
    if len(found) != 1:
        raise RuntimeError("Cargo.toml must pin decklogic-sim by one 40-character rev")
    return found[0][1]


def repin(text: str, rev: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise ValueError(f"not a full commit: {rev}")
    return PIN.sub(lambda m: m.group(1) + rev + m.group(3), text)


def source_url(text: str) -> str:
    return re.search(r'decklogic-sim = \{ git = "([^"]+)"', text).group(1)


def resolve(rev: str, url: str) -> str:
    """A full commit as is; otherwise a branch or tag of DeckLogic, looked up on the remote."""
    if re.fullmatch(r"[0-9a-f]{40}", rev):
        return rev
    lines = run("git", "ls-remote", url, f"refs/heads/{rev}", f"refs/tags/{rev}", f"refs/tags/{rev}^{{}}").splitlines()
    refs = dict(reversed(line.split()) for line in lines)
    found = refs.get(f"refs/tags/{rev}^{{}}") or refs.get(f"refs/tags/{rev}") or refs.get(f"refs/heads/{rev}")
    if not found:
        raise RuntimeError(f"{rev} is neither a full commit nor a branch or tag of {url}")
    return found


def merge_actions(old: set[str], new: set[str], ours: set[str]) -> dict[str, str]:
    """What to do with each of DeckLogic's actor files at the new pin.

    merge: MagicLP has it; three-way merge from DeckLogic's old copy (empty if it had none).
    add: DeckLogic added it since the old pin and MagicLP does not have it.
    skip: DeckLogic had it at the old pin and MagicLP chose not to keep it.
    Files only MagicLP has are its own and are left alone; so are files DeckLogic removed.
    """
    out = {}
    for name in sorted(new):
        out[name] = "merge" if name in ours else ("skip" if name in old else "add")
    return out


def checkout_root() -> tuple[str, Path, Path]:
    """The pinned rev, the root of cargo's checkout of it, and cargo's target directory."""
    meta = json.loads(run("cargo", "metadata", "--format-version", "1"))
    rev, root = kits.simulator(meta)
    return rev, root, Path(meta["target_directory"])


def actor_info(binary: Path, source: Path) -> dict:
    """The actor's encoder report: encoding, engine stamp, seated Deep, pack checksum."""
    return json.loads(run(str(binary), "encoder", "--pack", str(source / kits.DATA[0]), "--decks", str(source / kits.DATA[1])))


def card_ids(source: Path) -> list[int]:
    pack = json.loads(gzip.decompress((source / kits.DATA[0]).read_bytes()))
    return [card["grp_id"] for card in pack["cards"]]


def actor_files(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir() if p.is_file()} if folder.exists() else set()


def commit(paths: list[str], message: str, trailers: list[str]) -> str:
    run("git", "add", *paths)
    run("git", "commit", "-q", "-m", message + ("\n\n" + "\n".join(trailers) if trailers else ""))
    return run("git", "rev-parse", "HEAD")


def engine_stamp(source: Path) -> str:
    """The engine stamp, from DeckLogic's source (for the commit message, before anything is built)."""
    text = (source / "src-tauri/sim/src/version.rs").read_text()
    return re.search(r'pub const ENGINE_VERSION: &str = "([^"]+)";', text).group(1)


def same_encoding(before: dict, after: dict) -> None:
    if after["encoder"] != before["encoder"]:
        changed = sorted(k for k in after["encoder"] if after["encoder"][k] != before["encoder"].get(k))
        raise RuntimeError(f"the encoding changed ({changed}); old nets need widen.py or retraining, not this cycle")


def bump(rev: str | None, trailers: list[str], jobs: int | None = None, where: str = "local") -> Path:
    """Pin DeckLogic at REV (default main), port the actor, check, commit, kit. where="box" builds the kit and
    checks it on the box (for machines short of memory: DeckLogic's lib needs over 3 GB to compile) and copies
    it back; then the encoding is compared after the commit, and a mismatch says to drop the commit."""
    if run("git", "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("uncommitted changes; bump commits, so start from a clean tree")
    cargo = ROOT / "Cargo.toml"
    old = pinned(cargo.read_text())
    new = resolve(rev or "main", source_url(cargo.read_text()))
    if new == old:
        raise RuntimeError(f"already pinned at {old[:9]}")
    j = ["-j", str(jobs)] if jobs else []
    run("cargo", "build", "--release", "--locked", *j, capture=False)  # the old pin: built already, or it was
    _, old_src, target = checkout_root()
    binary = target / "release" / f"mlp_actor{kits.EXE}"
    before, old_ids = actor_info(binary, old_src), card_ids(old_src)

    cargo.write_text(repin(cargo.read_text(), new))
    run("cargo", "update", "-p", "decklogic-sim", capture=False)
    got, new_src, _ = checkout_root()
    if got != new:
        raise RuntimeError(f"cargo resolved {got[:9]}, not {new[:9]}")
    ours_dir, old_dir, new_dir = ROOT / ACTOR_DIR, old_src / ACTOR_DIR, new_src / ACTOR_DIR
    actions = merge_actions(actor_files(old_dir), actor_files(new_dir), actor_files(ours_dir))
    conflicts = []
    for name, action in actions.items():
        if action == "add":
            (ours_dir / name).write_bytes((new_dir / name).read_bytes())
        elif action == "merge":
            with tempfile.NamedTemporaryFile() as empty:
                base = old_dir / name if (old_dir / name).exists() else Path(empty.name)
                code = subprocess.run(["git", "merge-file", "-L", "MagicLP", "-L", f"DeckLogic {old[:9]}",
                                       "-L", f"DeckLogic {new[:9]}", str(ours_dir / name), str(base), str(new_dir / name)]).returncode
            if code:
                conflicts.append(name)
    if conflicts:
        raise RuntimeError(f"merge conflicts in {conflicts} under {ACTOR_DIR}; resolve, build, then commit by hand")
    if card_ids(new_src) != old_ids:
        raise RuntimeError("the pack's card list changed; the nets' card rows no longer line up")
    if where == "local":
        if subprocess.run(["cargo", "build", "--release", *j], cwd=ROOT).returncode:
            raise RuntimeError("the actor does not build on the new pin (or the build was killed: try --build box); "
                               "the merged tree is left for a person to fix or `git checkout -- .`")
        same_encoding(before, actor_info(binary, new_src))

    added = [n for n, a in actions.items() if a == "add"]
    message = (f"engine: DeckLogic {old[:9]} -> {new[:9]} ({before['engine']} -> {engine_stamp(new_src)})\n\n"
               "The actor was merged from DeckLogic's own copy" + (f" (new files: {', '.join(added)})" if added else "")
               + ". Same encoding and card list.")
    commit(["Cargo.toml", "Cargo.lock", ACTOR_DIR], message, trailers)
    if where == "box":
        kit = box_kit(new_src, before, jobs)
    else:
        kit = kits.build(None, jobs)
        with tempfile.TemporaryDirectory() as work:
            run(sys.executable, str(HERE.parent / "check_actor.py"), "--actor", str(kit / kits.ACTOR), "--pack",
                str(kit / kits.DATA[0]), "--decks", str(kit / kits.DATA[1]), "--work", work, capture=False)
    after = actor_info(kit / kits.ACTOR, kit)
    print(json.dumps({"from": old, "to": new, "engine": after["engine"], "deep": after["deep"], "kit": str(kit)}, indent=2))
    return kit


def push(repo: Path, rev: str, url: str, ref: str) -> None:
    env = {**os.environ, "GIT_SSH_COMMAND": "ssh " + " ".join(shlex.quote(a) for a in SSH)}
    for attempt in range(3):
        if subprocess.run(["git", "-C", str(repo), "push", "-q", "-f", url, f"{rev}:{ref}"], env=env).returncode == 0:
            return
    raise RuntimeError(f"git push of {rev[:9]} to {url} failed")


def box_kit(source: Path, before: dict, jobs: int | None, undo: str = "Drop the bump with `git reset --hard HEAD~1`") -> Path:
    """Build HEAD's kit on the box, check it there, copy it to kits/. The box fetches DeckLogic from its own
    bare repo (a git insteadOf), so the pinned commit is pushed there first, and MagicLP's HEAD beside it."""
    head, rev = run("git", "rev-parse", "HEAD"), pinned((ROOT / "Cargo.toml").read_text())
    db = source.parents[2] / "db" / source.parent.name  # cargo's bare clone beside its checkouts
    push(db, rev, f"{BOX}:{GIT}/DeckLogic.git", f"refs/heads/magiclp-pin/{rev[:9]}")
    push(ROOT, head, f"{BOX}:{GIT}/MagicLP.git", f"refs/heads/engine-cycle/{head[:9]}")
    name, build = f"{rev[:9]}-{head[:9]}", f"{WORK}/MagicLP-build"
    there = f"{RUNS}/kits/{name}"
    remote(f"""set -e
export PATH="$HOME/.cargo/bin:$PATH"
[ -d {build}/.git ] || git clone -q {GIT}/MagicLP.git {build}
cd {build}
git fetch -q origin refs/heads/engine-cycle/{head[:9]}
git checkout -q --detach {head}
nice {PY} ml/mlp_selfplay/remote/kit.py build {f'--jobs {jobs}' if jobs else '--jobs 4'} >&2
rm -rf {there} && mkdir -p {RUNS}/kits && cp -r kits/{name} {there}
""")
    after = json.loads(remote(f"{there}/{kits.ACTOR} encoder --pack {there}/{kits.DATA[0]} --decks {there}/{kits.DATA[1]}"))
    try:
        same_encoding(before, after)
    except RuntimeError as e:
        raise RuntimeError(f"{e}. {undo}") from None
    print(remote(f"w=$(mktemp -d); cd {build} && nice {PY} ml/mlp_selfplay/check_actor.py --actor {there}/{kits.ACTOR} "
                 f"--pack {there}/{kits.DATA[0]} --decks {there}/{kits.DATA[1]} --work $w > $w.log 2>&1; s=$?; "
                 "tail -5 $w.log; rm -rf $w $w.log; exit $s"))  # a failed check raises here
    kit = ROOT / "kits" / name
    if kit.exists():
        raise RuntimeError(f"{kit} exists")
    scp("-r", f"{BOX}:{there}", str(kit))
    manifest = json.loads((kit / "manifest.json").read_text())
    if any(kits.digest((kit / f).read_bytes()) != sha for f, sha in manifest["files"].items()):
        raise RuntimeError("downloaded kit differs from its manifest")
    os.chmod(kit / kits.ACTOR, 0o755)
    return kit


def rebuild(jobs: int | None, where: str) -> Path:
    """HEAD's kit on the current pin, checked: for a change to the actor or the Python side between bumps. The
    encoding must match the newest kit already built for this pin."""
    if run("git", "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("uncommitted changes; the kit is built from HEAD")
    rev = pinned((ROOT / "Cargo.toml").read_text())
    found = [p.parent for p in (ROOT / "kits").glob("*/manifest.json")
             if json.loads(p.read_text())["simulator"] == rev and json.loads(p.read_text())["platform"] == sys.platform]
    if not found:
        raise RuntimeError(f"no kit for the pin {rev[:9]} under kits/ to compare the encoding with; use bump")
    previous = max(found, key=lambda p: p.stat().st_mtime)
    before = actor_info(previous / kits.ACTOR, previous)
    if where == "box":
        _, source, _ = checkout_root()
        kit = box_kit(source, before, jobs, undo="Fix the actor change")
    else:
        kit = kits.build(None, jobs)
        same_encoding(before, actor_info(kit / kits.ACTOR, kit))
        with tempfile.TemporaryDirectory() as work:
            run(sys.executable, str(HERE.parent / "check_actor.py"), "--actor", str(kit / kits.ACTOR), "--pack",
                str(kit / kits.DATA[0]), "--decks", str(kit / kits.DATA[1]), "--work", work, capture=False)
    print(json.dumps({"pin": rev, "kit": str(kit), "replaces": previous.name}, indent=2))
    return kit


# ---------- plans ----------

def next_name(box_runs: list[str], docs: list[str], plans: list[str]) -> str:
    numbers = [int(m.group(1)) for text in [*box_runs, *docs, *plans]
               for m in [re.search(r"(?:^|magiclp-)e(\d+)(?:$|[-.])", text)] if m]
    return f"E{max(numbers, default=0) + 1}"


def latest_magiclp(names: list[str]) -> str:
    found = [(int(m.group(1)), n) for n in names for m in [re.fullmatch(r"magiclp-(\d+)\.bin", n)] if m]
    if not found:
        raise RuntimeError("no magiclp-N.bin on the box")
    return max(found)[1]


def previous_deep(current: str, plans: Path = seeds.PLANS) -> str:
    """The Deep the newest earlier plan measured against, skipping plans already on `current` (a baseline run
    on the new kit before its retrain names the new Deep)."""
    done = sorted(plans.glob("e*.json"), key=lambda p: int(re.sub(r"\D", "", p.stem))) if plans.exists() else []
    deeps = [json.loads(p.read_text())["deep"] for p in done]
    return next((d for d in reversed(deeps) if d != current), LEGACY_DEEP)


def make_plan(name: str, kit_manifest: dict, info: dict, incumbent: dict, old_deep: str, marks: int,
              fresh: list[int]) -> dict:
    plan = {"name": name, "simulator": kit_manifest["simulator"], "engine": info["engine"], "deep": info["deep"],
            "old_deep": old_deep, "incumbent": incumbent, "marks": marks, "track": [770_000_000, 780_000_000],
            "fresh": fresh, **retrain.DEFAULTS}
    if max(plan["pairs"], plan["track_pairs"], plan["verdict_pairs"]) > seeds.MAX_PAIRS:
        raise ValueError("more deals per seed than the seed spacing allows")
    return plan


TRACK = [770_000_000, 780_000_000]
GROW = {"control": {}, "depth3": {"sizes": {"depth": 3}}, "wide": {"sizes": {"obj": 256, "trunk": 1024, "head": 512}}}
KIND_MARKS = {"retrain": 16, "exploit": 8, "grow": 8, "league": 8}
ARMS_KINDS = ("exploit", "grow", "league")  # the kinds train_arms.py runs
LEAGUE_FRAC = 0.5  # the league's share of games for its partners while all are hard (E21's one Deep: 0.3)


def make_arms_plan(kind: str, name: str, kit_manifest: dict, info: dict, incumbent: dict, marks: int,
                   fresh: list[int], pool: list[dict] = (), exploiters: list[dict] = ()) -> dict:
    """A train_arms plan. exploit: a best response to the frozen incumbent, trained against nothing else and
    judged against it. grow: E17's question again on the current incumbent: the same recipe at its own size,
    one more trunk layer, and wider layers, each grown from it so all start level. league: the recipe with an
    opponent pool (Deep, the incumbent, the past MagicLPs in `pool`, the `exploiters`) beside a control arm with
    Deep alone, so a win over the incumbent is not just more of the recipe."""
    inc = incumbent["name"]
    if kind == "exploit":
        arms = {"exploit": {"partners": ["incumbent"], "gauntlet_frac": 1, "gauntlet_floor": 1}}
        compare, describe = [["exploit", "incumbent"]], [["exploit", "deep"]]
        title = f"an exploiter of {inc}"
        notes = [f"Every training game is against {inc}, frozen and playing its top move, as in the reports. "
                 "E12's reading: above 0.55 is a large hole, above 0.60 an exploitable one; either way the exploiter "
                 "joins the opponent pool of the next league run. Its score against Deep says what it gave up."]
    elif kind == "league":
        if not pool and not exploiters:
            raise ValueError("a league needs past nets or exploiters beside Deep and the incumbent")
        arms = {"league": {"partners": ["deep", "incumbent", *pool, *exploiters], "gauntlet_frac": LEAGUE_FRAC},
                "control": {}}
        compare = [["league", "incumbent"], ["league", "control"]]
        describe = ([["control", "incumbent"], ["league", "deep"], ["control", "deep"]]
                    + [[a, x["name"]] for x in exploiters for a in ("league", "control")])
        title = f"{inc} trained against an opponent league"
        notes = [f"The league arm seats a partner in {LEAGUE_FRAC:.0%} of games while all are hard, each weighted by "
                 "how hard it still is (a beaten one at the floor 0.2), and plays itself or its own snapshots otherwise. "
                 "Partners: " + ", ".join(["Deep", inc, *[x["name"] for x in [*pool, *exploiters]]]) + ". "
                 "The control arm is the retrain recipe from the same start. Against an exploiter, higher than the "
                 "incumbent scored means the league closed the hole."]
    elif kind == "grow":
        arms = GROW
        compare = [["depth3", "control"], ["wide", "control"]]
        describe = [[a, "incumbent"] for a in arms] + [[a, "deep"] for a in arms]
        title = f"{inc} grown deeper and wider against itself retrained"
        notes = ["E17 grew MagicLP-1 the same way. The question is whether size pays at the same number of updates; "
                 "the wide arm is the slowest, so it also costs the most per mark."]
    else:
        raise ValueError(f"unknown kind {kind}")
    plan = {"name": name, "driver": train_arms.DRIVER, "kind": kind, "title": title,
            "simulator": kit_manifest["simulator"], "engine": info["engine"], "deep": info["deep"],
            "incumbent": incumbent, "marks": marks, "track": TRACK, "fresh": fresh, **retrain.DEFAULTS,
            "arms": arms, "compare": compare, "describe": describe, "notes": notes}
    if max(plan["pairs"], plan["track_pairs"], plan["verdict_pairs"]) > seeds.MAX_PAIRS:
        raise ValueError("more deals per seed than the seed spacing allows")
    return plan


def league_partners(incumbent_path: str, plans: Path = seeds.PLANS) -> tuple[list[dict], list[dict]]:
    """Every magiclp-N.bin on the box but the incumbent, and the final net of every arm of every finished
    exploit plan, as partner nets with their sha256."""
    names = remote(f"ls {RUNS}/magiclp").split()
    pool = [{"name": f"magiclp{n}", "path": f"magiclp/magiclp-{n}.bin"}
            for n in sorted(int(m.group(1)) for x in names for m in [re.fullmatch(r"magiclp-(\d+)\.bin", x)] if m)
            if f"magiclp/magiclp-{n}.bin" != incumbent_path]
    exploiters = []
    for path in sorted(plans.glob("*.json")) if plans.exists() else []:
        body = json.loads(path.read_text())
        if body.get("kind") != "exploit":
            continue
        summary = json.loads(remote(f"cat {RUNS}/{tag(body)}/summary.json"))
        if "nets" not in summary:
            raise RuntimeError(f"{body['name']} has not finished; plan the league after it")
        for arm, net in summary["nets"].items():
            exploiters.append({"name": f"{tag(body)}{arm}", "path": str(Path(net["path"]).relative_to(RUNS)),
                               "sha256": net["sha256"]})
    shas = remote("cd " + RUNS + " && sha256sum " + " ".join(shlex.quote(x["path"]) for x in pool)).splitlines() if pool else []
    for x, line in zip(pool, shas):
        x["sha256"] = line.split()[0]
    return pool, exploiters


def plan(kit: Path, name: str | None, marks: int | None, incumbent: str | None, trailers: list[str],
         dry_run: bool = False, kind: str = "retrain") -> Path | None:
    manifest = json.loads((kit / "manifest.json").read_text())
    info = actor_info(kit / kits.ACTOR, kit)
    listing = remote(f"ls {RUNS}; echo ==; ls {RUNS}/magiclp").split("==")
    path = incumbent or "magiclp/" + latest_magiclp(listing[1].split())
    sha = remote(f"sha256sum {shlex.quote(f'{RUNS}/{path}')}").split()[0]
    label = re.sub(r"[^a-z0-9]", "", Path(path).stem.lower())
    docs = [p.name for p in (ROOT / "docs/research").iterdir()]
    plans = [p.name for p in seeds.PLANS.glob("*.json")] if seeds.PLANS.exists() else []
    name = name or next_name(listing[0].split(), docs, plans)
    marks = marks or KIND_MARKS[kind]
    inc = {"name": label, "path": path, "sha256": sha}
    if kind == "retrain":
        body = make_plan(name, manifest, info, inc, previous_deep(info["deep"]), marks, seeds.allocate(2))
        title = f"{label} on {info['engine']} against {info['deep']}"
    else:
        pool, exploiters = league_partners(path) if kind == "league" else ([], [])
        body = make_arms_plan(kind, name, manifest, info, inc, marks, seeds.allocate(2), pool, exploiters)
        title = body["title"]
    out = seeds.PLANS / f"{name.lower()}.json"
    if dry_run:
        print(json.dumps(body, indent=2))
        return None
    if out.exists():
        raise RuntimeError(f"{out} exists")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(body, indent=2) + "\n")
    load_plan(out)
    commit([str(out)], f"research(mlp): {name} plan: {title}", trailers)
    print(out.read_text(), end="")
    return out


# ---------- the box ----------

def remote(script: str, tries: int = 3) -> str:
    """Run a bash script on the box (sent on stdin, so no quoting) and return its stdout. ssh's own failures
    (exit 255) are retried; the script's are not."""
    for attempt in range(tries):
        done = subprocess.run(["ssh", *SSH, BOX, "bash -s"], input=script, text=True, capture_output=True)
        if done.returncode != 255:
            break
    if done.returncode:
        raise RuntimeError(f"box script failed ({done.returncode}): {done.stderr.strip()[-2000:]}\n{done.stdout.strip()[-2000:]}")
    return done.stdout.strip()


def scp(*args: str) -> None:
    for attempt in range(3):
        if subprocess.run(["scp", "-q", *SSH, *args]).returncode == 0:
            return
    raise RuntimeError(f"scp {' '.join(args)} failed")


def tag(plan_body: dict) -> str:
    return plan_body["name"].lower()


def driver(plan_body: dict) -> str:
    return plan_body.get("driver", "retrain")


def load_plan(path: Path) -> dict:
    """The plan, loaded and checked by the driver it names."""
    name = json.loads(Path(path).read_text()).get("driver", "retrain")
    if name not in DRIVERS:
        raise ValueError(f"no driver {name}")
    return DRIVERS[name].load_plan(path)


def running(plan_body: dict) -> str:
    """pgrep's pattern for the plan's driver process, bracketed so it never matches itself."""
    d, e = driver(plan_body), tag(plan_body)
    return f"[{d[0]}]{d[1:]}\\.py --plan plans/{e}\\.json"


def run_script(plan_body: dict, kit_name: str) -> str:
    e = tag(plan_body)
    deploy = f"{WORK}/MagicLP-{e}/ml/mlp_selfplay/remote"
    return "\n".join([
        "#!/bin/sh",
        f"# {plan_body['name']} ({plan_body.get('kind', 'engine cycle')}): start or resume. Waits while another MagicLP driver or game batch",
        f"# runs, then hands over to {driver(plan_body)}.py. Launched by engine_cycle.py launch; rerun it the same way to resume.",
        f"while pgrep -f '{BUSY}' >/dev/null; do sleep 300; done",
        f"cd {deploy}",
        f"exec {PY} -u {driver(plan_body)}.py --plan plans/{e}.json --kit {RUNS}/kits/{kit_name} --runs {RUNS} --root {RUNS}/{e}",
        ""])


def find_kit(plan_body: dict) -> Path:
    found = [p for p in (ROOT / "kits").glob("*/manifest.json")
             if json.loads(p.read_text())["simulator"] == plan_body["simulator"] and json.loads(p.read_text())["platform"] == "linux"]
    if not found:
        raise RuntimeError(f"no linux kit for simulator {plan_body['simulator'][:9]} under kits/")
    return max(found, key=lambda p: p.stat().st_mtime).parent


def ship(plan_path: Path) -> None:
    body = load_plan(plan_path)
    e, kit = tag(body), find_kit(body)
    rel = plan_path.resolve().relative_to(ROOT)
    if run("git", "status", "--porcelain", "--untracked-files=no") or not run("git", "ls-files", str(rel)):
        raise RuntimeError("commit the plan and all changes first; the box gets HEAD")
    manifest = json.loads((kit / "manifest.json").read_text())
    want = {**manifest["files"], "manifest.json": kits.digest((kit / "manifest.json").read_bytes())}
    check = "cd {d} && sha256sum " + " ".join(shlex.quote(n) for n in want)
    there = f"{RUNS}/kits/{kit.name}"
    have = remote(f"[ -d {there} ] && ({check.format(d=there)}) || true")
    if dict(reversed(line.split(None, 1)) for line in have.splitlines()) != want:
        remote(f"rm -rf {there}.tmp")
        scp("-r", str(kit), f"{BOX}:{there}.tmp")
        got = dict(reversed(line.split(None, 1)) for line in remote(check.format(d=f"{there}.tmp")).splitlines())
        if got != want:
            raise RuntimeError("kit upload does not match its manifest")
        remote(f"rm -rf {there} && mv {there}.tmp {there}")
    print(f"kit {kit.name} on the box")

    # the incumbent must already be there
    nets = {"incumbent": body["incumbent"], **(train_arms.partner_nets(body) if driver(body) == train_arms.DRIVER else {})}
    for who, net in nets.items():
        sha = remote(f"sha256sum {shlex.quote(RUNS + '/' + net['path'])}").split()[0]
        if sha != net["sha256"]:
            raise RuntimeError(f"the box's {who} ({net['path']}) is not the plan's")

    deploy = f"{WORK}/MagicLP-{e}"
    files = run("git", "ls-files", "ml").split()
    local = {f: kits.digest((ROOT / f).read_bytes()) for f in files}
    have = remote(f"cd {deploy} 2>/dev/null && sha256sum {' '.join(files)} 2>/dev/null || true")
    got = dict(reversed(line.split(None, 1)) for line in have.splitlines())
    if got and got != local:
        raise RuntimeError(f"{deploy} exists with other code; a run's code is frozen, so use a new plan")
    if not got:
        with tempfile.TemporaryDirectory() as tmp:
            tgz = Path(tmp) / f"{e}.tgz"
            run("git", "archive", "-o", str(tgz), "HEAD", "ml")
            scp(str(tgz), f"{BOX}:{deploy}.tgz")
        remote(f"mkdir -p {deploy} && tar xzf {deploy}.tgz -C {deploy} && rm {deploy}.tgz")
        got = dict(reversed(line.split(None, 1)) for line in remote(f"cd {deploy} && sha256sum {' '.join(files)}").splitlines())
        if got != local:
            raise RuntimeError("deployed code does not match HEAD")
        out = remote(f"cd {deploy}/ml/mlp_selfplay/remote && {PY} -m unittest -q {TESTS} 2>&1 | tail -1")
        if out != "OK":
            raise RuntimeError(f"tests on the box: {out}")
    print(f"code at {deploy}")
    script = run_script(body, kit.name)
    remote(f"cat > {RUNS}/{e}-run.sh <<'EOF'\n{script}EOF\nchmod +x {RUNS}/{e}-run.sh")
    print(f"run script {RUNS}/{e}-run.sh\n\n{script}")


def state(body: dict) -> str:
    e = tag(body)
    return remote(f"if pgrep -f '{running(body)}' >/dev/null; then echo running; "
                  f"elif pgrep -f '[{e[0]}]{e[1:]}-run\\.sh' >/dev/null; then echo waiting; else echo stopped; fi")


def launch(plan_path: Path) -> None:
    body = load_plan(plan_path)
    e = tag(body)
    now = state(body)
    if now != "stopped":
        print(f"{body['name']} is already {now}")
        return
    remote(f"setsid nohup sh {RUNS}/{e}-run.sh >> {RUNS}/{e}-driver.log 2>&1 < /dev/null &")
    print(f"{body['name']}: {state(body)} (log {RUNS}/{e}-driver.log)")


def status(plan_path: Path) -> None:
    body = load_plan(plan_path)
    e = tag(body)
    print(state(body))
    print(remote(f"tail -3 {RUNS}/{e}-driver.log 2>/dev/null || echo 'no log yet'; echo; "
                 f"cat {RUNS}/{e}/RESULT.md 2>/dev/null || true"))


def stop(plan_path: Path) -> None:
    """Stop the run: its process group (launch starts it in its own session), so train.py and the game batches
    go too. launch resumes it: finished reports and snapshots are kept."""
    body = load_plan(plan_path)
    e = tag(body)
    remote(f"for p in $(pgrep -f '{running(body)}|[{e[0]}]{e[1:]}-run\\.sh'); do "
           "kill -- -$(ps -o pgid= $p | tr -d ' ') 2>/dev/null; done; true")
    print(f"{body['name']}: {state(body)}")


def fetch(plan_path: Path) -> Path:
    body = load_plan(plan_path)
    e = tag(body)
    started = remote(f"stat -c %Y {RUNS}/{e}/manifest.json")
    date = datetime.datetime.fromtimestamp(int(started), datetime.timezone.utc).date().isoformat()
    found = sorted((ROOT / "docs/research").glob(f"magiclp-{e}-*"))
    out = found[0] if found else ROOT / "docs/research" / f"magiclp-{e}-{date}"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("RESULT.md", "summary.json", "manifest.json"):
        scp(f"{BOX}:{RUNS}/{e}/{name}", str(out / name))
    print(out)
    return out


def promote(plan_path: Path) -> None:
    if driver(json.loads(Path(plan_path).read_text())) != "retrain":
        raise RuntimeError("promote takes a retrain plan; an arms run's nets are promoted by hand, if at all")
    body = retrain.load_plan(plan_path)
    e = tag(body)
    summary = json.loads(remote(f"cat {RUNS}/{e}/summary.json"))
    verdict = summary.get("verdict", {}).get("incumbent")
    if not verdict or not verdict["wins"]:
        raise RuntimeError(f"{body['name']} has no verdict win over {body['incumbent']['name']}")
    names = remote(f"ls {RUNS}/magiclp").split()
    n = int(re.fullmatch(r"magiclp-(\d+)\.bin", latest_magiclp(names)).group(1)) + 1
    best = summary["best_net"]
    target = f"{RUNS}/magiclp/magiclp-{n}.bin"
    receipt = {"copied_from": {"path": best["path"], "sha256": best["sha256"],
                               "what": f"{body['name']} L_{summary['stopped']['best']} on {body['engine']}"},
               "verdict": verdict, "plan": body["name"]}
    remote(f"set -e; test ! -e {target}; cp -p {shlex.quote(best['path'])} {target}; "
           f"[ \"$(sha256sum {target} | cut -d' ' -f1)\" = {best['sha256']} ]; "
           f"cat > {target}.json <<'EOF'\n{json.dumps(receipt, indent=2)}\nEOF")
    local = ROOT / "runs/magiclp" / f"magiclp-{n}.bin"
    local.parent.mkdir(parents=True, exist_ok=True)
    scp(f"{BOX}:{target}", str(local))
    if kits.digest(local.read_bytes()) != best["sha256"]:
        raise RuntimeError("downloaded net differs")
    print(f"MagicLP-{n} is {body['name']}'s L_{summary['stopped']['best']} ({best['sha256'][:12]}…). "
          "Update the README's Results table by hand.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trailer", action="append", default=[], help="a line appended to commits this makes")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("bump", "cycle"):
        p = sub.add_parser(name)
        p.add_argument("--rev", help="DeckLogic commit (default: main)")
        p.add_argument("--marks", type=int, default=16)
        p.add_argument("--jobs", type=int, help="cargo build jobs (fewer uses less memory)")
        p.add_argument("--build", choices=("local", "box"), default="local",
                       help="where to build and check the kit (box: DeckLogic's lib needs over 3 GB to compile)")
        if name == "cycle":
            p.add_argument("--launch", action="store_true")
    p = sub.add_parser("kit")
    p.add_argument("--jobs", type=int, help="cargo build jobs (fewer uses less memory)")
    p.add_argument("--build", choices=("local", "box"), default="local", help="where to build and check the kit")
    p = sub.add_parser("plan")
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--name")
    p.add_argument("--kind", choices=("retrain", *ARMS_KINDS), default="retrain",
                   help="retrain (retrain.py), or a train_arms.py plan: exploit, grow or league")
    p.add_argument("--marks", type=int, help="default: 16 for retrain, 8 for the others")
    p.add_argument("--incumbent", help="path under the box's runs folder (default: the highest magiclp/magiclp-N.bin)")
    p.add_argument("--dry-run", action="store_true", help="print the plan; write and commit nothing")
    for name in ("ship", "launch", "status", "stop", "fetch", "promote"):
        sub.add_parser(name).add_argument("plan", type=Path)
    args = parser.parse_args()
    if args.command == "bump":
        bump(args.rev, args.trailer, args.jobs, args.build)
    elif args.command == "kit":
        rebuild(args.jobs, args.build)
    elif args.command == "plan":
        plan(args.kit.resolve(), args.name, args.marks, args.incumbent, args.trailer, args.dry_run, args.kind)
    elif args.command == "cycle":
        out = plan(bump(args.rev, args.trailer, args.jobs, args.build), None, args.marks, None, args.trailer)
        ship(out)
        if args.launch:
            launch(out)
    else:
        {"ship": ship, "launch": launch, "status": status, "stop": stop, "fetch": fetch, "promote": promote}[args.command](args.plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

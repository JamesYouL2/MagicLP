# Running mlp_selfplay on a remote Windows GPU box

The drivers here ran experiments E1, E4, E5 and the architecture sweep from
`../../../docs/research/mlp-selfplay-2026-11-02/DESIGN.md` on a shared Windows
workstation: 16 cores, an RTX 5090 and a non-admin account reached over ssh
(PowerShell 5.1). They are recorded as they ran, with that account's paths
(`C:\Users\simwork\work`). Change `$Runs` and the venv path before reusing them.

| File | What |
|---|---|
| `e1.ps1` | E1: plain Deep clones on 40k / 100k / 200k games, then their verdicts. |
| `e4.ps1` | E4: DAgger rounds of 100k games from E1's 200k clone at the default size (capped at round 3). |
| `e5.ps1` | E5: E4 at 2x width for round 3 (retrained on E4 round 3's data), then its own DAgger rounds at 4x width. |
| `sweep.ps1` | One-change architecture sweep (width, depth, attention, epochs, a second training seed) on E1's 200k corpus. |
| `upload.sh` | Copies a local file into the box over a tmux-driven ssh session in small chunks (see below). |

## Setup (no admin, no WSL)

- **Rust:** `rustup-init -y --no-modify-path --profile minimal`. **uv:** the official installer. Prepend
  `%USERPROFILE%\.cargo\bin` and `%USERPROFILE%\.local\bin` to `Path` in each session.
- **Python:** `uv venv` fails with os error 448 ("untrusted mount point", from the junction uv makes
  for the minor version), so build the venv with stdlib `python -m venv` from uv's real interpreter
  directory (`%APPDATA%\uv\python\cpython-3.12.*\python.exe`). Install with
  `uv pip install --python venv\Scripts\python.exe numpy` and
  `torch --index-url https://download.pytorch.org/whl/cu130`.
- **Repo:** a blobless clone (`git clone --filter=blob:none --branch research/mlp-selfplay`). Over
  ssh, `gh auth login` needs `GH_BROWSER="cmd /c rem"`, and Windows credential storage fails, so the
  token is stored in plaintext. Set `core.pager cat`.
- **Actor:** with `RUSTFLAGS=-C target-cpu=native`, run
  `cargo build --release -p decklogic-sim --example mlp_actor`. Its imitate shards matched the Linux
  build byte for byte. Build the card-feature table on the box with
  `card_features.py --pack etl/sim/sim_FRA.json.gz --out ...\cardfeat\fra.npz` and compare its
  arrays' hashes with the local table.

## Running

- Start each driver detached at below-normal priority. The scripts set it themselves, and child
  processes inherit it:

  ```powershell
  Start-Process cmd -WindowStyle Hidden -ArgumentList '/c', `
    'powershell -NoProfile -ExecutionPolicy Bypass -File C:\...\runs\e5.ps1 >> C:\...\runs\e5\e5.log 2>&1'
  ```

- **The jobs die with the ssh session that started them.** E4 and the sweep stopped together
  without an error on 2026-11-03, with no reboot. Keep that session open. Every driver resumes: rerun
  the same command. `bc.py` keeps shards whose `.json` exists, and the drivers skip finished nets and
  verdicts. A scheduled task would outlive the session, but it needs the machine owner's approval.
- Budget: 12 threads, agreed with the owner. E4/E5 use 8 actor workers and 3 learner threads, and
  the sweep uses 3 and 2.
- PowerShell 5.1 gotchas:
  - Variable names ignore case, so `$r` overwrote `$R` and killed E1. Give every variable a
    distinct name regardless of case.
  - `[Environment]::TickCount64` does not exist; use `[uint32][Environment]::TickCount` for uptime.
  - `Get-PSDrive` reports 0 free to a non-admin, so use `[IO.DriveInfo]`.
  - The System event log and `Get-Process -IncludeUserName` are denied.

## Driving it from tmux

The session was driven with `tmux send-keys` / `capture-pane -S -80 -J`. The tailnet path once
dropped every packet over about 1,208 bytes, while the interface MTU was 1,280. Small commands
went through, but a 5 KB paste stalled the connection for good (`ss -tni` showed retransmit backoff
and unacked bytes). `upload.sh` avoids this by sending gzip+base64 in 400-character `Add-Content`
chunks, decoding on the box and printing both MD5s. Setting `net.ipv4.tcp_mtu_probing=1` on the
local side should also stop it.

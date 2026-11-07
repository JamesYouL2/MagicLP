# E9 deck mining on the research box: every seatable FRA PremierDraft trophy
# deck against E7's frozen pack, then trophy_pools.py's pools and held-out pod.
#
# decklogic-etl builds in a separate worktree (-EtlTree, its own target/) so the
# frozen clone that holds E7's actor binary is never rebuilt. The pack, setlist
# and pod-96 are read from the frozen clone. Two build jobs at BelowNormal, so
# it can run beside a 12-thread training queue.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File e9_mine.ps1
param(
    [string]$EtlTree = "C:/Users/simwork/work/pwfix",
    [string]$Frozen = "C:/Users/simwork/work/DeckLogic",
    [string]$Work = "C:/Users/simwork/work/trophy-e9",
    [string]$DeckOut = "C:/Users/simwork/work/ppo-decks/decks",
    [string]$Py = "C:/Users/simwork/work/venv/Scripts/python.exe"
)
$ErrorActionPreference = "Continue"
$env:Path = "C:\Users\simwork\.local\bin;C:\Users\simwork\.cargo\bin;" + $env:Path
$env:CARGO_BUILD_JOBS = "2"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
New-Item -ItemType Directory -Force $Work, $DeckOut | Out-Null
$logFile = "$Work/mine.log"

Push-Location $EtlTree
cargo build -p decklogic-etl 2>&1 | ForEach-Object { "$_" } | Out-File -Append $logFile
"BUILD $LASTEXITCODE" | Out-File -Append $logFile
Pop-Location

& $Py -I -c "import gzip,shutil,sys; shutil.copyfileobj(gzip.open(sys.argv[1]), open(sys.argv[2], 'wb'))" "$Frozen/etl/sim/sim_FRA.json.gz" "$Work/fra-pack.json"
"PACK $LASTEXITCODE" | Out-File -Append $logFile

& "$EtlTree/target/debug/decklogic-etl.exe" sim-trophy --set FRA --pack "$Work/fra-pack.json" `
    --setlist "$Frozen/src-tauri/sim/cards/FRA/setlist.json" `
    --cache "$Work/game_data_public.FRA.PremierDraft.csv.gz" --prefix-mb 4096 `
    --sim-version frozen-b5439949 --out "$Work/fra-trophy.json" 2>&1 | ForEach-Object { "$_" } | Out-File -Append $logFile
"MINE $LASTEXITCODE" | Out-File -Append $logFile

& $Py -I "$PSScriptRoot/trophy_pools.py" --pool "$Work/fra-trophy.json" `
    --pod96 "$Frozen/docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json" --out $DeckOut 2>&1 |
    ForEach-Object { "$_" } | Out-File -Append $logFile
"POOLS $LASTEXITCODE" | Out-File -Append $logFile

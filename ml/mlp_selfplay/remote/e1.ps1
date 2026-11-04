# E1: Deep-clone data scaling. 200k deep-format-v18 games (seed 1, so shards 000-079 are
# the local 40k corpus), clones trained on the first 80 / 200 / 399 shards (40k / 100k /
# 200k games, holdout shard 399), then the clone's verdicts for each. Resumable: bc.py
# keeps finished shards, finished clones and verdicts are skipped.
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
Set-Location C:\Users\simwork\work\DeckLogic
$A = 'target\release\examples\mlp_actor.exe'
$PY = 'C:\Users\simwork\work\venv\Scripts\python.exe'
$R = 'C:\Users\simwork\work\runs\e1'
$EV = 'docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json'
New-Item -ItemType Directory -Force "$R\verdict" | Out-Null
foreach ($n in 80, 200, 399) {
    $w = "$R\n$n"
    if (-not (Test-Path "$w\bc-ep6.bin")) {
        & $PY ml/mlp_selfplay/bc.py --actor $A --pack etl/sim/sim_FRA.json.gz `
            --decks docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json --work $w --data "$R\data" `
            --teacher deep-format-v18 --games 200000 --per-shard 500 --epochs 6 --seed 1 `
            --card-features C:\Users\simwork\work\runs\cardfeat\fra.npz --delta-decay 1.0 `
            --train-shards $n --workers 12 --threads 4 --device cuda
        if ($LASTEXITCODE) { "bc.py n$n failed: $LASTEXITCODE"; exit 1 }
    }
    foreach ($vs in 'quick-blind-v10:9001', 'quick-blind-v10:9002', 'deep-format-v18:9001') {
        $b, $seed = $vs -split ':'
        $out = "$R\verdict\n$n-$b-$seed"
        if (-not (Test-Path "$out.json")) {
            & $A eval --pack etl/sim/sim_FRA.json.gz --decks $EV --a "mlp:$w\bc-ep6.bin" --b $b `
                --knowledge format-pool-v1 --pairs 1000 --limit 1000 --seed $seed --workers 12 --out $out | Out-Null
            if ($LASTEXITCODE) { "eval $out failed: $LASTEXITCODE"; exit 1 }
        }
        $res = Get-Content "$out.json" -Raw | ConvertFrom-Json
        "VERDICT n$n vs $b seed $seed : {0:N3} +- {1:N3}" -f $res.score, $res.paired_se
    }
}
'E1 ALL DONE'

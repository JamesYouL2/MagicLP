# E4: DAgger at scale until plateau. Round 0 is E1's 200k-game Deep clone (n399).
# Each round the previous round's net plays 100k games that deep-format-v18 labels, a
# fresh net trains on every game so far (6 epochs, GPU), and it is scored against
# deep-format-v18 (seeds 9001, 9002) and quick-blind-v10 (9001), 1000 pairs each.
# Stops when the mean score vs Deep has not beaten the best by 0.01 for two rounds in a
# row, after 3 rounds (E5 takes over from round 4 at 2x width), or when C: has under 80 GB free. Resumable: bc.py keeps finished
# shards, and finished nets and verdicts are skipped. Runs at 8 workers (3 learner threads)
# so the architecture sweep fits beside it in the 12-thread budget.
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
Set-Location C:\Users\simwork\work\DeckLogic
$Actor = 'target\release\examples\mlp_actor.exe'
$Py = 'C:\Users\simwork\work\venv\Scripts\python.exe'
$Runs = 'C:\Users\simwork\work\runs'
$Top = "$Runs\e4"
$Pack = 'etl/sim/sim_FRA.json.gz'
$PodDecks = 'docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json'
$EvalDecks = 'docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json'
New-Item -ItemType Directory -Force "$Top\verdict" | Out-Null

function Score($netPath, $tag) {
    $scores = @{}
    foreach ($vs in 'deep-format-v18:9001', 'deep-format-v18:9002', 'quick-blind-v10:9001') {
        $opp, $sd = $vs -split ':'
        $out = "$Top\verdict\$tag-$opp-$sd"
        if (-not (Test-Path "$out.json")) {
            & $Actor eval --pack $Pack --decks $EvalDecks --a "mlp:$netPath" --b $opp --knowledge format-pool-v1 `
                --pairs 1000 --limit 1000 --seed $sd --workers 8 --out $out | Out-Null
            if ($LASTEXITCODE) { throw "eval $out failed: $LASTEXITCODE" }
        }
        $res = Get-Content "$out.json" -Raw | ConvertFrom-Json
        [Console]::Out.WriteLine(("VERDICT $tag vs $opp seed $sd : {0:N3} +- {1:N3}" -f $res.score, $res.paired_se))
        $scores[$vs] = $res.score
    }
    ($scores['deep-format-v18:9001'] + $scores['deep-format-v18:9002']) / 2
}

$prevNet = "$Runs\e1\n399\bc-ep6.bin"
$best = Score $prevNet 'r0'
[Console]::Out.WriteLine(("ROUND 0 mean vs Deep {0:N3}" -f $best))
$dataDirs = @("$Runs\e1\data")
$stale = 0
for ($k = 1; $k -le 3; $k++) {
    $work = "$Top\r$k"
    if (-not (Test-Path "$work\bc-ep6.bin")) {
        $freeGb = [IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
        if ($freeGb -lt 80) { [Console]::Out.WriteLine(("STOP: C: has {0:N0} GB free" -f $freeGb)); break }
        & $Py ml/mlp_selfplay/bc.py --actor $Actor --pack $Pack --decks $PodDecks --work $work `
            --teacher deep-format-v18 --student $prevNet --beta 0 --extra-data ($dataDirs -join ',') `
            --games 100000 --per-shard 500 --epochs 6 --seed (20 + $k) `
            --card-features "$Runs\cardfeat\fra.npz" --delta-decay 1.0 --workers 8 --threads 3 --device cuda
        if ($LASTEXITCODE) { throw "bc.py round $k failed: $LASTEXITCODE" }
    }
    $deep = Score "$work\bc-ep6.bin" "r$k"
    [Console]::Out.WriteLine(("ROUND $k mean vs Deep {0:N3} (best before {1:N3})" -f $deep, $best))
    $dataDirs += "$work\data"
    $prevNet = "$work\bc-ep6.bin"
    if ($deep -ge $best + 0.01) { $best = $deep; $stale = 0 } else { $best = [Math]::Max($best, $deep); $stale++ }
    if ($stale -ge 2) { [Console]::Out.WriteLine("PLATEAU after round $k"); break }
}
'E4 ALL DONE'

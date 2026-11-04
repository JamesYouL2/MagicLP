# E5: E4's DAgger at 2x width (the sweep's w2: emb 32, obj 64, trunk 256, head 128).
# Round 3 trains a w2 net on exactly E4 round 3's data (e1 + E4 r1-r3, same holdout and
# seed), so it is the width comparison at equal data; it waits for E4 r3's 200 shards.
# From round 4 the previous E5 net plays 100k games that deep-format-v18 labels and a
# fresh w2 net trains on every game so far. Scored like E4 against deep-format-v18 (seeds
# 9001, 9002) and quick-blind-v10 (9001), 1000 pairs each. The best to beat starts at E4
# r2's 0.424. Stops when the mean vs Deep has not beaten the best by 0.01 for two rounds
# in a row, after round 8, or when C: has under 80 GB free. Resumable like E4.
# From round 4 the nets train at 4x width (the sweep's w4 beat w2 by 0.021 vs Deep);
# round 4's student is still the w2 r3 net.
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
Set-Location C:\Users\simwork\work\DeckLogic
$Actor = 'target\release\examples\mlp_actor.exe'
$Py = 'C:\Users\simwork\work\venv\Scripts\python.exe'
$Runs = 'C:\Users\simwork\work\runs'
$Top = "$Runs\e5"
$Pack = 'etl/sim/sim_FRA.json.gz'
$PodDecks = 'docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json'
$EvalDecks = 'docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json'
$WideTwo = @('--emb', '32', '--obj', '64', '--trunk', '256', '--head', '128')
$WideFour = @('--emb', '64', '--obj', '128', '--trunk', '512', '--head', '256')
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

$e4Data = "$Runs\e4\r3\data"
while (@(Get-ChildItem $e4Data -Filter *.json -ErrorAction SilentlyContinue).Count -lt 200) { Start-Sleep 60 }
$dataDirs = @("$Runs\e1\data", "$Runs\e4\r1\data", "$Runs\e4\r2\data")
$best = 0.424
$stale = 0
$prevNet = ''
for ($k = 3; $k -le 8; $k++) {
    $work = "$Top\r$k"
    if (-not (Test-Path "$work\bc-ep6.bin")) {
        $freeGb = [IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
        if ($freeGb -lt 80) { [Console]::Out.WriteLine(("STOP: C: has {0:N0} GB free" -f $freeGb)); break }
        if ($k -eq 3) {  # E4's shards are all there, so this only trains (beside E4's own r3 run)
            $roundArgs = @('--data', $e4Data, '--workers', '8', '--threads', '2')
        } else {
            $roundArgs = @('--student', $prevNet, '--beta', '0', '--workers', '8', '--threads', '3')
        }
        & $Py ml/mlp_selfplay/bc.py --actor $Actor --pack $Pack --decks $PodDecks --work $work `
            --teacher deep-format-v18 --extra-data ($dataDirs -join ',') `
            --games 100000 --per-shard 500 --epochs 6 --seed (20 + $k) `
            --card-features "$Runs\cardfeat\fra.npz" --delta-decay 1.0 --device cuda @roundArgs `
            @(if ($k -eq 3) { $WideTwo } else { $WideFour })
        if ($LASTEXITCODE) { throw "bc.py round $k failed: $LASTEXITCODE" }
    }
    $deep = Score "$work\bc-ep6.bin" "r$k"
    [Console]::Out.WriteLine(("ROUND $k mean vs Deep {0:N3} (best before {1:N3})" -f $deep, $best))
    $dataDirs += $(if ($k -eq 3) { $e4Data } else { "$work\data" })
    $prevNet = "$work\bc-ep6.bin"
    if ($deep -ge $best + 0.01) { $best = $deep; $stale = 0 } else { $best = [Math]::Max($best, $deep); $stale++ }
    if ($stale -ge 2) { [Console]::Out.WriteLine("PLATEAU after round $k"); break }
}
'E5 ALL DONE'

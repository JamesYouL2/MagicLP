# Experiments 1-3: why the clone plateaus, and whether size, depth or attention moves it.
# Every net trains on E1's 200k-game Deep corpus exactly as n399 did (shards 000-398,
# holdout 399, seed 1, card features, 6 epochs), changing one thing. diagnose.py scores
# each on a train sample and the holdout by action kind; nets the Rust actor can play
# are scored against deep-format-v18 (seeds 9001, 9002, 1000 pairs). n399 is the 1x
# baseline (its verdicts are E4's round 0). w2s2 retrains w2 with training seed 2 (bc.py
# takes the last --seed): the noise floor for the rows above. Runs at 3 workers and 2 learner threads
# beside E4. Resumable: finished nets, diagnoses and verdicts are skipped.
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
Set-Location C:\Users\simwork\work\DeckLogic
$Actor = 'target\release\examples\mlp_actor.exe'
$Py = 'C:\Users\simwork\work\venv\Scripts\python.exe'
$Runs = 'C:\Users\simwork\work\runs'
$Top = "$Runs\sweep"
$Corpus = "$Runs\e1\data"
$Pack = 'etl/sim/sim_FRA.json.gz'
$PodDecks = 'docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json'
$EvalDecks = 'docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json'
New-Item -ItemType Directory -Force "$Top\verdict" | Out-Null

function Diagnose($ptPath, $diagOut) {
    if (-not (Test-Path $diagOut)) {
        & $Py ml/mlp_selfplay/diagnose.py --pt $ptPath --data $Corpus --holdout imit-399 --train-shards 399 `
            --sample 4 --device cuda --threads 2 --out $diagOut
        if ($LASTEXITCODE) { throw "diagnose $ptPath failed: $LASTEXITCODE" }
    }
    $dg = Get-Content $diagOut -Raw | ConvertFrom-Json
    [Console]::Out.WriteLine(("DIAG {0} train ce {1:N4} acc {2:N4} | holdout ce {3:N4} acc {4:N4}" -f `
        $diagOut, $dg.train.ce, $dg.train.acc, $dg.holdout.ce, $dg.holdout.acc))
}

Diagnose "$Runs\e1\n399\bc.pt" "$Top\base-diag.json"
$configs = @(
    'w2|6|--emb 32 --obj 64 --trunk 256 --head 128',
    'attn1|6|--attn 1',
    'd3|6|--depth 3',
    'w4|6|--emb 64 --obj 128 --trunk 512 --head 256',
    'ep12|12|',
    'w2s2|6|--emb 32 --obj 64 --trunk 256 --head 128 --seed 2',
    'attn1w2|6|--attn 1 --emb 32 --obj 64 --trunk 256 --head 128'
)
foreach ($item in $configs) {
    $tag, $epochs, $flagText = $item -split '\|'
    $flags = @($flagText -split ' ' | Where-Object { $_ })
    $work = "$Top\$tag"
    $trained = (Test-Path "$work\bc.jsonl") -and (@(Get-Content "$work\bc.jsonl").Count -ge [int]$epochs)
    if (-not $trained) {
        if (Test-Path "$work\bc.jsonl") { Remove-Item "$work\bc.jsonl" }  # a killed run restarts its epochs
        & $Py ml/mlp_selfplay/bc.py --actor $Actor --pack $Pack --decks $PodDecks --work $work --data $Corpus `
            --teacher deep-format-v18 --games 200000 --per-shard 500 --epochs $epochs --seed 1 `
            --card-features "$Runs\cardfeat\fra.npz" --delta-decay 1.0 --train-shards 399 `
            --workers 3 --threads 2 --device cuda @flags
        if ($LASTEXITCODE) { throw "bc.py $tag failed: $LASTEXITCODE" }
    }
    Diagnose "$work\bc.pt" "$work\diag.json"
    $final = "$work\bc-ep$epochs.bin"
    if (-not (Test-Path $final)) { [Console]::Out.WriteLine("NOEVAL $tag (attention: torch only)"); continue }
    foreach ($sd in 9001, 9002) {
        $out = "$Top\verdict\$tag-deep-format-v18-$sd"
        if (-not (Test-Path "$out.json")) {
            & $Actor eval --pack $Pack --decks $EvalDecks --a "mlp:$final" --b deep-format-v18 --knowledge format-pool-v1 `
                --pairs 1000 --limit 1000 --seed $sd --workers 3 --out $out | Out-Null
            if ($LASTEXITCODE) { throw "eval $out failed: $LASTEXITCODE" }
        }
        $res = Get-Content "$out.json" -Raw | ConvertFrom-Json
        [Console]::Out.WriteLine(("VERDICT $tag vs deep-format-v18 seed $sd : {0:N3} +- {1:N3}" -f $res.score, $res.paired_se))
    }
}
'SWEEP ALL DONE'

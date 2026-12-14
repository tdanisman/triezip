# Experiments requested in the internal review (Dec 2026). Sequential; the single-thread
# k sweep runs last and alone so that its timings are not disturbed.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$log = "../results/review_exps.log"
"start $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
python tightness.py *>> $log; if (-not $?) { throw "tightness failed" }
python fewshot_exact.py *>> $log; if (-not $?) { throw "fewshot_exact failed" }
python val_weights.py *>> $log; if (-not $?) { throw "val_weights failed" }
python ksweep.py *>> $log; if (-not $?) { throw "ksweep failed" }
"done $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log

# Main-table runs with the Q rule (Eq. q) for the two datasets where it differs from the
# per-domain default: KINNEWS-dedup (Q=5) and EnhancersCohn (Q=7). Strictly sequential.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$R = "..\results"

# 1) Single-thread timings, 3 repetitions (gzip times are unchanged and taken from the earlier logs)
foreach ($rep in 1,2,3) {
    python single_thread.py --datasets kinnews_dedup gb_cohn --skip-gzip --rep $rep --log $R\single_rule.jsonl
}

# 2) 1000 queries, 24 threads, with exactness check against BF-EA and the naive reference
python run_exp.py --data ..\data\kinnews_dedup --test test_s1000 --qf 5 --bfea --weight log2max --threads 24 --check-naive 10 --log $R\rule_s1000.jsonl
python run_exp.py --data ..\data\gb_cohn --test test_s1000 --qf 7 --bfea --weight log2max --threads 24 --check-naive 10 --log $R\rule_s1000.jsonl
"ALL DONE"

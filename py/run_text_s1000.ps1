# Main text runs on 1000 queries, 24 threads: ZM-QF with the exactness check against the
# early-abandoning brute force, and the Python gzip-NCD k-NN used in the accuracy comparison.
# DBpedia and Yahoo! Answers (ZM-QF) are in run_competitors.ps1. Strictly sequential.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$R = "../results"
foreach ($d in "r8","ohsumed","20ng","kinnews","kinnews_dedup","swahili","ag") {
    python run_exp.py --data ../data/$d --test test_s1000 --qf 4 --bfea --weight log2max --threads 24 --log $R/s1000.jsonl
}
foreach ($d in "r8","ohsumed","20ng","kinnews","kinnews_dedup","swahili","ag","dbpedia","yahoo") {
    python ncd_knn.py --data ../data/$d --test test_s1000 --procs 24 --log $R/gzip_s1000.jsonl
}
"ALL DONE"

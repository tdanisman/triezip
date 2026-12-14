# Metric-tree competitors on all datasets, then DBpedia/Yahoo q-filter (24 threads)
# with the query-automaton verification. Results go to results/vp.jsonl and results/large2.jsonl.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$all = "r8","ohsumed","20ng","kinnews","kinnews_dedup","swahili","ag","dbpedia","yahoo"
foreach ($d in $all) {
    python vp_exp.py --data ..\data\$d --test test_s1000 --dist lzjd --threads 24 --log ..\results\vp.jsonl
}
$sub = @{ "r8"="test_t100"; "ohsumed"="test_t100"; "20ng"="test_t100"; "kinnews_dedup"="test_t100";
          "swahili"="test_t100"; "ag"="test_t100"; "dbpedia"="test_t100"; "yahoo"="test_t50" }
foreach ($d in "r8","ohsumed","20ng","kinnews_dedup","swahili","ag","dbpedia","yahoo") {
    python vp_exp.py --data ..\data\$d --test $sub[$d] --dist ncd --threads 24 --log ..\results\vp.jsonl
}
foreach ($d in "dbpedia","yahoo") {
    python run_exp.py --data ..\data\$d --test test_s1000 --qf 4 --bfea --weight log2max --lazy --threads 24 --check-naive 20 --log ..\results\large2.jsonl
}

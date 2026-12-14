# Text experiments: timings, Q ablation, TF-IDF and few-shot. Runs strictly one job after another; nothing else should run
# on the machine meanwhile (timings). Logs go to results/*.jsonl.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$R = "..\results"

# 1) Repeated single-thread timings (q-filter, BF-EA, C++ gzip-NCD), 3 repetitions
foreach ($rep in 1,2,3) {
    python single_thread.py --rep $rep --log $R\single_rep.jsonl
}

# 2) Ablation: Q (single thread, same query subsets)
$sub = @{ "r8"="test_t100"; "20ng"="test_t100"; "swahili"="test_t100"; "ag"="test_t100"; "dbpedia"="test_t100" }
foreach ($d in "r8","20ng","swahili","ag","dbpedia") {
    $lazy = @(); if ($d -eq "dbpedia") { $lazy = @("--lazy") }
    foreach ($q in 3,4,5,6) {
        python run_exp.py --data ..\data\$d --test $sub[$d] --qf $q --weight log2max --threads 1 @lazy `
            --out ..\data\$d\out\abl_q$q --log $R\ablation.jsonl --extra "{\`"abl\`": \`"Q\`"}"
    }
    # dense threshold at Q=4
    foreach ($dd in 16,256) {
        python run_exp.py --data ..\data\$d --test $sub[$d] --qf 4 --dense-div $dd --weight log2max --threads 1 @lazy `
            --out ..\data\$d\out\abl_dd$dd --log $R\ablation.jsonl --extra "{\`"abl\`": \`"dense_div\`", \`"dense_div\`": $dd}"
    }
}

# 3) TF-IDF baselines, 1000 queries
foreach ($d in "r8","ohsumed","20ng","kinnews","kinnews_dedup","swahili","ag","dbpedia","yahoo") {
    python tfidf_baseline.py --data ..\data\$d --test test_s1000 --log $R\tfidf.jsonl
}

# 4) Few-shot
python fewshot.py --log $R\fewshot.jsonl
"ALL DONE"

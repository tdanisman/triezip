# DNA (Genomic Benchmarks) batch. Strictly sequential; nothing else should run meanwhile.
Set-Location $PSScriptRoot
$R = "..\results"
$gb = "gb_worm","gb_coding","gb_nontata","gb_cohn","gb_ocr","gb_reg"
$lazy = @{ "gb_ocr"=$true; "gb_reg"=$true }

# 1) Single-thread timings, 3 repetitions (Q=6)
foreach ($rep in 1,2,3) { python single_thread.py --datasets @gb --rep $rep --log $R\dna_single.jsonl }

# 2) Accuracy + 24-thread speed and exactness on 1000 queries
foreach ($d in $gb) {
    $l = @(); if ($lazy[$d]) { $l = @("--lazy") }
    python run_exp.py --data ..\data\$d --test test_s1000 --qf 6 --bfea --weight log2max --threads 24 @l --check-naive 10 --log $R\dna.jsonl
    python ncd_c_knn.py --data ..\data\$d --test test_s1000 --threads 24 --log $R\dna_gzip.jsonl
    python tfidf_baseline.py --data ..\data\$d --test test_s1000 --char 3,6 --log $R\dna_tfidf.jsonl
    python vp_exp.py --data ..\data\$d --test test_s1000 --dist lzjd --threads 24 --log $R\dna_vp.jsonl
}

# 3) Q ablation on DNA (single thread, 100 queries)
foreach ($d in "gb_worm","gb_cohn") {
    foreach ($q in 4,5,6,7,8) {
        python run_exp.py --data ..\data\$d --test test_t100 --qf $q --bfea --weight log2max --threads 1 `
            --out ..\data\$d\out\abl_q$q --log $R\dna_ablation.jsonl
    }
}
"ALL DONE"

$R = "../results"
foreach ($d in "r8","ohsumed","20ng","kinnews_dedup","swahili","ag","dbpedia","yahoo") {
    python ncd_c_knn.py --data ../data/$d --test test_s1000 --threads 24 --log $R/text_gzip24.jsonl
}

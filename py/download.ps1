# Downloads benchmark datasets from Hugging Face into data/<name>/raw/.
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$hf = "https://huggingface.co/datasets"
$items = @(
  @("20ng",    "SetFit/20_newsgroups",                    "main", @("train.jsonl", "test.jsonl")),
  @("r8",      "dxgp/R8",                                 "main", @("train.csv", "val.csv", "test.csv")),
  @("ohsumed", "joao-luz/ohsumed-single",                 "main", @("data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet")),
  @("swahili", "community-datasets/swahili_news",         "main", @("swahili_news/train-00000-of-00001.parquet", "swahili_news/test-00000-of-00001.parquet")),
  @("kinnews", "andreniyongabo/kinnews_kirnews",          "refs%2Fconvert%2Fparquet", @("kinnews_cleaned/train/0000.parquet", "kinnews_cleaned/test/0000.parquet")),
  @("dbpedia", "fancyzhx/dbpedia_14",                     "main", @("dbpedia_14/train-00000-of-00001.parquet", "dbpedia_14/test-00000-of-00001.parquet")),
  @("yahoo",   "community-datasets/yahoo_answers_topics", "main", @("yahoo_answers_topics/train-00000-of-00002.parquet", "yahoo_answers_topics/train-00001-of-00002.parquet", "yahoo_answers_topics/test-00000-of-00001.parquet"))
)
foreach ($it in $items) {
  $dir = Join-Path $root "data\$($it[0])\raw"
  New-Item -ItemType Directory -Force $dir | Out-Null
  foreach ($f in $it[3]) {
    $name = ($f -replace '/0000\.parquet$', '.parquet') -replace '^.*/', ''
    if ($f -match '/(train|test)/0000\.parquet$') { $name = "$($Matches[1]).parquet" }
    $dst = Join-Path $dir $name
    if (-not (Test-Path $dst)) { curl.exe -sSL --fail -o $dst "$hf/$($it[1])/resolve/$($it[2])/$f" }
    "{0,-8} {1,-40} {2,8:N1} MB" -f $it[0], $name, ((Get-Item $dst).Length / 1MB)
  }
}

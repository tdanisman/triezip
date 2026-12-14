# TRIEZIP

Exact k-nearest-neighbour search under the Ziv–Merhav (ZM) cross-parsing
compression distance. A lower bound computed with a bit-parallel automaton over
a q-gram trie filters the collection, so only a small fraction of the documents
has to be verified; the returned lists are identical to those of a brute-force
scan, ties included.

## Contents

| Path | Content |
|---|---|
| `src/zmknn.cpp` | q-gram trie index, lower bound, exact k-NN search, verifier and brute-force baselines (C++17, OpenMP) |
| `src/ncdknn.cpp` | gzip-NCD k-NN baseline (C++, zlib) |
| `src/vpknn.cpp` | vantage-point tree baselines (LZJD and gzip-NCD) |
| `py/` | data download and preparation, experiment runners, statistics, tables and figures |
| `results/` | raw experiment logs (JSON lines) from which the tables and figures are made |
| `third_party/zlib/` | zlib headers |

## Requirements

- C++17 compiler with OpenMP: MSVC 2022 on Windows, or g++/clang++ on Linux and macOS.
- zlib at run time for the gzip baselines: `zlib1.dll` in `bin/` on Windows,
  the system `libz.so.1` on Linux.
- Python 3.11 with the packages in `requirements.txt`:
  `pip install -r requirements.txt`.

The results in the paper were measured on Windows 11 with MSVC 2022, an Intel
Core i9-13900K and 32 GB RAM. The Linux build (`Makefile`) uses the same source
files; it has not yet been tested by us.

## Build

Windows (MSVC, from any command prompt):

```
build.bat
```

Linux / macOS:

```
make
```

Both create `bin/zmknn`, `bin/ncdknn` and `bin/vpknn` (with `.exe` on Windows).

## Data

The 14 benchmarks are public datasets and are not redistributed here.
`py/download.py` fetches them from fixed commits of their Hugging Face
repositories and checks every file against the SHA-256 of the copy used in the
paper (about 0.9 GB):

```
python py/download.py
```

| Name in the code | Dataset | Hugging Face repository |
|---|---|---|
| `r8` | R8 | `dxgp/R8` |
| `ohsumed` | Ohsumed | `joao-luz/ohsumed-single` |
| `20ng` | 20 Newsgroups | `SetFit/20_newsgroups` |
| `kinnews`, `kinnews_dedup` | KINNEWS | `andreniyongabo/kinnews_kirnews` |
| `swahili` | SwahiliNews | `community-datasets/swahili_news` |
| `ag` | AG News | `fancyzhx/ag_news` |
| `dbpedia` | DBpedia-14 | `fancyzhx/dbpedia_14` |
| `yahoo` | Yahoo! Answers | `community-datasets/yahoo_answers_topics` |
| `gb_worm`, `gb_coding`, `gb_nontata`, `gb_cohn`, `gb_ocr`, `gb_reg` | Genomic Benchmarks | `katarinagresova/Genomic_Benchmarks_*` |

Convert them to the binary input format (this also draws the 1,000-query test
subsets with seed 0):

```
cd py
python prep_all.py r8 ohsumed 20ng kinnews kinnews_dedup swahili ag dbpedia yahoo gb_worm gb_coding gb_nontata gb_cohn gb_ocr gb_reg
```

`prep_all.py` documents the field joins (title, content, answer) and the
de-duplication of KINNEWS.

## Running the experiments

The runners in `py/` are PowerShell scripts (Windows PowerShell, or PowerShell 7
`pwsh` on Linux and macOS). Each one runs its jobs strictly one after another and
appends to the logs in `results/`; nothing else should run on the machine while
timings are measured. The runners append to existing logs, so move the logs in
`results/` away before re-running an experiment.

| Runner | Produces |
|---|---|
| `run_text_s1000.ps1` | `s1000.jsonl` (ZM-QF and early-abandoning brute force, 1,000 queries, 24 threads, exactness check), `gzip_s1000.jsonl` |
| `run_competitors.ps1` | `vp.jsonl` (VP-tree LZJD and NCD), `large2.jsonl` (DBpedia, Yahoo! Answers) |
| `run_text_gzip24.ps1` | `text_gzip24.jsonl` (C++ gzip k-NN, 24 threads) |
| `run_main.ps1` | `single_rep.jsonl` (single-thread timings, 3 repetitions), `ablation.jsonl` (Q), `tfidf.jsonl`, `fewshot.jsonl` |
| `run_dna.ps1` | `dna*.jsonl` (all DNA experiments) |
| `run_qrule.ps1` | `single_rule.jsonl`, `rule_s1000.jsonl` (datasets where the Q rule gives another Q) |
| `run_review_exps.ps1` | `tightness.jsonl`, `fewshot_exact.json`, `val_weights.jsonl`, `ksweep.jsonl` |

Further checks: `naive_check_saved.py` recomputes saved neighbour lists with a
naive quadratic implementation (`naive_extra.json`), and `check_ncd.py` checks the
C++ gzip-NCD against Python's `gzip`. `stats_tests.py` runs the McNemar tests
(`stats.json`).

## Tables and figures

```
cd py
python make_latex_tables.py
python stats_tests.py
python make_figures.py
```

write the tables to `paper/tables/` and the figures to `paper/figures/`.

| Paper | File | Logs in `results/` |
|---|---|---|
| Table: datasets | `datasets.tex` | data files and the 1,000-query logs |
| Table: single-thread timings | `single.tex` | `single_rep`, `dna_single`, `single_rule` |
| Table: 24 threads | `parallel.tex` | `s1000`, `large`, `large2`, `dna`, `rule_s1000`, `text_gzip24`, `dna_gzip` |
| Text: metric trees | `trees.tex` | `vp`, `dna_vp` |
| Table: bound tightness | `tight.tex` | `tightness` |
| Text: effect of k and memory | `ksweep.tex` | `ksweep` |
| Table: Q ablation | `qabl.tex` | `ablation`, `dna_ablation` |
| Text: document weights | `weights.tex` | `val_weights` |
| Table: accuracy | `accuracy.tex` | 1,000-query logs, `vp`, `tfidf`, `dna_*`, C++ gzip lists |
| Table: significance tests | `stats.tex` | `stats.json` (from `stats_tests.py`) |
| Text: few-shot | `fewshot.tex` | `fewshot` |
| Fig.: single-thread speed | `speed.pdf` | as `single.tex` |
| Not in the paper | `parallel.pdf` | as `parallel.tex` |
| Not in the paper | `qdepth.pdf` | `ablation`, `dna_ablation` |
| Fig.: accuracy vs. speed | `tradeoff.pdf` | 1,000-query logs, `text_gzip24`, `dna_gzip`, `stats.json` |

Rows marked "Text" are tables that the paper summarizes in its text instead of printing.

The accuracy table and the significance tests also read the neighbour lists that
the runs write to `data/<name>/out/`, so they need the experiments to have been run.

## License

MIT (see `LICENSE`). The zlib headers keep their own license.

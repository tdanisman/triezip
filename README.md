# TRIEZIP

Exact k-nearest-neighbour search under the Ziv–Merhav (ZM) cross-parsing
compression distance. A lower bound computed with a bit-parallel automaton over
a q-gram trie filters the collection, so only a small fraction of the documents
has to be verified; the returned lists are identical to those of a brute-force
scan, ties included.

> This repository is under preparation. A step-by-step guide that maps every
> table and figure of the paper to its script will be added with the first
> release.

## Contents

| Path | Content |
|---|---|
| `src/zmknn.cpp` | q-gram trie index, lower bound, exact k-NN search and verifier (C++17, OpenMP) |
| `src/ncdknn.cpp` | gzip/NCD k-NN baseline (C++, zlib) |
| `src/vpknn.cpp` | vantage-point tree baselines (LZJD and gzip-NCD) |
| `py/` | data preparation, experiment runners, statistics, tables and figures |
| `results/` | raw experiment logs (JSON lines) used for the tables and figures |
| `third_party/zlib/` | zlib headers |

## Build

Currently Windows with MSVC 2022 (x64, OpenMP):

```
build.bat
```

This creates `bin\zmknn.exe`, `bin\ncdknn.exe` and `bin\vpknn.exe`.
`ncdknn` loads `bin\zlib1.dll` at run time.

## Data

The benchmarks are public datasets and are not redistributed here.
`py/download.ps1` downloads the text collections from Hugging Face into
`data/<name>/raw/`; `py/prep_all.py` converts them to the binary input format
of `zmknn`.

## Python environment

Python 3.11 with numpy 1.26.4, pandas 2.2.3, pyarrow 17.0.0, scikit-learn 1.6.0,
scipy 1.15.0 and matplotlib 3.8.2.

## License

MIT (see `LICENSE`).

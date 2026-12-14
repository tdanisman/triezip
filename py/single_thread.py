"""Single-thread timing on a fixed query subset (the first --nq queries of test_s1000):
q-filter, brute force with early abandoning (both lazy/chunked on DBpedia and Yahoo) and C++ gzip-NCD.
All methods run one after another with 1 thread, so the times are comparable.
Appends one JSON line per (dataset, method) to --log."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import ROOT, parse_stats, read_docs, write_docs

DEFAULT = {"r8": 100, "ohsumed": 100, "20ng": 100, "kinnews_dedup": 100, "swahili": 100, "ag": 100,
           "dbpedia": 100, "yahoo": 50}
LAZY = {"dbpedia", "yahoo", "gb_ocr", "gb_reg"}  # too large to pre-build every document automaton
DEFAULT.update({"gb_worm": 100, "gb_coding": 100, "gb_nontata": 100, "gb_cohn": 100, "gb_ocr": 100, "gb_reg": 50})


RULE_Q = {"kinnews_dedup": 5, "gb_cohn": 7}  # Eq. (q) where it differs from the per-domain default


def qf_for(name):
    """Q = ceil(log_sigma(mean length)) + 2: 4 for most text sets, 6 for most DNA sets (sigma = 4),
    5 for KINNEWS-dedup and 7 for EnhancersCohn (RULE_Q)."""
    if name in RULE_Q:
        return RULE_Q[name]
    return 6 if name.startswith("gb_") or name == "dna3" else 4


def subset(data: Path, nq: int) -> str:
    stem = f"test_t{nq}"
    if not (data / f"{stem}.bin").exists():
        docs = read_docs(data / "test_s1000.bin")[:nq]
        write_docs(data / f"{stem}.bin", docs)
        np.save(data / f"{stem}_labels.npy", np.load(data / "test_s1000_labels.npy")[:nq])
    return stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DEFAULT))
    ap.add_argument("--log", default=str(ROOT / "results" / "single.jsonl"))
    ap.add_argument("--skip-gzip", action="store_true")
    ap.add_argument("--rep", type=int, default=0, help="repetition number stored in every report")
    a = ap.parse_args()
    for name in a.datasets:
        data = ROOT / "data" / name
        nq = DEFAULT.get(name, 100)
        stem = subset(data, nq)
        # ZM: q-filter + BF-EA in one run (same query set, exactness checked by run_exp)
        cmd = [sys.executable, str(ROOT / "py" / "run_exp.py"), "--data", str(data), "--test", stem,
               "--qf", str(qf_for(name)), "--bfea", "--weight", "log2max", "--threads", "1", "--k", "10",
               "--log", a.log, "--extra", json.dumps({"rep": a.rep})] + (["--lazy"] if name in LAZY else [])
        subprocess.run(cmd, check=True, capture_output=True)
        print(name, "zm done", flush=True)
        if a.skip_gzip:
            continue
        out = data / "out" / f"gzipc_{stem}"
        p = subprocess.run([str(ROOT / "bin" / "ncdknn.exe"), str(data / "train.bin"), str(data / f"{stem}.bin"),
                            "10", str(out), "--threads", "1"], capture_output=True, text=True, check=True)
        st = parse_stats(p.stdout)
        rep = {"dataset": name, "test": stem, "method": "gzip-ncd-c", "threads": 1, "n_query": st["n_query"],
               "prep_sec": st["prep_sec"], "gzip_sec": st["gzip_sec"], "zlib": st["zlib"], "rep": a.rep}
        with open(a.log, "a") as f:
            f.write(json.dumps(rep) + "\n")
        print(name, "gzip done", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()

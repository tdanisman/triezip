"""k sweep, single thread, on the same query subsets as single_thread.py: one zmknn run per
dataset builds the index once, runs the q-filter for every k and then the early-abandoning
brute force for every k; the lists of the two must agree for every k. Also records the
process peak working set after the q-filter runs (deployed search). One JSON line per dataset."""
import argparse
import json
import subprocess
from pathlib import Path

from common import BIN, ROOT, parse_stats, read_results
from single_thread import DEFAULT, LAZY, qf_for, subset

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DEFAULT))
    ap.add_argument("--ks", default="1,5,10,50")
    ap.add_argument("--log", default=str(ROOT / "results" / "ksweep.jsonl"))
    a = ap.parse_args()
    ks = [int(t) for t in a.ks.split(",")]
    for name in a.datasets:
        data = ROOT / "data" / name
        stem = subset(data, DEFAULT.get(name, 100))
        out = data / "out" / f"ksweep_{stem}"
        cmd = [str(BIN), str(data / "train.bin"), str(data / f"{stem}.bin"), "-", str(max(ks)), str(out),
               "--qf", str(qf_for(name)), "--weight", "log2max", "--threads", "1", "--bfea", "--ks", a.ks]
        cmd += ["--lazy"] if name in LAZY else []
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        st = parse_stats(p.stdout)
        rep = {"dataset": name, "test": stem, "Q": qf_for(name), "n_train": st["n_train"], "n_query": st["n_query"],
               "qf_build_sec": st["qf_build_sec"], "build_doc_aut_sec": st["build_doc_aut_sec"],
               "peak_mb_after_build": st["peak_mb_after_build"], "peak_mb_after_qf": st["peak_mb_after_qf"],
               "qf_dense_mb": st["qf_dense_mb"], "qf_sparse_mb": st["qf_sparse_mb"], "lazy": name in LAZY}
        for k in ks:
            rep[f"qf_sec_k{k}"] = st[f"qf_k{k}_sec"]
            rep[f"qf_ver_k{k}"] = st[f"qf_k{k}_doc_evals"] / (st["n_query"] * st["n_train"])
            rep[f"bfea_sec_k{k}"] = st[f"bfea_k{k}_sec"]
            d1, i1 = read_results(f"{out}.qf_k{k}.txt")
            d2, i2 = read_results(f"{out}.bfea_k{k}.txt")
            rep[f"exact_k{k}"] = bool(np.array_equal(d1, d2) and np.array_equal(i1, i2))
        print(json.dumps(rep), flush=True)
        with open(a.log, "a") as f:
            f.write(json.dumps(rep) + "\n")


if __name__ == "__main__":
    main()

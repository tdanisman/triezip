"""gzip-NCD k-NN with the C++ implementation (bin/ncdknn.exe; identical results to
py/ncd_knn.py). Reports acc@k, wall time and threads. Appends JSON to --log."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from common import ROOT, knn_vote, parse_stats, read_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", default="test_s1000")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    data = Path(a.data)
    out = data / "out" / f"gzipc_{a.test}_t{a.threads}"
    out.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([str(ROOT / "bin" / "ncdknn.exe"), str(data / "train.bin"), str(data / f"{a.test}.bin"),
                        str(a.k), str(out), "--threads", str(a.threads)], capture_output=True, text=True, check=True)
    st = parse_stats(p.stdout)
    dist, idx = read_results(f"{out}.gzip.txt")
    ytr = np.load(data / "train_labels.npy")
    yte = np.load(data / f"{a.test}_labels.npy")
    rep = {"dataset": data.name, "test": a.test, "method": "gzip-ncd-c", "threads": a.threads,
           "n_query": st["n_query"], "prep_sec": st["prep_sec"], "gzip_sec": st["gzip_sec"],
           "gzip_thread_sec": st["gzip_thread_sec"]}
    for kk in (1, 3, 5, 10):
        if kk <= a.k:
            rep[f"acc@{kk}"] = float((knn_vote(idx[:, :kk], dist[:, :kk], ytr) == yte).mean())
    print(json.dumps(rep))
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rep) + "\n")


if __name__ == "__main__":
    main()

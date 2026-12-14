"""Checks bin/ncdknn.exe against Python's gzip-NCD (py/ncd_knn.py definitions):
same neighbours and same NCD values for the first --nq queries, and acc@k for all."""
import argparse
import gzip
import json
import subprocess

import numpy as np

from common import ROOT, knn_vote, parse_stats, read_docs, read_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", default="test_s1000")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--nq", type=int, default=20)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    out = f"{a.data}/c_{a.test}"
    p = subprocess.run([str(ROOT / "bin" / "ncdknn.exe"), f"{a.data}/train.bin", f"{a.data}/{a.test}.bin",
                        str(a.k), out, "--threads", str(a.threads)], capture_output=True, text=True, check=True)
    st = parse_stats(p.stdout)
    dist, idx = read_results(out + ".gzip.txt")
    train = read_docs(f"{a.data}/train.bin")
    test = read_docs(f"{a.data}/{a.test}.bin")
    cy = np.array([len(gzip.compress(y)) for y in train], dtype=np.float64)
    same = 0
    for q in range(min(a.nq, len(test))):
        x = test[q]
        cx = len(gzip.compress(x))
        cxy = np.array([len(gzip.compress(x + b" " + y)) for y in train], dtype=np.float64)
        d = (cxy - np.minimum(cx, cy)) / np.maximum(cx, cy)
        order = np.lexsort((np.arange(len(d)), d))[: a.k]
        same += int(np.array_equal(order, idx[q]) and np.array_equal(d[order], dist[q]))
    ytr = np.load(f"{a.data}/train_labels.npy")
    yte = np.load(f"{a.data}/{a.test}_labels.npy")
    rep = {"dataset": a.data, "zlib": st.get("zlib"), "checked": min(a.nq, len(test)), "identical": same,
           "gzip_sec": st["gzip_sec"], "threads": a.threads}
    for kk in (1, 5, 10):
        rep[f"acc@{kk}"] = float((knn_vote(idx[:, :kk], dist[:, :kk], ytr) == yte).mean())
    print(json.dumps(rep))


if __name__ == "__main__":
    main()

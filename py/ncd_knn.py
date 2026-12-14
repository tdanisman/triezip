"""gzip-NCD k-NN baseline (Jiang et al., Findings of ACL 2023), without storing
the full matrix: C(xy) = len(gzip(x + ' ' + y)), NCD = (C(xy) - min) / max.
Neighbours are ranked by (NCD, train index), the same tie rule as our search.
Reports acc@k for k in {1,3,5,10} and the total CPU time (core-seconds)."""
import argparse
import gzip
import json
import time
from multiprocessing import Pool

import numpy as np

from common import knn_vote, read_docs

TRAIN = None
CY = None
K = 10


def _init(path, k):
    global TRAIN, CY, K
    TRAIN = read_docs(path)
    CY = np.array([len(gzip.compress(y)) for y in TRAIN], dtype=np.float64)
    K = k


def _row(x):
    t = time.process_time()
    cx = len(gzip.compress(x))
    cxy = np.array([len(gzip.compress(x + b" " + y)) for y in TRAIN], dtype=np.float64)
    d = (cxy - np.minimum(cx, CY)) / np.maximum(cx, CY)
    cand = np.argpartition(d, K + 50)[: K + 50] if len(d) > K + 50 else np.arange(len(d))
    order = cand[np.lexsort((cand, d[cand]))][:K]
    return order, d[order], time.process_time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", default="test")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    test = read_docs(f"{a.data}/{a.test}.bin")
    t = time.time()
    with Pool(a.procs, initializer=_init, initargs=(f"{a.data}/train.bin", a.k)) as p:
        rows = p.map(_row, test, chunksize=2)
    idx = np.stack([r[0] for r in rows])
    dist = np.stack([r[1] for r in rows])
    cpu = sum(r[2] for r in rows)
    ytr = np.load(f"{a.data}/train_labels.npy")
    yte = np.load(f"{a.data}/{a.test}_labels.npy")
    from pathlib import Path
    rep = {"dataset": Path(a.data).name, "test": a.test, "method": "gzip-ncd", "n_query": len(test),
           "wall_sec": round(time.time() - t, 1), "cpu_sec": round(cpu, 1), "procs": a.procs}
    for kk in (1, 3, 5, 10):
        if kk <= a.k:
            rep[f"acc@{kk}"] = float((knn_vote(idx[:, :kk], dist[:, :kk], ytr) == yte).mean())
    print(json.dumps(rep))
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rep) + "\n")


if __name__ == "__main__":
    main()

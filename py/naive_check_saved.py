"""Independent check of saved ZM-QF lists with the naive quadratic Python c(x|y) (run_exp.zm_naive):
for 10 random queries per dataset, every returned distance is recomputed, and 3 random training
documents per query must not be closer than the k-th neighbour."""
import json
import sys

import numpy as np

from common import ROOT, read_docs, read_results
from run_exp import zm_naive


def main(names):
    out = {}
    for name in names:
        data = ROOT / "data" / name
        train, test = read_docs(data / "train.bin"), read_docs(data / "test_s1000.bin")
        sigma = len(set(b"".join(train)))
        f = sorted((data / "out").glob("qf*_log2max_test_s1000.qf.txt"))[0]
        dt, it = read_results(f)
        rng = np.random.default_rng(0)
        ok, n = True, 0
        dist = lambda x, y: zm_naive(x, y) * np.log2(max(len(y), sigma, 2))
        for q in rng.choice(len(test), 10, replace=False):
            for j in range(dt.shape[1]):
                ok &= abs(dist(test[q], train[it[q, j]]) - dt[q, j]) < 1e-9; n += 1
            for y in rng.choice(len(train), 3, replace=False):
                ok &= dist(test[q], train[y]) >= dt[q, -1] - 1e-9; n += 1
        out[name] = {"file": f.name, "pairs": n, "ok": bool(ok)}
        print(name, out[name], flush=True)
    (ROOT / "results" / "naive_extra.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["r8", "ohsumed", "20ng", "swahili", "ag"])

"""Tightness of the Q-closure bound and two simpler q-gram bounds from the same index.
For each dataset, zmknn --tight dumps, per query and training document, the true count c,
c_Q (this paper), the disjoint-absent-Q-gram bound and the q-gram count-filter bound.
From these we compute, for k=10 and w(y)=log2 max(|y|, sigma), the fraction of the
collection a best-first search with each bound must verify (all documents whose
(bound * w, index) is lexicographically <= that of the true k-th neighbour), and the
ratio bound / c. Appends one JSON line per dataset to --log."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from common import BIN, ROOT, parse_stats, read_docs, write_docs
from single_thread import LAZY, qf_for

NQ = {"dbpedia": 20, "yahoo": 20, "gb_reg": 20, "gb_ocr": 50}


def subset(data: Path, nq: int) -> str:
    stem = f"test_t{nq}"
    if not (data / f"{stem}.bin").exists():
        write_docs(data / f"{stem}.bin", read_docs(data / "test_s1000.bin")[:nq])
        np.save(data / f"{stem}_labels.npy", np.load(data / "test_s1000_labels.npy")[:nq])
    return stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["r8", "ohsumed", "20ng", "kinnews_dedup", "swahili", "ag",
                                                       "dbpedia", "yahoo", "gb_worm", "gb_coding", "gb_nontata",
                                                       "gb_cohn", "gb_ocr", "gb_reg"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--log", default=str(ROOT / "results" / "tightness.jsonl"))
    a = ap.parse_args()
    for name in a.datasets:
        data = ROOT / "data" / name
        nq = NQ.get(name, 100)
        stem = subset(data, nq)
        Q = qf_for(name)
        out = data / "out" / f"tight_{stem}"
        cmd = [str(BIN), str(data / "train.bin"), str(data / f"{stem}.bin"), "-", str(a.k), str(out), "--qf", str(Q),
               "--weight", "log2max", "--threads", str(a.threads), "--tight"] + (["--lazy"] if name in LAZY else [])
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        st = parse_stats(p.stdout)
        n, nq = st["n_train"], st["n_query"]
        M = np.fromfile(f"{out}.tight.i32", dtype=np.int32).reshape(nq, 4, n).astype(np.float64)
        lens = np.array([len(t) for t in read_docs(data / "train.bin")], dtype=np.float64)
        w = np.log2(np.maximum(lens, max(st["sigma"], 2)))
        c, cq, stab, cnt = M[:, 0], M[:, 1], M[:, 2], M[:, 3]
        assert (cnt <= stab).all() and (stab <= cq).all() and (cq <= c).all(), name
        idx = np.arange(n)
        ver = {"cQ": [], "disjoint": [], "count": []}
        ratio_nn, ratio_all = [], []
        for i in range(nq):
            D = c[i] * w
            order = np.lexsort((idx, D))
            kth = order[a.k - 1]
            Dk = D[kth]
            for nm, B in (("cQ", cq[i]), ("disjoint", stab[i]), ("count", cnt[i])):
                lb = B * w
                ver[nm].append(int(((lb < Dk) | ((lb == Dk) & (idx <= kth))).sum()))
            nn = order[:a.k]
            ratio_nn.append(np.mean(cq[i, nn] / np.maximum(c[i, nn], 1)))
            ratio_all.append(np.median(cq[i] / np.maximum(c[i], 1)))
        rep = {"dataset": name, "test": stem, "Q": Q, "k": a.k, "n_train": n, "n_query": nq,
               "tight_sec": st["tight_sec"], "qf_doc_evals_actual": st["qf_doc_evals"],
               "qf_doc_evals_sim": int(sum(ver["cQ"])),
               "verified_frac": {nm: float(np.sum(v)) / (nq * n) for nm, v in ver.items()},
               "ratio_cQ_c_nn": float(np.mean(ratio_nn)), "ratio_cQ_c_median_all": float(np.median(ratio_all)),
               "ratio_disjoint_c_nn": float(np.mean([np.mean(stab[i, np.lexsort((idx, c[i] * w))[:a.k]] /
                                                            np.maximum(c[i, np.lexsort((idx, c[i] * w))[:a.k]], 1))
                                                    for i in range(nq)])),
               "ratio_count_c_nn": float(np.mean([np.mean(cnt[i, np.lexsort((idx, c[i] * w))[:a.k]] /
                                                         np.maximum(c[i, np.lexsort((idx, c[i] * w))[:a.k]], 1))
                                                 for i in range(nq)]))}
        print(json.dumps(rep), flush=True)
        with open(a.log, "a") as f:
            f.write(json.dumps(rep) + "\n")
        Path(f"{out}.tight.i32").unlink()


if __name__ == "__main__":
    main()

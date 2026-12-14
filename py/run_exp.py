"""Runs zmknn on a dataset, checks exactness against brute force and a naive
Python reference, and reports cost and k-NN accuracy (for every k' <= k,
from the exact sorted top-k lists)."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from common import BIN, knn_vote, parse_stats, read_docs, read_results


def zm_naive(x: bytes, y: bytes) -> int:
    """Reference Ziv-Merhav cross-parsing count c(x|y) (quadratic, for checks only)."""
    i, cnt, n = 0, 0, len(x)
    while i < n:
        L = 0
        while i + L < n and x[i:i + L + 1] in y:
            L += 1
        i += max(L, 1)
        cnt += 1
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", default="test", help="query file stem inside --data (e.g. test_s1000)")
    ap.add_argument("--tree", default="-")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--bf", action="store_true")
    ap.add_argument("--bfea", action="store_true")
    ap.add_argument("--qf", type=int, default=0, help="q-gram closure filter with this Q (0 = off)")
    ap.add_argument("--dense-div", type=int, default=64)
    ap.add_argument("--weight", default="raw", choices=["raw", "log2len", "log2max"])
    ap.add_argument("--lazy", action="store_true", help="build doc automata on demand; chunked brute force")
    ap.add_argument("--bf-chunk", type=int, default=50000)
    ap.add_argument("--check-naive", type=int, default=0, help="number of queries to verify naively")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None, help="append the JSON report to this .jsonl file")
    ap.add_argument("--extra", default=None, help="JSON object merged into the report (e.g. few-shot tags)")
    a = ap.parse_args()

    data = Path(a.data)
    tag = (Path(a.tree).stem if a.tree != "-" else f"qf{a.qf}") + f"_{a.weight}_{a.test}"
    out = Path(a.out or data / "out" / tag)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(BIN), str(data / "train.bin"), str(data / f"{a.test}.bin"), a.tree, str(a.k), str(out),
           "--threads", str(a.threads), "--weight", a.weight]
    cmd += ["--bf"] if a.bf else []
    cmd += ["--bfea"] if a.bfea else []
    cmd += ["--qf", str(a.qf), "--dense-div", str(a.dense_div)] if a.qf else []
    cmd += ["--lazy", "--bf-chunk", str(a.bf_chunk)] if a.lazy else []
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(f"zmknn failed:\n{proc.stdout}\n{proc.stderr}")
    st = parse_stats(proc.stdout)

    methods = (["tree"] if a.tree != "-" else []) + (["qf"] if a.qf else [])
    methods += [m for m in ("bfea", "bf") if getattr(a, m)]
    primary = methods[0]
    dt, it = read_results(f"{out}.{primary}.txt")
    report = {"dataset": data.name, "test": a.test, "weight": a.weight, "k": a.k, "threads": a.threads,
              "lazy": a.lazy, "wall_sec": round(time.time() - t0, 2)}
    if a.extra:
        report.update(json.loads(a.extra))
    for key in ("n_train", "n_query", "train_chars", "query_chars", "sigma", "build_doc_aut_sec",
                "dict_nodes", "build_node_aut_sec", "node_states", "qf_Q", "qf_build_sec", "qf_grams",
                "qf_postings", "qf_dense", "qf_dense_mb", "qf_sparse_mb", "qf_filter_sec", "qf_verify_sec",
                "bfea_build_sec", "bf_build_sec"):
        if key in st:
            report[key] = st[key]
    full_steps = st["query_chars"] * st["n_train"]  # cost of a full brute-force scan
    for m in methods:
        report[f"{m}_sec"] = st[f"{m}_sec"]
        report[f"{m}_doc_eval_ratio"] = st[f"{m}_doc_evals"] / (st["n_query"] * st["n_train"])
        report[f"{m}_step_ratio"] = st[f"{m}_steps"] / full_steps
        if m != primary:
            d2, i2 = read_results(f"{out}.{m}.txt")
            report[f"exact_{primary}_vs_{m}"] = bool(np.array_equal(dt, d2) and np.array_equal(it, i2))
            report[f"speedup_{primary}_vs_{m}"] = st[f"{m}_sec"] / max(st[f"{primary}_sec"], 1e-9)

    if a.check_naive:
        train, test = read_docs(data / "train.bin"), read_docs(data / f"{a.test}.bin")
        rng = np.random.default_rng(0)
        ok = True

        def dist(x, y):
            w = {"log2len": np.log2(max(len(y), 2)), "log2max": np.log2(max(len(y), st["sigma"], 2))}.get(a.weight, 1.0)
            return zm_naive(x, y) * w

        for q in rng.choice(len(test), min(a.check_naive, len(test)), replace=False):
            for j in range(dt.shape[1]):
                ok &= abs(dist(test[q], train[it[q, j]]) - dt[q, j]) < 1e-9
            for y in rng.choice(len(train), 3, replace=False):  # random non-neighbours: must not beat k-th
                ok &= dist(test[q], train[y]) >= dt[q, -1] - 1e-9
        report["naive_check"] = bool(ok)

    ytr = np.load(data / "train_labels.npy")
    yte_path = data / f"{a.test}_labels.npy"
    if yte_path.exists():
        yte = np.load(yte_path)
        for kk in sorted({1, 3, 5, 10, a.k}):
            if kk <= a.k:
                report[f"acc@{kk}"] = float((knn_vote(it[:, :kk], dt[:, :kk], ytr) == yte).mean())

    print(json.dumps(report, indent=1))
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()

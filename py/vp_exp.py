"""Metric-tree competitors (bin/vpknn.exe): LZJD (exact VP-tree search) and gzip-NCD
(approximate VP-tree search). Reports times, the fraction of distance evaluations,
exactness / recall against brute force, and acc@k. Appends JSON to --log."""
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
    ap.add_argument("--dist", choices=["lzjd", "ncd"], required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--leaf", type=int, default=8)
    ap.add_argument("--no-bf", action="store_true", help="skip brute force (recall vs a saved bf file)")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    data = Path(a.data)
    out = data / "out" / f"vp_{a.test}_t{a.threads}"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / "bin" / "vpknn.exe"), str(data / "train.bin"), str(data / f"{a.test}.bin"), str(a.k), str(out),
           "--dist", a.dist, "--vp", "--leaf", str(a.leaf), "--threads", str(a.threads)]
    cmd += [] if a.no_bf else ["--bf"]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    st = parse_stats(p.stdout)
    dv, iv = read_results(f"{out}.{a.dist}_vp.txt")
    db, ib = read_results(f"{out}.{a.dist}_bf.txt")
    rep = {"dataset": data.name, "test": a.test, "method": f"vp-{a.dist}", "threads": a.threads, "k": a.k}
    for key in ("n_train", "n_query", "prep_sec", "lz_avg_phrases", "vp_build_sec", "vp_build_evals", "vp_sec",
                "vp_eval_ratio", "bf_sec"):
        if key in st:
            rep[key] = st[key]
    if "bf_sec" in st:
        rep["speedup_vp_vs_bf"] = st["bf_sec"] / max(st["vp_sec"], 1e-9)
    rep["exact_vp_vs_bf"] = bool(np.array_equal(dv, db) and np.array_equal(iv, ib))
    rep["recall@k"] = float(np.mean([len(set(iv[q]) & set(ib[q])) / a.k for q in range(len(iv))]))
    ytr = np.load(data / "train_labels.npy")
    yte = np.load(data / f"{a.test}_labels.npy")
    for name, (d, i) in (("vp", (dv, iv)), ("bf", (db, ib))):
        for kk in (1, 5, 10):
            rep[f"{name}_acc@{kk}"] = float((knn_vote(i[:, :kk], d[:, :kk], ytr) == yte).mean())
    print(json.dumps(rep))
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rep) + "\n")


if __name__ == "__main__":
    main()

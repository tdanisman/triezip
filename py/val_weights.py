"""Selects the document weight w(y) on a validation split of the TRAINING data only:
min(1000, n/5) training documents (seed 0) become validation queries against the rest.
Runs the exact q-filter search for each weight and logs k-NN accuracy (k = 1, 3, 5, 10)."""
import argparse
import json
import subprocess
import sys

import numpy as np

from common import ROOT, read_docs, write_docs
from single_thread import LAZY, qf_for

ALL = ["r8", "ohsumed", "20ng", "kinnews_dedup", "swahili", "ag", "dbpedia", "yahoo",
       "gb_worm", "gb_coding", "gb_nontata", "gb_cohn", "gb_ocr", "gb_reg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=ALL)
    ap.add_argument("--weights", nargs="*", default=["raw", "log2len", "log2max"])
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--log", default=str(ROOT / "results" / "val_weights.jsonl"))
    a = ap.parse_args()
    for name in a.datasets:
        src = ROOT / "data" / name
        val = ROOT / "data" / "val" / name
        if not (val / "test_v.bin").exists():
            train = read_docs(src / "train.bin")
            y = np.load(src / "train_labels.npy")
            n = len(train)
            rng = np.random.default_rng(0)
            pick = np.sort(rng.choice(n, min(1000, n // 5), replace=False))
            rest = np.setdiff1d(np.arange(n), pick)
            val.mkdir(parents=True, exist_ok=True)
            write_docs(val / "train.bin", [train[i] for i in rest])
            np.save(val / "train_labels.npy", y[rest])
            write_docs(val / "test_v.bin", [train[i] for i in pick])
            np.save(val / "test_v_labels.npy", y[pick])
        for w in a.weights:
            cmd = [sys.executable, str(ROOT / "py" / "run_exp.py"), "--data", str(val), "--test", "test_v",
                   "--qf", str(qf_for(name)), "--weight", w, "--threads", str(a.threads), "--k", "10",
                   "--log", a.log, "--extra", json.dumps({"dataset": name, "split": "val"})]
            cmd += ["--lazy"] if name in LAZY else []
            subprocess.run(cmd, check=True, capture_output=True)
            print(name, w, "done", flush=True)


if __name__ == "__main__":
    main()

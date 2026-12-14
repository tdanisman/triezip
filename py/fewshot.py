"""Few-shot setting: m training documents per class (m in --shots, --seeds random draws),
the same 1000 test queries. Methods: ZM k-NN (q-filter, exact), gzip-NCD k-NN (C++),
TF-IDF cosine k-NN and TF-IDF linear SVM. Appends JSON lines to --log."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import ROOT, knn_vote, read_docs, read_results, write_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ag", "dbpedia", "yahoo", "swahili", "kinnews_dedup", "r8"])
    ap.add_argument("--shots", nargs="*", type=int, default=[5, 10, 50, 100])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--log", default=str(ROOT / "results" / "fewshot.jsonl"))
    a = ap.parse_args()
    for name in a.datasets:
        src = ROOT / "data" / name
        train = read_docs(src / "train.bin")
        ytr = np.load(src / "train_labels.npy")
        classes = np.unique(ytr)
        for m in a.shots:
            for seed in range(a.seeds):
                rng = np.random.default_rng(1000 * m + seed)
                pick = np.concatenate([rng.choice(np.flatnonzero(ytr == c), min(m, int((ytr == c).sum())),
                                                  replace=False) for c in classes])
                pick.sort()
                d = ROOT / "data" / "fewshot" / name / f"m{m}_r{seed}"
                d.mkdir(parents=True, exist_ok=True)
                write_docs(d / "train.bin", [train[i] for i in pick])
                np.save(d / "train_labels.npy", ytr[pick])
                for f in ("test_s1000.bin", "test_s1000_labels.npy"):
                    if not (d / f).exists():
                        shutil.copy(src / f, d / f)
                tag = {"dataset": name, "shots": m, "seed": seed, "n_train": int(len(pick))}
                yte = np.load(d / "test_s1000_labels.npy")
                yfs = ytr[pick]
                k = 10 if len(pick) >= 10 else len(pick)
                # ZM (exact k-NN with the q-filter)
                subprocess.run([sys.executable, str(ROOT / "py" / "run_exp.py"), "--data", str(d), "--test",
                                "test_s1000", "--qf", "4", "--weight", "log2max", "--threads", str(a.threads),
                                "--k", str(k), "--log", a.log, "--extra", json.dumps(dict(tag, method="zm"))],
                               check=True, capture_output=True)
                # gzip-NCD
                out = d / "gzip"
                subprocess.run([str(ROOT / "bin" / "ncdknn.exe"), str(d / "train.bin"), str(d / "test_s1000.bin"),
                                str(k), str(out), "--threads", str(a.threads)], check=True, capture_output=True)
                dist, idx = read_results(f"{out}.gzip.txt")
                rep = dict(tag, method="gzip-ncd-c")
                for kk in (1, 5, 10):
                    if kk <= k:
                        rep[f"acc@{kk}"] = float((knn_vote(idx[:, :kk], dist[:, :kk], yfs) == yte).mean())
                with open(a.log, "a") as f:
                    f.write(json.dumps(rep) + "\n")
                # TF-IDF k-NN + SVM
                subprocess.run([sys.executable, str(ROOT / "py" / "tfidf_baseline.py"), "--data", str(d),
                                "--k", str(k), "--log", a.log, "--extra", json.dumps(tag)], check=True,
                               capture_output=True)
                print(name, m, seed, "done", flush=True)


if __name__ == "__main__":
    main()

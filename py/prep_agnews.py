"""Converts AG News parquet (Hugging Face fancyzhx/ag_news) to the zmknn binary format.

Writes <out>/train.bin, test.bin, train_labels.npy, test_labels.npy.
Subsets are drawn uniformly at random (seeded); --train/--test 0 = all.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, write_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "agnews" / "raw"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=0)
    ap.add_argument("--test", type=int, default=0)
    ap.add_argument("--lower", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    for split, n in (("train", a.train), ("test", a.test)):
        d = pd.read_parquet(Path(a.raw) / f"{split}.parquet")
        if n and n < len(d):
            d = d.iloc[np.sort(rng.choice(len(d), n, replace=False))]
        texts = d.text.str.lower() if a.lower else d.text
        write_docs(out / f"{split}.bin", [t.encode("utf-8") for t in texts])
        np.save(out / f"{split}_labels.npy", d.label.to_numpy())
        print(f"{split}: {len(d)} docs, mean len {d.text.str.len().mean():.0f}")


if __name__ == "__main__":
    main()

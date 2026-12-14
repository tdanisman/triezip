"""Shared I/O helpers for the experiments."""
import os
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def exe(name):
    """Path of a compiled program in bin/ (name.exe on Windows, name elsewhere)."""
    return ROOT / "bin" / (name + (".exe" if os.name == "nt" else ""))


BIN = exe("zmknn")


def write_docs(path, docs):
    """docs: list[bytes]. Format: uint32 n, then (uint32 len, bytes) records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(docs)))
        for d in docs:
            f.write(struct.pack("<I", len(d)))
            f.write(d)


def read_docs(path):
    docs = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (L,) = struct.unpack("<I", f.read(4))
            docs.append(f.read(L))
    return docs


def read_results(path):
    """Returns (dist float64, idx int64) arrays of shape (n_query, k)."""
    rows = [line.split() for line in open(path) if line.strip()]
    dist = np.array([[float(v) for v in r[0::2]] for r in rows])
    idx = np.array([[int(v) for v in r[1::2]] for r in rows], dtype=np.int64)
    return dist, idx


def parse_stats(text):
    out = {}
    for line in text.splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            try:
                out[key] = float(val) if "." in val else int(val)
            except ValueError:
                out[key] = val
    return out


def knn_vote(idx, dist, train_labels):
    """Majority vote; ties broken by the smallest (dist, rank) neighbour."""
    preds = []
    for row_i, row_d in zip(idx, dist):
        labs = train_labels[row_i]
        vals, counts = np.unique(labs, return_counts=True)
        best = vals[counts == counts.max()]
        if len(best) == 1:
            preds.append(best[0])
        else:
            for lab in labs:  # rows are sorted by (dist, idx)
                if lab in best:
                    preds.append(lab)
                    break
    return np.array(preds)

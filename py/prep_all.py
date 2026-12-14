"""Converts the raw benchmark files to the zmknn binary format.

For each dataset writes data/<name>/{train,test}.bin and *_labels.npy, plus
test_s<N>.bin / test_s<N>_labels.npy random query subsets, and prints
duplicate statistics (exact text matches).
Field joins: title + ' ' + content (DBpedia, KinNews); title + ' ' + content +
' ' + answer (Yahoo). R8: train + val merged (Text-GCN split 5,485 / 2,189).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, write_docs

D = ROOT / "data"


def join(*cols):
    out = cols[0].fillna("").astype(str)
    for c in cols[1:]:
        out = out + " " + c.fillna("").astype(str)
    return out.str.strip()


def load(name):
    r = D / name / "raw"
    if name == "ag":
        tr, te = (pd.read_parquet(D / "agnews" / "raw" / f"{s}.parquet") for s in ("train", "test"))
        return (tr.text, tr.label), (te.text, te.label)
    if name == "20ng":
        tr, te = (pd.read_json(r / f"{s}.jsonl", lines=True) for s in ("train", "test"))
        return (tr.text, tr.label), (te.text, te.label)
    if name == "r8":
        tr = pd.concat([pd.read_csv(r / "train.csv"), pd.read_csv(r / "val.csv")], ignore_index=True)
        te = pd.read_csv(r / "test.csv")
        return (tr.text, tr.label), (te.text, te.label)
    if name in ("ohsumed", "swahili"):
        tr, te = (pd.read_parquet(r / f"{s}-00000-of-00001.parquet") for s in ("train", "test"))
        return (tr.text, tr.label), (te.text, te.label)
    if name == "kinnews":
        tr, te = (pd.read_parquet(r / f"{s}.parquet") for s in ("train", "test"))
        return (join(tr.title, tr.content), tr.label), (join(te.title, te.content), te.label)
    if name == "kinnews_dedup":
        # exact-duplicate texts removed from train (first kept); test texts seen in train dropped
        (xtr, ytr), (xte, yte) = load("kinnews")
        keep = ~xtr.duplicated()
        xtr, ytr = xtr[keep].reset_index(drop=True), ytr[keep].reset_index(drop=True)
        keep = ~xte.isin(set(xtr)) & ~xte.duplicated()
        return (xtr, ytr), (xte[keep].reset_index(drop=True), yte[keep].reset_index(drop=True))
    if name == "dbpedia":
        tr, te = (pd.read_parquet(r / f"{s}-00000-of-00001.parquet") for s in ("train", "test"))
        return (join(tr.title, tr.content), tr.label), (join(te.title, te.content), te.label)
    if name == "yahoo":
        tr = pd.concat([pd.read_parquet(r / f"train-0000{i}-of-00002.parquet") for i in (0, 1)], ignore_index=True)
        te = pd.read_parquet(r / "test-00000-of-00001.parquet")
        f = lambda d: join(d.question_title, d.question_content, d.best_answer)
        return (f(tr), tr.topic), (f(te), te.topic)
    if name in GB:
        # Genomic Benchmarks (Gresova et al. 2023), parquet conversion with the sequences
        r = D / "dna_raw" / GB[name]
        tr, te = (pd.read_parquet(r / f"{s}.parquet") for s in ("train", "test"))
        return (tr.seq, tr.label), (te.seq, te.label)
    raise ValueError(name)


GB = {"gb_worm": "demo_human_or_worm", "gb_coding": "demo_coding_vs_intergenomic_seqs",
      "gb_nontata": "human_nontata_promoters", "gb_cohn": "human_enhancers_cohn",
      "gb_ocr": "human_ocr_ensembl", "gb_reg": "human_ensembl_regulatory"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--samples", default="1000", help="comma-separated query subset sizes")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for name in a.names:
        (xtr, ytr), (xte, yte) = load(name)
        out = D / name
        btr = [t.encode("utf-8") for t in xtr]
        bte = [t.encode("utf-8") for t in xte]
        write_docs(out / "train.bin", btr)
        write_docs(out / "test.bin", bte)
        np.save(out / "train_labels.npy", ytr.to_numpy())
        np.save(out / "test_labels.npy", yte.to_numpy())
        rng = np.random.default_rng(a.seed)
        for s in (int(v) for v in a.samples.split(",")):
            if s < len(bte):
                idx = np.sort(rng.choice(len(bte), s, replace=False))
                write_docs(out / f"test_s{s}.bin", [bte[i] for i in idx])
                np.save(out / f"test_s{s}_labels.npy", yte.to_numpy()[idx])
        trset = set(btr)
        dup_tr = len(btr) - len(trset)
        te_in_tr = sum(t in trset for t in bte)
        lens = np.array([len(t) for t in btr])
        print(f"{name:8s} train={len(btr):>9,} test={len(bte):>7,} classes={ytr.nunique():>3} "
              f"avg_bytes={lens.mean():7.0f} total_MB={lens.sum() / 1e6:7.1f} "
              f"dup_train={dup_tr / len(btr):.3%} test_in_train={te_in_tr / len(bte):.3%}", flush=True)


if __name__ == "__main__":
    main()

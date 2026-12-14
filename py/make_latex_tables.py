"""Writes the LaTeX tables of the paper (paper/tables/*.tex) directly from results/*.jsonl,
so that no number is copied by hand."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "paper" / "tables"
TEXT = ["r8", "ohsumed", "20ng", "kinnews_dedup", "swahili", "ag", "dbpedia", "yahoo"]
DNA = ["gb_worm", "gb_coding", "gb_nontata", "gb_cohn", "gb_ocr", "gb_reg"]
ALL = TEXT + DNA
NAME = {"r8": "R8", "ohsumed": "Ohsumed", "20ng": "20NG", "kinnews": "KINNEWS", "kinnews_dedup": "KINNEWS-dedup",
        "swahili": "SwahiliNews", "ag": "AG News", "dbpedia": "DBpedia", "yahoo": "Yahoo! Answers",
        "gb_worm": "HumanOrWorm", "gb_coding": "CodingVsInterg.", "gb_nontata": "NonTATAProm.",
        "gb_cohn": "EnhancersCohn", "gb_ocr": "OCREnsembl", "gb_reg": "RegulatoryEns."}


def load(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()] if p.exists() else []


def zm_s1000():
    """ZM rows on the 1000-query samples (final weight), keyed by dataset."""
    z = {}
    for f in ("s1000.jsonl", "large.jsonl", "large2.jsonl", "dna.jsonl", "rule_s1000.jsonl"):  # last wins
        for r in load(f):
            if r.get("weight") == "log2max" and r.get("test") == "test_s1000" and "extra" not in r:
                z[r["dataset"]] = r
    return z


def write(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sep(v):
    return f"{v:,}".replace(",", "{,}")


def t_datasets(z):
    rows = []
    for d in ALL:
        r = z[d]
        ncls = len(np.unique(np.load(ROOT / "data" / d / "train_labels.npy")))
        nte = len(np.load(ROOT / "data" / d / "test_labels.npy"))
        dom = "DNA" if d.startswith("gb_") else "text"
        rows.append(f"{NAME[d]} & {dom} & {ncls} & {sep(r['n_train'])} & {sep(nte)} & "
                    f"{r['train_chars'] / r['n_train']:.0f} & {r['sigma']} \\\\")
        if d == TEXT[-1]:
            rows.append("\\midrule")
    write("datasets", rows)


RULE_Q = {"kinnews_dedup": 5, "gb_cohn": 7}  # Eq. (q) where it differs from the per-domain default


def single_rows():
    """Single-thread ZM and gzip rows per dataset; ZM rows of RULE_Q datasets come from the rule runs."""
    zm, gz = defaultdict(list), defaultdict(list)
    for r in load("single_rep.jsonl") + load("dna_single.jsonl"):
        (gz if r.get("method") == "gzip-ncd-c" else zm)[r["dataset"]].append(r)
    rule = defaultdict(list)
    for r in load("single_rule.jsonl"):
        rule[r["dataset"]].append(r)
    for d, q in RULE_Q.items():
        if rule[d]:
            assert all(r["qf_Q"] == q for r in rule[d])
            zm[d] = rule[d]
    return zm, gz


def t_single():
    out = []
    zm, gz = single_rows()
    pm = lambda v: f"{np.mean(v):.1f}\\,$\\pm$\\,{np.std(v, ddof=1):.1f}"
    for d in ALL:
        Z, G = zm[d], gz[d]
        nq = Z[0]["n_query"]
        qf = [1000 * r["qf_sec"] / nq for r in Z]
        be = [1000 * r["bfea_sec"] / nq for r in Z]
        g = [1000 * r["gzip_sec"] / r["n_query"] for r in G]
        pre = np.mean([r["qf_build_sec"] + r.get("build_doc_aut_sec", 0) for r in Z])
        brk = (pre - np.mean([r["prep_sec"] for r in G])) / ((np.mean(g) - np.mean(qf)) / 1000)
        ex = all(r["exact_qf_vs_bfea"] for r in Z)
        out.append(f"{NAME[d]} & {Z[0]['qf_Q']} & {pm(qf)} & {pm(be)} & {pm(g)} & {np.mean(be) / np.mean(qf):.1f} & "
                   f"{np.mean(g) / np.mean(qf):.0f} & {pre:.1f} & {int(np.ceil(brk))} & {'yes' if ex else 'NO'} \\\\")
        if d == TEXT[-1]:
            out.append("\\midrule")
    write("single", out)


def t_parallel(z):
    gz = {r["dataset"]: r for r in load("text_gzip24.jsonl") + load("dna_gzip.jsonl")
          if r.get("method") == "gzip-ncd-c" and r.get("threads") == 24 and r.get("test") == "test_s1000"}
    out = []
    for d in ALL:
        r = z[d]
        g = gz[d]["gzip_sec"]
        out.append(f"{NAME[d]} & {r['qf_sec']:.2f} & {r['bfea_sec']:.2f} & {g:,.0f} & {r['speedup_qf_vs_bfea']:.1f} & "
                   f"{g / r['qf_sec']:.0f} & {r['qf_doc_eval_ratio']:.1e} & {'yes' if r['exact_qf_vs_bfea'] else 'NO'} \\\\"
                   .replace("e-0", "e-").replace(",", "{,}"))
        if d == TEXT[-1]:
            out.append("\\midrule")
    write("parallel", out)


def t_trees():
    lz = {r["dataset"]: r for r in load("vp.jsonl") + load("dna_vp.jsonl") if r["method"] == "vp-lzjd"}
    nc = {r["dataset"]: r for r in load("vp.jsonl") if r["method"] == "vp-ncd"}
    out = []
    for d in ALL:
        a, b = lz.get(d), nc.get(d)
        cb = f"{b['vp_eval_ratio']:.3f} & {b['speedup_vp_vs_bf']:.2f} & {b['recall@k']:.3f}" if b else "-- & -- & --"
        out.append(f"{NAME[d]} & {a['vp_eval_ratio']:.3f} & {a['speedup_vp_vs_bf']:.2f} & {cb} \\\\")
        if d == TEXT[-1]:
            out.append("\\midrule")
    write("trees", out)


def t_qabl():
    rows = [r for r in load("ablation.jsonl") + load("dna_ablation.jsonl") if "dense_div" not in r]
    by = defaultdict(dict)
    for r in rows:
        by[r["dataset"]][r["qf_Q"]] = r
    out = []
    for d in ["r8", "20ng", "kinnews_dedup", "swahili", "ag", "dbpedia", "gb_worm", "gb_cohn"]:
        cells = []
        for q in range(3, 9):
            r = by[d].get(q)
            cells.append(f"{1000 * r['qf_sec'] / r['n_query']:.1f} ({r['qf_doc_eval_ratio']:.0e})".replace("e-0", "e-").replace("(1e+00)", "(1)")
                         if r else "--")
        out.append(f"{NAME[d]} & " + " & ".join(cells) + " \\\\")
    write("qabl", out)


def gzip_acc(d):
    """1-NN and 5-NN accuracy of the C++ gzip k-NN lists on the 1000 queries (same vote as ZM)."""
    from common import knn_vote, read_results
    data = ROOT / "data" / d
    dist, idx = read_results(data / "out" / "gzipc_test_s1000_t24.gzip.txt")
    ytr, yte = np.load(data / "train_labels.npy"), np.load(data / "test_s1000_labels.npy")
    return {f"acc@{k}": float((knn_vote(idx[:, :k], dist[:, :k], ytr) == yte).mean()) for k in (1, 5)}


def t_accuracy(z):
    gz = {d: gzip_acc(d) for d in ALL}  # C++ gzip k-NN, the implementation timed and tested in Table stats
    lz = {r["dataset"]: r for r in load("vp.jsonl") + load("dna_vp.jsonl") if r["method"] == "vp-lzjd"}
    tf = {r["dataset"]: r for r in load("tfidf.jsonl") + load("dna_tfidf.jsonl")}
    out = []
    for d in ALL:
        cells = [z[d]["acc@1"], z[d]["acc@5"], gz[d]["acc@1"], gz[d]["acc@5"], lz[d]["bf_acc@1"], lz[d]["bf_acc@5"]]
        best = max(range(6), key=lambda i: cells[i])
        s = [f"\\textbf{{{v:.3f}}}" if abs(v - cells[best]) < 1e-12 else f"{v:.3f}" for v in cells]
        t = tf[d]
        out.append(f"{NAME[d]} & " + " & ".join(s) +
                   f" & {t['knn_acc@1']:.3f} & {t['knn_acc@5']:.3f} & {t['svm_acc']:.3f} \\\\")
        if d == TEXT[-1]:
            out.append("\\midrule")
    write("accuracy", out)


def t_fewshot():
    acc = defaultdict(list)
    for r in load("fewshot.jsonl"):
        key = (r["dataset"], r["shots"])
        if r["method"] == "zm":
            acc[key + ("zm",)].append(r["acc@1"])
        elif r["method"] == "gzip-ncd-c":
            acc[key + ("gz",)].append(r["acc@1"])
        elif r["method"] == "tfidf":
            acc[key + ("tk",)].append(r["knn_acc@1"])
            acc[key + ("svm",)].append(r["svm_acc"])
    out = []
    for d in ["r8", "kinnews_dedup", "swahili", "ag", "dbpedia", "yahoo"]:
        for m in (5, 100):
            cells = [f"{np.mean(acc[(d, m, x)]):.3f}\\,$\\pm$\\,{np.std(acc[(d, m, x)], ddof=1):.3f}"
                     for x in ("zm", "gz", "tk", "svm")]
            out.append(f"{NAME[d]} & {m} & " + " & ".join(cells) + " \\\\")
    write("fewshot", out)


def fe(v):
    """Compact scientific notation for small fractions."""
    return f"{v:.1e}".replace("e-0", "e-") if v < 0.01 else f"{v:.3f}"


def t_tight():
    by = {r["dataset"]: r for r in load("tightness.jsonl")}
    out = []
    for d in ALL:
        r = by[d]
        v = r["verified_frac"]
        out.append(f"{NAME[d]} & {r['Q']} & {r['n_query']} & {fe(v['count'])} & {fe(v['disjoint'])} & {fe(v['cQ'])} & "
                   f"{r['ratio_count_c_nn']:.2f} & {r['ratio_disjoint_c_nn']:.2f} & {r['ratio_cQ_c_nn']:.2f} \\\\")
        if d == TEXT[-1]:
            out.append("\\midrule")
    write("tight", out)


def t_ksweep():
    by = {r["dataset"]: r for r in load("ksweep.jsonl")}
    out = []
    for d in ALL:
        r = by[d]
        sp = [r[f"bfea_sec_k{k}"] / r[f"qf_sec_k{k}"] for k in (1, 5, 10, 50)]
        ex = all(r[f"exact_k{k}"] for k in (1, 5, 10, 50))
        out.append(f"{NAME[d]} & " + " & ".join(f"{fe(r[f'qf_ver_k{k}'])}" for k in (1, 50)) + " & " +
                   " & ".join(f"{v:.1f}" for v in sp) +
                   f" & {r['peak_mb_after_qf'] / 1024:.2f} & {'yes' if ex else 'NO'} \\\\")
        if d == TEXT[-1]:
            out.append("\\midrule")
    write("ksweep", out)


def t_valweights():
    w = defaultdict(dict)
    for r in load("val_weights.jsonl"):
        w[r["dataset"]][r["weight"]] = r
    out = []
    for d in ALL:
        cells = [w[d][m] for m in ("raw", "log2len", "log2max")]
        best1 = max(c["acc@1"] for c in cells)
        best5 = max(c["acc@5"] for c in cells)
        f = lambda v, b: f"\\textbf{{{v:.3f}}}" if abs(v - b) < 1e-12 else f"{v:.3f}"
        out.append(f"{NAME[d]} & {cells[0]['n_query']} & " +
                   " & ".join(f"{f(c['acc@1'], best1)} / {f(c['acc@5'], best5)}" for c in cells) + " \\\\")
        if d == TEXT[-1]:
            out.append("\\midrule")
    write("weights", out)


if __name__ == "__main__":
    z = zm_s1000()
    t_datasets(z)
    t_single()
    t_parallel(z)
    t_trees()
    t_qabl()
    t_tight()
    import os
    if (ROOT / "results" / "ksweep.jsonl").exists():
        t_ksweep()
    if (ROOT / "results" / "val_weights.jsonl").exists():
        t_valweights()
    t_accuracy(z)
    t_fewshot()
    for f in sorted(OUT.glob("*.tex")):
        print(f.name, len(f.read_text(encoding="utf-8").splitlines()))

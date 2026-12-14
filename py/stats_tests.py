"""Statistical tests for the accuracy comparison (paper Section 'Accuracy').

Per dataset: exact McNemar test (two-sided binomial test on the discordant queries) of 5-NN
predictions, ZM vs gzip and ZM vs LZJD, on the same 1000 queries, Holm-corrected over the 14 datasets.
Across datasets: Wilcoxon signed-rank test on the 14 paired 5-NN accuracies (Demsar, 2006).
Predictions are recomputed from the saved neighbour lists with the same vote as the tables, and the
recomputed accuracies are checked against the logged ones. Writes results/stats.json and
paper/tables/stats.tex."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

from common import knn_vote, read_results
from make_latex_tables import ALL, NAME, TEXT, load, zm_s1000

ROOT = Path(__file__).resolve().parents[1]
K = 5


def first(*paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(paths[0])


def preds(path, ytr, k=K):
    d, i = read_results(path)
    return knn_vote(i[:, :k], d[:, :k], ytr)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, j in enumerate(order):
        run = max(run, (len(p) - rank) * p[j])
        adj[j] = min(1.0, run)
    return adj


def mcnemar(a_ok, b_ok):
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def main():
    z = zm_s1000()
    gz_log = {r["dataset"]: r for r in load("gzip_s1000.jsonl") + load("dna_gzip.jsonl") if r.get("test") == "test_s1000"}
    lz_log = {r["dataset"]: r for r in load("vp.jsonl") + load("dna_vp.jsonl") if r["method"] == "vp-lzjd"}
    rows = []
    for d in ALL:
        data = ROOT / "data" / d
        ytr, yte = np.load(data / "train_labels.npy"), np.load(data / "test_s1000_labels.npy")
        q = z[d]["qf_Q"]
        zp = preds(first(data / "out" / f"qf{q}_log2max_test_s1000.qf.txt", data / "out" / f"qf{q}_log2max_test_s1000.bfea.txt"), ytr)
        gp = preds(data / "out" / "gzipc_test_s1000_t24.gzip.txt", ytr)
        lp = preds(data / "out" / "vp_test_s1000_t24.lzjd_bf.txt", ytr)
        zo, go, lo = zp == yte, gp == yte, lp == yte
        r = {"dataset": d, "zm": zo.mean(), "gzip": go.mean(), "lzjd": lo.mean(),
             "zm_logged": z[d]["acc@5"], "gzip_logged": gz_log[d]["acc@5"], "lzjd_logged": lz_log[d]["bf_acc@5"]}
        r["zm_vs_gzip"] = mcnemar(zo, go)
        r["zm_vs_lzjd"] = mcnemar(zo, lo)
        rows.append(r)
    for key in ("zm_vs_gzip", "zm_vs_lzjd"):
        adj = holm([r[key][2] for r in rows])
        for r, a in zip(rows, adj):
            r[key + "_holm"] = float(a)
    summary = {}
    for other in ("gzip", "lzjd"):
        a = np.array([r["zm"] for r in rows])
        b = np.array([r[other] for r in rows])
        res = wilcoxon(a, b)
        summary[f"wilcoxon_zm_vs_{other}"] = {"statistic": float(res.statistic), "p": float(res.pvalue),
                                              "wins": int(np.sum(a > b)), "ties": int(np.sum(a == b)),
                                              "losses": int(np.sum(a < b))}
    for r in rows:
        r["zm_vs_gzip"] = list(r["zm_vs_gzip"])
        r["zm_vs_lzjd"] = list(r["zm_vs_lzjd"])
        for k in ("zm", "gzip", "lzjd"):
            r[k] = float(r[k])
    (ROOT / "results" / "stats.json").write_text(json.dumps({"k": K, "rows": rows, "summary": summary}, indent=1))

    fmt = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
    out = []
    for r in rows:
        g, l = r["zm_vs_gzip"], r["zm_vs_lzjd"]
        out.append(f"{NAME[r['dataset']]} & {100 * (r['zm'] - r['gzip']):+.1f} & {g[0]} / {g[1]} & {fmt(r['zm_vs_gzip_holm'])} & "
                   f"{100 * (r['zm'] - r['lzjd']):+.1f} & {l[0]} / {l[1]} & {fmt(r['zm_vs_lzjd_holm'])} \\\\")
        if r["dataset"] == TEXT[-1]:
            out.append("\\midrule")
    (ROOT / "paper" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "paper" / "tables" / "stats.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['dataset']:14s} zm {r['zm']:.3f} ({r['zm_logged']:.3f})  gzip {r['gzip']:.3f} ({r['gzip_logged']:.3f})  "
              f"lzjd {r['lzjd']:.3f} ({r['lzjd_logged']:.3f})  vs gzip {r['zm_vs_gzip']} holm {r['zm_vs_gzip_holm']:.4f}  "
              f"vs lzjd {r['zm_vs_lzjd']} holm {r['zm_vs_lzjd_holm']:.4f}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

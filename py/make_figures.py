"""Paper figures (static PDF for print) from results/*.jsonl.
Fig. 1: single-thread cost per query, three methods, log scale (dot plot).
Fig. 2: fraction of the collection verified vs trie depth Q (text vs DNA).
Colours: first three slots of the reference categorical palette (validated all-pairs,
light mode); marker shapes give a second channel for grey-scale print."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_latex_tables import ALL, DNA, NAME, TEXT, load, single_rows, zm_s1000

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
W = 372 / 72  # text width of the KAIS template in inches: figures are drawn at final size

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def dot_plot(rows, xlabel, xlim, out):
    """rows: (name, zm_qf, zm_bfea, gzip) in the same unit; one row per dataset, text first."""
    fig, ax = plt.subplots(figsize=(W, 4.4))
    y = np.arange(len(rows))[::-1].astype(float)
    y[len(TEXT):] -= 0.6  # small gap between the text and DNA groups
    for i, (_, a, b, c) in enumerate(rows):
        ax.plot([a, c], [y[i], y[i]], color=GRID, lw=2, zorder=1, solid_capstyle="round")
    series = [("ZM-QF (ours)", 1, BLUE, "o"), ("ZM-BF-EA", 2, ORANGE, "s"), ("gzip $k$-NN (C++)", 3, AQUA, "^")]
    for label, j, col, mk in series:
        ax.scatter([r[j] for r in rows], y, s=34, color=col, marker=mk, label=label, zorder=3,
                   edgecolors="white", linewidths=0.8)
    for i, r in enumerate(rows):  # selective direct label: the speed-up over gzip only
        ax.text(r[3] * 1.25, y[i], f"{r[3] / r[1]:.0f}×", va="center", ha="left", color=INK2, fontsize=8)
    ax.set_yticks(y, [r[0] for r in rows], color=INK)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axhline((y[len(TEXT) - 1] + y[len(TEXT)]) / 2, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.text(xlim[1] * 0.95, y[0] + 0.55, "text", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.text(xlim[1] * 0.95, y[len(TEXT)] + 0.35, "DNA", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.09), ncol=3, frameon=False, handletextpad=0.3,
              columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(OUT / f"{out}.pdf")
    fig.savefig(OUT / f"{out}.png", dpi=200)


def fig_speed():
    zm, gz = single_rows()
    rows = []
    for d in ALL:
        nq = zm[d][0]["n_query"]
        rows.append((NAME[d], np.mean([1000 * r["qf_sec"] / nq for r in zm[d]]),
                     np.mean([1000 * r["bfea_sec"] / nq for r in zm[d]]),
                     np.mean([1000 * r["gzip_sec"] / r["n_query"] for r in gz[d]])))
    dot_plot(rows, "Milliseconds per query, one thread (log scale)", (0.7, 1.2e5), "speed")


def fig_parallel():
    z = zm_s1000()
    gz = {r["dataset"]: r for r in load("text_gzip24.jsonl") + load("dna_gzip.jsonl")
          if r.get("method") == "gzip-ncd-c" and r.get("threads") == 24 and r.get("test") == "test_s1000"}
    rows = [(NAME[d], z[d]["qf_sec"], z[d]["bfea_sec"], gz[d]["gzip_sec"]) for d in ALL if d in gz]
    if len(rows) < len(ALL):
        print("fig_parallel: gzip missing for", [d for d in ALL if d not in gz])
        return
    dot_plot(rows, "Wall time for 1,000 queries in seconds, 24 threads (log scale)", (0.03, 1e4), "parallel")


def fig_q():
    rows = [r for r in load("ablation.jsonl") + load("dna_ablation.jsonl") if "dense_div" not in r]
    by = defaultdict(dict)
    for r in rows:
        by[r["dataset"]][r["qf_Q"]] = r["qf_doc_eval_ratio"]
    fig, ax = plt.subplots(figsize=(W, 3.5))
    ends = []
    for d in ["r8", "20ng", "kinnews_dedup", "swahili", "ag", "dbpedia", "gb_worm", "gb_cohn"]:
        qs = sorted(by[d])
        dna = d.startswith("gb_")
        col, mk = (ORANGE, "s") if dna else (BLUE, "o")
        ax.plot(qs, [by[d][q] for q in qs], color=col, lw=2, marker=mk, ms=4.5, mec="white", mew=0.8)
        ends.append([qs[-1], by[d][qs[-1]], NAME[d]])
    # direct labels at line ends, nudged apart in log space so they do not collide
    gap = 0.42  # minimum label spacing in decades
    for q in sorted({e[0] for e in ends}):
        grp = sorted([e for e in ends if e[0] == q], key=lambda e: e[1])
        pos = [np.log10(e[1]) for e in grp]
        for _ in range(50):  # spread overlapping labels symmetrically around their points
            for i in range(1, len(pos)):
                if pos[i] - pos[i - 1] < gap:
                    m = (pos[i] + pos[i - 1]) / 2
                    pos[i - 1], pos[i] = m - gap / 2, m + gap / 2
        for e, lv in zip(grp, pos):
            ax.annotate(e[2], (q, e[1]), (q + 0.35, 10 ** lv), va="center", fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0, shrinkB=3))
    ax.set_yscale("log")
    ax.set_xlabel("Trie depth $Q$")
    ax.set_ylabel("Fraction of collection verified")
    ax.set_xticks(range(3, 9))
    ax.set_xlim(2.8, 9.9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=BLUE, lw=2, marker="o", ms=4.5, mec="white"),
               Line2D([], [], color=ORANGE, lw=2, marker="s", ms=4.5, mec="white")],
              ["text ($\\sigma$ = 27–209)", "DNA ($\\sigma$ = 4–5)"], frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "qdepth.pdf")
    fig.savefig(OUT / "qdepth.png", dpi=200)


def end_labels(ax, ends, x_text, gap, log=True):
    """Direct labels at line ends, nudged apart so they do not collide. ends: [x, y, name]."""
    grp = sorted(ends, key=lambda e: e[1])
    f = (lambda v: np.log10(v)) if log else (lambda v: v)
    g = (lambda v: 10 ** v) if log else (lambda v: v)
    pos = [f(e[1]) for e in grp]
    for _ in range(100):
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                m = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = m - gap / 2, m + gap / 2
    for e, lv in zip(grp, pos):
        ax.annotate(e[2], (e[0], e[1]), (x_text, g(lv)), va="center", fontsize=7, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0, shrinkB=3))


def fig_tradeoff():
    """Accuracy difference to gzip k-NN against the speed-up over it (same queries, 24 threads)."""
    z = zm_s1000()
    gz = {r["dataset"]: r for r in load("text_gzip24.jsonl") + load("dna_gzip.jsonl")
          if r.get("method") == "gzip-ncd-c" and r.get("threads") == 24 and r.get("test") == "test_s1000"}
    st = {r["dataset"]: r for r in json.loads((ROOT / "results" / "stats.json").read_text())["rows"]}
    fig, ax = plt.subplots(figsize=(W, 3.6))
    ax.axhline(0, color=INK2, lw=0.6)
    pts = []
    for d in ALL:
        x = gz[d]["gzip_sec"] / z[d]["qf_sec"]
        y = 100 * (st[d]["zm"] - st[d]["gzip"])
        dna = d.startswith("gb_")
        col, mk = (ORANGE, "s") if dna else (BLUE, "o")
        sig = st[d]["zm_vs_gzip_holm"] < 0.05
        ax.scatter([x], [y], s=38, marker=mk, zorder=3, linewidths=1.2,
                   color=col if sig else "white", edgecolors=col)
        pts.append((x, y, NAME[d]))
    # labels: placed right of each point, nudged vertically within groups of nearby x
    for x, y, n in pts:
        dx, dy, ha = 1.12, 0, "left"
        ax.annotate(n, (x, y), (x * dx, y + dy), fontsize=8, color=INK, va="center", ha=ha)
    ax.set_xscale("log")
    ax.set_xlim(30, 330)
    ax.set_xticks([30, 50, 100, 200, 300], ["30", "50", "100", "200", "300"])
    ax.minorticks_off()
    ax.set_xlabel("Speed-up of ZM-QF over gzip $k$-NN, 1,000 queries, 24 threads (log scale)")
    ax.set_ylabel("5-NN accuracy: ZM $-$ gzip (points)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=5.5, color=BLUE), Line2D([], [], ls="", marker="s", ms=5.5, color=ORANGE),
         Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec=INK2)]
    ax.legend(h, ["text", "DNA", "open: not significant (McNemar, Holm)"], frameon=False, loc="upper left",
              fontsize=8, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff.pdf")
    fig.savefig(OUT / "tradeoff.png", dpi=200)
    return pts


def fig_k():
    """Speed-up over ZM-BF-EA against k, one panel per domain, single thread."""
    by = {r["dataset"]: r for r in load("ksweep.jsonl")}
    ks = [1, 5, 10, 50]
    fig, axs = plt.subplots(1, 2, figsize=(5.8, 3.0), sharey=True)
    for ax, group, col, mk, title in ((axs[0], TEXT, BLUE, "o", "text"), (axs[1], DNA, ORANGE, "s", "DNA")):
        ends = []
        for d in group:
            r = by[d]
            sp = [r[f"bfea_sec_k{k}"] / r[f"qf_sec_k{k}"] for k in ks]
            ax.plot(ks, sp, color=col, lw=1.6, marker=mk, ms=3.8, mec="white", mew=0.7)
            ends.append([50, sp[-1], NAME[d]])
        end_labels(ax, ends, 75, 3.3, log=False)
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlim(0.8, 420)
        ax.set_xlabel("$k$")
        ax.set_title(title, fontsize=8, color=INK2, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axs[0].set_ylabel("Speed-up over ZM-BF-EA, one thread")
    axs[0].set_ylim(0, 50)
    fig.tight_layout()
    fig.savefig(OUT / "ksweep.pdf")
    fig.savefig(OUT / "ksweep.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_speed()
    fig_parallel()
    fig_q()
    fig_tradeoff()
    # fig_k()  # not used in the paper: four values of k only (Table ksweep has them)
    print("ok")

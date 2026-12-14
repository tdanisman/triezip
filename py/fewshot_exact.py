"""Exactness of the few-shot ZM runs: for every few-shot training set, runs the early-abandoning
brute force with the same k and weight and compares its lists with the stored q-filter lists."""
import json
import subprocess

import numpy as np

from common import BIN, ROOT, read_docs, read_results


def main():
    res = []
    for d in sorted((ROOT / "data" / "fewshot").glob("*/m*_r*")):
        qf = d / "out" / "qf4_log2max_test_s1000.qf.txt"
        if not qf.exists():
            continue
        dq, iq = read_results(qf)
        k = dq.shape[1]
        out = d / "out" / "exactcheck"
        subprocess.run([str(BIN), str(d / "train.bin"), str(d / "test_s1000.bin"), "-", str(k), str(out),
                        "--weight", "log2max", "--threads", "24", "--bfea"], check=True, capture_output=True)
        db, ib = read_results(f"{out}.bfea.txt")
        res.append({"set": f"{d.parent.name}/{d.name}", "k": k,
                    "exact": bool(np.array_equal(dq, db) and np.array_equal(iq, ib))})
    rep = {"runs": len(res), "all_exact": all(r["exact"] for r in res),
           "failed": [r["set"] for r in res if not r["exact"]]}
    print(json.dumps(rep))
    (ROOT / "results" / "fewshot_exact.json").write_text(json.dumps({"summary": rep, "runs": res}, indent=1))


if __name__ == "__main__":
    main()

"""Standard non-compression baselines on the same queries: word TF-IDF (1-2 grams,
sublinear tf, min_df=2) with (a) exact cosine k-NN (same vote rule as ZM) and
(b) a linear SVM. Reports acc@k, fit and predict times. Appends JSON to --log."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from common import knn_vote, read_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", default="test_s1000")
    ap.add_argument("--train", default="train", help="training file stem (few-shot subsets)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--no-svm", action="store_true")
    ap.add_argument("--char", default=None, help="character n-gram range lo,hi (k-mers for DNA) instead of words")
    ap.add_argument("--log", default=None)
    ap.add_argument("--extra", default=None, help="JSON object merged into the report")
    a = ap.parse_args()
    data = Path(a.data)
    dec = lambda docs: [d.decode("utf-8", errors="ignore") for d in docs]
    train, test = dec(read_docs(data / f"{a.train}.bin")), dec(read_docs(data / f"{a.test}.bin"))
    ytr = np.load(data / f"{a.train}_labels.npy")
    yte = np.load(data / f"{a.test}_labels.npy")
    rep = {"dataset": data.name, "test": a.test, "train": a.train, "method": "tfidf", "n_train": len(train)}
    if a.extra:
        rep.update(json.loads(a.extra))

    t = time.time()
    if a.char:
        lo, hi = (int(v) for v in a.char.split(","))
        vec = TfidfVectorizer(analyzer="char", ngram_range=(lo, hi), sublinear_tf=True, dtype=np.float32)
        rep["features"] = f"char{lo}-{hi}"
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2 if len(train) > 1000 else 1,
                              dtype=np.float32)
        rep["features"] = "word1-2"
    Xtr = vec.fit_transform(train)
    Xte = vec.transform(test)
    rep["vec_sec"] = round(time.time() - t, 2)
    rep["n_features"] = Xtr.shape[1]

    # exact cosine k-NN (rows are L2-normalised), ranked by (1 - cos, train index)
    t = time.time()
    k = min(a.k, len(train))
    idx = np.zeros((len(test), k), dtype=np.int64)
    dist = np.zeros((len(test), k))
    XtrT = Xtr.T.tocsr()
    for s in range(0, len(test), 200):
        S = (Xte[s:s + 200] @ XtrT).toarray()
        for r in range(S.shape[0]):
            d = 1.0 - S[r].astype(np.float64)
            cand = np.argpartition(d, k + 50)[: k + 50] if len(d) > k + 50 else np.arange(len(d))
            o = cand[np.lexsort((cand, d[cand]))][:k]
            idx[s + r], dist[s + r] = o, d[o]
    rep["knn_sec"] = round(time.time() - t, 2)
    for kk in (1, 5, 10):
        if kk <= k:
            rep[f"knn_acc@{kk}"] = float((knn_vote(idx[:, :kk], dist[:, :kk], ytr) == yte).mean())

    if not a.no_svm and len(np.unique(ytr)) > 1:
        t = time.time()
        clf = LinearSVC(C=1.0).fit(Xtr, ytr)
        rep["svm_fit_sec"] = round(time.time() - t, 2)
        rep["svm_acc"] = float((clf.predict(Xte) == yte).mean())
    print(json.dumps(rep))
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rep) + "\n")


if __name__ == "__main__":
    main()

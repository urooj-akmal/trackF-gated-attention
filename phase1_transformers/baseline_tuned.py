import json, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid, cross_val_score

designs = sys.argv[1:] or ["a", "b", "f1", "f2", "f3"]
GRID = {"tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__min_df": [1, 2],
        "tfidf__sublinear_tf": [True, False], "clf__C": [0.1, 1, 10, 100]}

for d in designs:
    tr = [json.loads(l) for l in open(f"data/design_{d}_train.jsonl")]
    va = [json.loads(l) for l in open(f"data/design_{d}_val.jsonl")]
    Xtr, ytr = [r["text"] for r in tr], [r["label"] for r in tr]
    Xva, yva = [r["text"] for r in va], np.array([r["label"] for r in va])
    results = []
    for params in ParameterGrid(GRID):
        pipe = Pipeline([("tfidf", TfidfVectorizer(lowercase=True)),
                         ("clf", LogisticRegression(max_iter=2000))]).set_params(**params)
        cv = float(cross_val_score(pipe, Xtr, ytr, cv=5, n_jobs=-1).mean())
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xva)
        results.append({"params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
                        "cv": cv, "acc": float((pred == yva).mean()), "pred": pred.tolist()})
    fair = max(results, key=lambda r: r["cv"])
    oracle = max(results, key=lambda r: r["acc"])
    print(f"design {d}: fair (CV-chosen) {fair['acc']:.3f}   oracle (val-chosen) {oracle['acc']:.3f}   "
          f"fair params {fair['params']}")
    json.dump({"fair": fair, "oracle": oracle, "gold": yva.tolist()}, open(f"results/bow_{d}.json", "w"))

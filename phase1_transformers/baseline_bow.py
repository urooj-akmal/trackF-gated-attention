import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

for d in ["a", "b"]:
    tr = [json.loads(l) for l in open(f"data/design_{d}_train.jsonl")]
    va = [json.loads(l) for l in open(f"data/design_{d}_val.jsonl")]
    v = TfidfVectorizer(lowercase=True, min_df=2)
    clf = LogisticRegression(max_iter=1000).fit(v.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
    acc = clf.score(v.transform([r["text"] for r in va]), [r["label"] for r in va])
    print(f"design {d}: bag-of-words accuracy {acc:.3f}")

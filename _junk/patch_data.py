p = "phase1_transformers/real_data.py"
s = open(p).read()

def sub(old, new):
    global s
    assert old in s, "not found: " + old[:40]
    s = s.replace(old, new)

sub('''def clean(t):
    return re.sub(r"\\s+", " ", t).strip()''',
'''def clean(t):
    for a, b in [("\\u2019", "'"), ("\\u2018", "'"), ("\\u201c", '"'), ("\\u201d", '"')]:
        t = t.replace(a, b)
    return re.sub(r"\\s+", " ", t).strip()''')

sub('''def ok(t):
''', '''def ok(t):
    if "http" in t or "](" in t:
        return False
''')

sub('''def report(name, split, rows):''',
'''def build_matched(pools, n, rng, width=5):
    # Same number of rows per class inside every word-count bin, so length carries no label signal.
    bins = {}
    for c in range(3):
        for src, rows in pools[c].items():
            for r in rows:
                b = len(r["text"].split()) // width
                bins.setdefault(b, {}).setdefault(c, {}).setdefault(src, []).append(r)
    ks = {}
    for b, per_c in bins.items():
        if len(per_c) < 3:
            continue
        k = min(sum(len(v) for v in per_c[c].values()) for c in range(3))
        if k >= 3:
            ks[b] = k
    total = sum(ks.values())
    scale = min(1.0, n / total) if total else 0
    out = []
    for b, k in ks.items():
        kb = max(1, int(k * scale))
        for c in range(3):
            out += mix(bins[b][c], kb, rng)
    print(f"  matched bins: {sorted(ks)}  rows per class: {sum(max(1, int(k * scale)) for k in ks.values())}")
    rng.shuffle(out)
    return out


def report(name, split, rows):''')

s = s.replace("= build_split(", "= build_matched(")
open(p, "w").write(s)
print("patched")

from build_dataset import load_sources

S = load_sources()
bins = [("short 8-19", 8, 20), ("medium 20-44", 20, 45), ("long 45-100", 45, 101)]
print()
print(f"{'source':14s}" + "".join(f"{b[0]:>15s}" for b in bins))
for s, rows in S.items():
    c = [sum(lo <= len(r["text"].split()) < hi for r in rows) for _, lo, hi in bins]
    print(f"{s:14s}" + "".join(f"{x:15d}" for x in c))

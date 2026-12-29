import numpy as np
from datasets import load_dataset
C = [("meta-math/MetaMathQA", None), ("TIGER-Lab/MathInstruct", None),
     ("qwedsacf/competition_math", None), ("nvidia/OpenMathInstruct-2", None)]
for name, cfg in C:
    try:
        ds = load_dataset(name, cfg, split="train", streaming=True)
        rows = [r for _, r in zip(range(200), ds)]
        print("=====", name, list(rows[0].keys()))
        for k, v in rows[0].items():
            if isinstance(v, str):
                m = int(np.median([len(str(r[k]).split()) for r in rows]))
                print(f"  {k:20s} median words {m:4d} | {v[:90]!r}")
    except Exception as e:
        print("=====", name, "FAILED:", str(e)[:120])

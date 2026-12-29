import numpy as np
from datasets import load_dataset
C = ["N8Programs/gsm8k-r1", "LazyAGI/GSM8K_Deepseek_R1_Distill-Data-7148", "reasoning-degeneration-dev/gsm8k-qwen3-235b-thinking-traces"]
for name in C:
    try:
        ds = load_dataset(name, split="train", streaming=True)
        rows = [r for _, r in zip(range(100), ds)]
        print("=====", name, list(rows[0].keys()))
        for k, v in rows[0].items():
            if isinstance(v, str):
                m = int(np.median([len(str(r[k]).split()) for r in rows]))
                print(f"  {k:24s} median words {m:5d} | {v[:100]!r}")
    except Exception as e:
        print("=====", name, "FAILED:", str(e)[:120])

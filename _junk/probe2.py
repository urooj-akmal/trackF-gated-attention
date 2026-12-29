from collections import Counter
from datasets import load_dataset

mm = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
rows = [r for _, r in zip(range(5000), mm)]
print("MetaMath types:", Counter(r["type"] for r in rows).most_common())
g = next(r for r in rows if r["type"].startswith("GSM"))
print("\nMETAMATH GSM sample")
print("query:   ", g["query"][:300])
print("response:", g["response"][:600])

om = load_dataset("nvidia/OpenMathInstruct-2", split="train", streaming=True)
rows = [r for _, r in zip(range(20000), om)]
print("\nOpenMath-2 sources in first 20000:", Counter(r["problem_source"] for r in rows).most_common())
a = [r for r in rows if r["problem_source"] == "augmented_gsm8k"]
print("augmented_gsm8k rows:", len(a))
if a:
    print("problem: ", a[0]["problem"][:300])
    print("solution:", a[0]["generated_solution"][:600])
    print("answer:  ", a[0]["expected_answer"])

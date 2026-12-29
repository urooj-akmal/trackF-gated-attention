import re
from datasets import load_dataset

def clean_answer(a):
    return re.sub(r"<<.*?>>", "", a)

def tok(t):
    # words stay whole; every digit, and every punctuation mark, is its own token
    return re.findall(r"[a-zA-Z']+|\d|[^\w\s]|\n", t.lower())

def load_texts(split="train"):
    d = load_dataset("openai/gsm8k", "main")[split]
    return ["question: " + q + "\nanswer: " + clean_answer(a) for q, a in zip(d["question"], d["answer"])]

if __name__ == "__main__":
    texts = load_texts()
    lens = [len(tok(t)) for t in texts]
    import numpy as np
    print("examples:", len(texts))
    print("tokens per example: median", int(np.median(lens)), "max", max(lens))
    for L in (128, 192, 256):
        print(f"fit in {L} tokens:", sum(l <= L for l in lens))
    print("sample tokens:", tok(texts[1])[:40])

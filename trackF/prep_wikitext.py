"""Tokenize WikiText-103 with the GPT-2 tokenizer into flat uint16 files (data/wt103_{train,val}.bin).
   python trackF/prep_wikitext.py"""
import numpy as np, os
from datasets import load_dataset
from transformers import AutoTokenizer
os.makedirs("data", exist_ok=True)
tok = AutoTokenizer.from_pretrained("gpt2")
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
for split, name in [("validation", "val"), ("train", "train")]:
    lines = ds[split]["text"]; out = []; n = 0
    for i in range(0, len(lines), 20000):
        chunk = [l for l in lines[i:i + 20000] if l.strip()]
        for ids in tok(chunk, add_special_tokens=False)["input_ids"]:
            out.append(np.array(ids, dtype=np.uint16)); n += len(ids)
        print(f"{split}: {i + 20000}/{len(lines)} lines, {n / 1e6:.1f}M tokens", flush=True)
    np.concatenate(out).tofile(f"data/wt103_{name}.bin")
    print("saved", f"data/wt103_{name}.bin", n)

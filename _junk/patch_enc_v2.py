p = "phase1_transformers/train_encoder_real.py"
s = open(p).read()

def rep(s, old, new, count=1):
    assert s.count(old) == count, f"anchor count != {count}: {old}"
    return s.replace(old, new)

s = rep(s, 'import sys, json, re, argparse', 'import sys, json, re, argparse, random')
s = rep(s, 'ap.add_argument("--design", required=True, choices=["a", "b"])',
           'ap.add_argument("--design", required=True)')
s = rep(s, 'args = ap.parse_args()',
'''ap.add_argument("--perturb", default="none", choices=["none", "shuffle", "nolead"])
args = ap.parse_args()
TAG = "" if args.perturb == "none" else "_" + args.perturb
RUN = f"{args.design}{TAG}_seed{args.seed}"''')
s = rep(s, 'val = load(f"data/design_{args.design}_val.jsonl")',
'''val = load(f"data/design_{args.design}_val.jsonl")

def perturb(t, i):
    w = t.split()
    if args.perturb == "shuffle":      # destroy word order, keep the words
        random.Random(i).shuffle(w)
        return " ".join(w)
    if args.perturb == "nolead":       # drop the first 3 words ("Write a function ...")
        return " ".join(w[3:])
    return t

val = [dict(r, text=perturb(r["text"], i)) for i, r in enumerate(val)]''')
s = rep(s, 'enc_real_{args.design}_seed{args.seed}', 'enc_real_{RUN}', count=2)
s = rep(s, '"unk_rate": unk_rate}', '"unk_rate": unk_rate, "pred": pred, "gold": gold}')
s = s.rstrip("\n") + '\ntorch.save({"model": model.state_dict(), "itos": itos, "gate": args.gate, "max_len": MAX_LEN}, f"results/enc_real_{RUN}.pt")\n'
open(p, "w").write(s)
print("patched")

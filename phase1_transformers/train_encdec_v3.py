"""Encoder-decoder: compress a GSM8K reasoning trace into its final answer.
  python phase1_transformers/train_encdec_v3.py --pointer 1 --seed 0
--pointer 1 adds a pointer-generator copy head; --pointer 0 is the plain model (the ablation)."""
import sys, re, json, math, random, copy, argparse
sys.path.insert(0, ".")
from collections import Counter
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from common.utils import set_seed
from common.attention import EncoderDecoder
from common.pointer_model import PointerEncoderDecoder
from phase1_transformers.data_decoder import tok, clean_answer

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pointer", type=int, default=1)
ap.add_argument("--reverse", type=int, default=1)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--d_model", type=int, default=256)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--min_freq", type=int, default=2)
ap.add_argument("--gate", default="none", choices=["none", "headwise", "elementwise"])
args = ap.parse_args()

set_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
PAD, UNK, BOS, EOS = 0, 1, 2, 3
MAX_SRC, BATCH = 256, args.batch
RUN = f"encdec3_{'ptr' if args.pointer else 'plain'}{'_rev' if args.reverse else ''}_{args.gate}_seed{args.seed}"

def split_example(ans):
    steps, final = ans.split("####")
    steps = re.sub(r"(?<=\d),(?=\d)", "", clean_answer(steps)).strip()
    return steps, final.strip().replace(",", "")

def prep(split):
    d = load_dataset("openai/gsm8k", "main")[split]
    out = []
    for a in d["answer"]:
        steps, final = split_example(a)
        s = tok(steps)
        if len(s) + 2 <= MAX_SRC:
            out.append((steps, s, final))
    return out

all_tr, test = prep("train"), prep("test")
random.Random(0).shuffle(all_tr)                    # fixed split, identical for every run
n_dev = len(all_tr) // 20
dev, train = all_tr[:n_dev], all_tr[n_dev:]

cnt = Counter(w for _, s, _ in train for w in s)
chars = list("0123456789.-")
itos = ["<pad>", "<unk>", "<bos>", "<eos>"] + chars + sorted(w for w, c in cnt.items() if c >= args.min_freq and w not in chars)
stoi = {w: i for i, w in enumerate(itos)}
V = len(itos)

def enc_src(s):  return [stoi.get(w, UNK) for w in (s[::-1] if args.reverse else s)] + [EOS]
def enc_tgt(f):  return [BOS] + [stoi.get(c, UNK) for c in (f[::-1] if args.reverse else f)] + [EOS]
def pack(seqs):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs])
def tensorize(ds):
    return [enc_src(s) for _, s, _ in ds], [enc_tgt(f) for _, _, f in ds], [f for _, _, f in ds]

tr_s, tr_t, _ = tensorize(train); dv_s, dv_t, dv_g = tensorize(dev); te_s, te_t, te_g = tensorize(test)
unk = sum(t == UNK for s in te_s for t in s) / sum(len(s) for s in te_s)
print(f"{RUN}: train {len(tr_s)}  dev {len(dv_s)}  test {len(te_s)}  vocab {V}  test unk-rate {unk:.4f}")

Model = PointerEncoderDecoder if args.pointer else EncoderDecoder
model = Model(V, d_model=args.d_model, n_heads=4, n_enc=args.layers, n_dec=args.layers, d_ff=4 * args.d_model,
              max_src=MAX_SRC, max_tgt=32, gate_type=args.gate).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"params {n_params:,}  pointer={bool(args.pointer)}")

def batch_loss(src, tgt):
    out = model(src, tgt[:, :-1])          # logits (plain) or log-probabilities (pointer): CE handles both
    loss = F.cross_entropy(out.reshape(-1, V), tgt[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum")
    return loss, int((tgt[:, 1:] != PAD).sum())

@torch.no_grad()
def eval_loss(S, T):
    model.eval(); tot = 0.0; n = 0
    for i in range(0, len(S), 128):
        l, c = batch_loss(pack(S[i:i + 128]).to(device), pack(T[i:i + 128]).to(device))
        tot += l.item(); n += c
    return tot / n

def decode_str(ids):
    s = ""
    for t in ids:
        if t == EOS or t == PAD: break
        s += itos[t]
    return s[::-1] if args.reverse else s

def predict(S):
    model.eval(); preds = []
    for i in range(0, len(S), 128):
        g = model.generate(pack(S[i:i + 128]).to(device), BOS, EOS, max_len=16).cpu().tolist()
        preds += [decode_str(r) for r in g]
    return preds

def same(a, b):
    try: return abs(float(a) - float(b)) < 1e-9
    except ValueError: return a == b
def exact_match(preds, gold): return sum(same(p, g) for p, g in zip(preds, gold)) / len(gold)

steps = math.ceil(len(tr_s) / BATCH) * args.epochs
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

tr_curve, dv_curve, dv_em, best, bad = [], [], [], (-1.0, 0, None), 0
for ep in range(args.epochs):
    model.train(); order = list(range(len(tr_s))); random.shuffle(order); tot = 0.0; n = 0
    for i in range(0, len(order), BATCH):
        idx = order[i:i + BATCH]
        l, c = batch_loss(pack([tr_s[j] for j in idx]).to(device), pack([tr_t[j] for j in idx]).to(device))
        opt.zero_grad(); (l / c).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        tot += l.item(); n += c
    tr_curve.append(tot / n); dv_curve.append(eval_loss(dv_s, dv_t)); dv_em.append(exact_match(predict(dv_s), dv_g))
    print(f"epoch {ep + 1:2d}  train {tr_curve[-1]:.4f}  dev {dv_curve[-1]:.4f}  dev exact-match {dv_em[-1]:.3f}", flush=True)
    if dv_em[-1] > best[0] + 1e-9:
        best = (dv_em[-1], ep + 1, copy.deepcopy(model.state_dict())); bad = 0
    else:
        bad += 1
        if bad >= args.patience:
            print(f"early stop after epoch {ep + 1} (best epoch {best[1]})"); break

model.load_state_dict(best[2])
preds = predict(te_s)
em = exact_match(preds, te_g)
print(f"\nbest dev epoch {best[1]} (dev EM {best[0]:.3f})   TEST loss {eval_loss(te_s, te_t):.4f}   TEST exact-match {em:.3f}  (n={len(te_g)})")

def last_number(text):
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else ""
base = exact_match([last_number(t) for t, _, _ in test], te_g)
print(f"baseline 'last number in the trace' exact-match: {base:.3f}")

model.eval()
pgen = None
if args.pointer:
    with torch.no_grad():
        S = pack(te_s[:256]).to(device); T = pack(te_t[:256]).to(device)
        model(S, T[:, :-1]); m = (T[:, 1:] != PAD)
        pgen = model.last_pgen.squeeze(-1)[m].mean().item()
    print(f"mean p_gen on test answers: {pgen:.3f}  (near 0 = the model copies from the trace)")

print("\nSANITY 1 (qualitative): 3 test examples")
for k in range(3):
    print(f"  src (last 110 chars): ...{test[k][0][-110:]!r}")
    print(f"  gold {te_g[k]!r}   predicted {preds[k]!r}")

cand = [i for i in range(len(te_s)) if len(te_s[i]) > 12][:4]
src = pack([te_s[i] for i in cand]).to(device); tgt = pack([te_t[i] for i in cand]).to(device); tin = tgt[:, :-1]
with torch.no_grad():
    ref = model(src, tin)
    out_pad = model(torch.cat([src, torch.zeros(src.size(0), 9, dtype=torch.long, device=device)], 1), tin)
print("SANITY 2 encoder padding invariance:", torch.allclose(ref, out_pad, atol=1e-4))
with torch.no_grad():
    t = 2; tin2 = tin.clone(); tin2[:, t] = (tin2[:, t] - 4 + 1) % 12 + 4
    o2 = model(src, tin2)
print("SANITY 3 decoder causality (earlier unchanged / later changed):",
      torch.allclose(ref[:, :t], o2[:, :t], atol=1e-4), "/", not torch.allclose(ref[:, t:], o2[:, t:], atol=1e-4))
with torch.no_grad():
    src2 = src.clone(); src2[:, 0] = (src2[:, 0] - 4 + 1) % (V - 4) + 4
    o3 = model(src2, tin)
print("SANITY 4 source is used (changing a source token changes the output):", not torch.allclose(ref, o3, atol=1e-4))
mis = exact_match(predict(te_s[1:] + te_s[:1]), te_g)
print(f"SANITY 5 wrong-source ablation: {mis:.3f}  (vs {em:.3f} with the right source)")

wrong = [{"src_tail": test[i][0][-120:], "gold": te_g[i], "pred": preds[i]} for i in range(len(te_g)) if not same(preds[i], te_g[i])]
print(f"errors: {len(wrong)} of {len(te_g)}; first 5:")
for w in wrong[:5]: print("  ", w)

plt.figure(); plt.plot(tr_curve, label="train loss"); plt.plot(dv_curve, label="dev loss")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title(RUN); plt.savefig(f"figures/{RUN}.png", dpi=150)
json.dump({"run": RUN, "pointer": args.pointer, "gate": args.gate, "seed": args.seed, "params": n_params,
           "test_em": em, "baseline_last_number": base, "wrong_source_em": mis, "best_epoch": best[1],
           "mean_pgen": pgen, "train_curve": tr_curve, "dev_curve": dv_curve, "dev_em": dv_em,
           "errors": wrong[:30]}, open(f"results/{RUN}.json", "w"))

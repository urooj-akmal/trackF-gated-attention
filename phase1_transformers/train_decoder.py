import sys, json, argparse, math, random, copy, re
sys.path.insert(0, ".")
from collections import Counter
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.utils import set_seed
from common.attention import DecoderLM
from phase1_transformers.data_decoder import load_texts, tok

ap = argparse.ArgumentParser()
ap.add_argument("--gate", default="none", choices=["none", "headwise", "elementwise"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--d_model", type=int, default=256)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--gen_n", type=int, default=50)
args = ap.parse_args()

set_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
MAXL, BATCH = 256, 32
PAD, UNK, BOS, EOS = 0, 1, 2, 3
RUN = f"{args.gate}_seed{args.seed}"

def keep(texts):
    out = []
    for t in texts:
        ids = tok(t)
        if len(ids) + 2 <= MAXL:          # room for <bos> and <eos>
            out.append((t, ids))
    return out

train_all = keep(load_texts("train"))
test = keep(load_texts("test"))
random.Random(0).shuffle(train_all)       # fixed split: identical for every seed and gate
n_dev = len(train_all) // 20
dev, train = train_all[:n_dev], train_all[n_dev:]

cnt = Counter(w for _, ids in train for w in ids)
itos = ["<pad>", "<unk>", "<bos>", "<eos>"] + sorted(w for w, c in cnt.items() if c >= 2)
stoi = {w: i for i, w in enumerate(itos)}
V = len(itos)

def enc(ids):
    return [BOS] + [stoi.get(w, UNK) for w in ids] + [EOS]

def pack(seqs):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs])

tr_enc = [enc(i) for _, i in train]
dv_enc = [enc(i) for _, i in dev]
te_enc = [enc(i) for _, i in test]
unk = sum(t == UNK for s in te_enc for t in s) / sum(len(s) for s in te_enc)
print(f"train {len(tr_enc)}  dev {len(dv_enc)}  test {len(te_enc)}  vocab {V}  test unk-rate {unk:.4f}")

model = DecoderLM(V, d_model=args.d_model, n_heads=args.heads, n_layers=args.layers,
                  d_ff=4 * args.d_model, max_len=MAXL, gate_type=args.gate).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"gate {args.gate}  seed {args.seed}  params {n_params:,}")

def batch_loss(x):
    logits = model(x[:, :-1])                                   # (B, T-1, V)
    loss = F.cross_entropy(logits.reshape(-1, V), x[:, 1:].reshape(-1),
                           ignore_index=PAD, reduction="sum")
    return loss, int((x[:, 1:] != PAD).sum())

@torch.no_grad()
def evaluate(seqs):
    model.eval(); tot = 0.0; n = 0
    for i in range(0, len(seqs), 128):
        l, c = batch_loss(pack(seqs[i:i + 128]).to(device))
        tot += l.item(); n += c
    return tot / n

steps = math.ceil(len(tr_enc) / BATCH) * args.epochs
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

tr_curve, dv_curve, best = [], [], (1e9, 0, None)
for ep in range(args.epochs):
    model.train()
    order = list(range(len(tr_enc))); random.shuffle(order)
    tot = 0.0; n = 0
    for i in range(0, len(order), BATCH):
        x = pack([tr_enc[j] for j in order[i:i + BATCH]]).to(device)
        l, c = batch_loss(x)
        opt.zero_grad(); (l / c).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        tot += l.item(); n += c
    tr_curve.append(tot / n); dv_curve.append(evaluate(dv_enc))
    print(f"epoch {ep + 1:2d}  train {tr_curve[-1]:.4f}  dev {dv_curve[-1]:.4f}  dev ppl {math.exp(dv_curve[-1]):.2f}")
    if dv_curve[-1] < best[0]:
        best = (dv_curve[-1], ep + 1, copy.deepcopy(model.state_dict()))

model.load_state_dict(best[2])
test_loss = evaluate(te_enc)
print(f"\nbest dev epoch {best[1]}   TEST loss {test_loss:.4f}   TEST perplexity {math.exp(test_loss):.2f}")

# ---------- sanity check 1: causality of the trained model ----------
model.eval()
cand = [s for s in te_enc if len(s) > 14][:4]
x = pack(cand).to(device); t = 10
x2 = x.clone(); x2[:, t] = (x2[:, t] - 4 + 1) % (V - 4) + 4
with torch.no_grad():
    o1, o2 = model(x), model(x2)
print("\nSANITY 1 causality: positions before the change unchanged:",
      torch.allclose(o1[:, :t], o2[:, :t], atol=1e-4),
      "| positions after changed:", not torch.allclose(o1[:, t:], o2[:, t:], atol=1e-4))

# ---------- sanity check 2: word-shuffled text must be much harder ----------
shuf = []
for i, s in enumerate(te_enc):
    body = s[1:-1]; random.Random(i).shuffle(body); shuf.append([BOS] + body + [EOS])
sl = evaluate(shuf)
print(f"SANITY 2 shuffled-token perplexity {math.exp(sl):.1f} vs real {math.exp(test_loss):.1f} "
      f"(shuffled should be far higher)")

# ---------- sanity check 3: greedy generation ----------
@torch.no_grad()
def generate(prefix, max_new=200):
    model.eval(); x = torch.tensor([prefix], device=device)
    for _ in range(max_new):
        if x.size(1) >= MAXL: break
        nxt = model(x)[0, -1].argmax().item()
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], 1)
        if nxt == EOS: break
    return x[0].tolist()

def final_of(tokens):                      # text after '####' with spaces removed
    s = "".join(itos[i] for i in tokens if i > 3)
    return s.split("####")[-1].replace(",", "") if "####" in s else None

hits = 0
for k, (raw, _) in enumerate(test[:args.gen_n]):
    prompt = raw.split("\nanswer:")[0] + "\nanswer:"
    gen = generate([BOS] + [stoi.get(w, UNK) for w in tok(prompt)])
    gold = re.sub(r"\s", "", raw.split("####")[-1]).replace(",", "")
    hits += final_of(gen) == gold
    if k < 3:
        print(f"\nSANITY 3 example {k + 1}\n  question: {raw.splitlines()[0][:150]}")
        print("  generated:", " ".join(itos[i] for i in gen[len(tok(prompt)) + 1:] if i > 3)[:300])
        print("  gold final answer:", gold)
print(f"\ngreedy final-answer exact match on {args.gen_n} test problems: {hits}/{args.gen_n} "
      f"(a 4M-parameter model is not expected to solve GSM8K)")

torch.save({"state": best[2], "itos": itos,
            "cfg": {"d_model": args.d_model, "heads": args.heads, "layers": args.layers}},
           f"results/dec_{RUN}.pt")
json.dump({"gate": args.gate, "seed": args.seed, "params": n_params, "best_epoch": best[1],
           "dev_loss": best[0], "test_loss": test_loss, "test_ppl": math.exp(test_loss),
           "shuffled_ppl": math.exp(sl), "gen_final_acc": hits / args.gen_n, "gen_n": args.gen_n,
           "unk_rate": unk, "train_curve": tr_curve, "dev_curve": dv_curve},
          open(f"results/dec_{RUN}.json", "w"))
plt.figure(); plt.plot(tr_curve, label="train"); plt.plot(dv_curve, label="dev")
plt.xlabel("epoch"); plt.ylabel("loss (nats/token)"); plt.legend()
plt.title(f"Decoder-only, gate {args.gate}, seed {args.seed}")
plt.savefig(f"figures/dec_{RUN}.png", dpi=150)

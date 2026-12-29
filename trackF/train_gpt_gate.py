"""Matched-pair replication in miniature: train a GPT with no gate / headwise gate / elementwise gate on WikiText-103,
then measure first-token sink mass (same metric as the rest of the project).
   python trackF/train_gpt_gate.py --selftest                      # checks only, a few seconds
   python trackF/train_gpt_gate.py --gate none --tokens 150000000  # one training run"""
import argparse, math, os, time, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--gate", default="none", choices=["none", "headwise", "elementwise"])
ap.add_argument("--layers", type=int, default=8); ap.add_argument("--d", type=int, default=512); ap.add_argument("--heads", type=int, default=8)
ap.add_argument("--ctx", type=int, default=1024); ap.add_argument("--vocab", type=int, default=50257)
ap.add_argument("--tokens", type=float, default=150e6); ap.add_argument("--batch_tokens", type=int, default=32768); ap.add_argument("--micro", type=int, default=16)
ap.add_argument("--lr", type=float, default=6e-4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--data", default="data/wt103")
ap.add_argument("--tag", default="")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

class Attn(nn.Module):
    def __init__(s, d, H, gate):
        super().__init__(); s.H, s.dh, s.gate = H, d // H, gate
        s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        if gate == "headwise": s.g = nn.Linear(d, H)
        elif gate == "elementwise": s.g = nn.Linear(d, d)
    def forward(s, x, return_attn=False):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, s.H, s.dh).transpose(1, 2) for t in s.qkv(x).split(D, -1)]
        if return_attn:   # explicit attention, used only for measuring sinks and for the self-test
            sc = (q @ k.transpose(-2, -1)) / math.sqrt(s.dh)
            sc = sc.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)), float("-inf"))
            att = torch.softmax(sc.float(), -1).to(v.dtype); y = att @ v
        else:
            att = None; y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if s.gate != "none":                     # gate from the layer input, applied after attention, before the output projection
            g = torch.sigmoid(s.g(x))
            g = g.transpose(1, 2).unsqueeze(-1) if s.gate == "headwise" else g.view(B, T, s.H, s.dh).transpose(1, 2)
            y = y * g
        return s.o(y.transpose(1, 2).reshape(B, T, D)), att

class Block(nn.Module):
    def __init__(s, d, H, gate):
        super().__init__(); s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); s.attn = Attn(d, H, gate)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, return_attn=False):
        a, att = s.attn(s.ln1(x), return_attn); x = x + a
        return x + s.mlp(s.ln2(x)), att

class GPT(nn.Module):
    def __init__(s, V, d, L, H, ctx, gate):
        super().__init__(); s.wte, s.wpe = nn.Embedding(V, d), nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList([Block(d, H, gate) for _ in range(L)]); s.lnf = nn.LayerNorm(d)
        s.apply(s._init)
        for n, p in s.named_parameters():
            if n.endswith("attn.o.weight") or n.endswith("mlp.2.weight"): nn.init.normal_(p, 0, 0.02 / math.sqrt(2 * L))
    def _init(s, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(s, idx, return_attn=False):
        T = idx.size(1); x = s.wte(idx) + s.wpe(torch.arange(T, device=idx.device)); atts = []
        for b in s.blocks:
            x, a = b(x, return_attn); atts.append(a)
        return F.linear(s.lnf(x), s.wte.weight), atts      # weights tied with the embedding

@torch.no_grad()
def sink_stats(model, windows):
    """sink[l,h] = mean attention on token 0 over query positions >= 1; uniform = mean of 1/(t+1)."""
    model.eval(); L, H = len(model.blocks), model.blocks[0].attn.H; sink = torch.zeros(L, H); nq = 0; uni = 0.0
    for w in windows:
        _, atts = model(w[None].to(dev), return_attn=True); T = w.numel()
        for l, a in enumerate(atts): sink[l] += a[0, :, 1:, 0].float().sum(-1).cpu()
        nq += T - 1; uni += sum(1.0 / (t + 1) for t in range(1, T))
    model.train(); return (sink / nq).numpy(), uni / nq

if args.selftest:
    torch.manual_seed(0)
    for g in ["none", "headwise", "elementwise"]:
        m = GPT(100, 64, 2, 4, 32, g).eval(); x = torch.randint(0, 100, (2, 32))
        with torch.no_grad():
            a, _ = m(x); b, atts = m(x, return_attn=True)
            x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % 100; c, _ = m(x2)
        rows = torch.stack([a_.sum(-1) for a_ in atts]).sub(1).abs().max().item()
        print(f"{g:12s} fast path == explicit path: {torch.allclose(a, b, atol=1e-4)}   rows sum to 1: {rows < 1e-4}   "
              f"causal (earlier outputs unchanged): {torch.allclose(a[:, :-1], c[:, :-1], atol=1e-5)}   params {sum(p.numel() for p in m.parameters()):,}")
    raise SystemExit

torch.manual_seed(args.seed); np.random.seed(args.seed)
tr = np.memmap(args.data + "_train.bin", dtype=np.uint16, mode="r"); va = np.memmap(args.data + "_val.bin", dtype=np.uint16, mode="r")
def batch(data, n, rng):
    ix = rng.integers(0, len(data) - args.ctx - 1, n)
    x = torch.from_numpy(np.stack([data[i:i + args.ctx].astype(np.int64) for i in ix])); y = torch.from_numpy(np.stack([data[i + 1:i + 1 + args.ctx].astype(np.int64) for i in ix]))
    return x.to(dev), y.to(dev)
model = GPT(args.vocab, args.d, args.layers, args.heads, args.ctx, args.gate).to(dev)
n_par = sum(p.numel() for p in model.parameters()); print(f"gate={args.gate} params={n_par:,} ctx={args.ctx} device={dev}")
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]; nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
steps = int(args.tokens // args.batch_tokens); accum = max(1, args.batch_tokens // (args.micro * args.ctx)); warm = min(200, steps // 10)
lr_at = lambda s: args.lr * (s + 1) / warm if s < warm else args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
rng = np.random.default_rng(args.seed); vrng = np.random.default_rng(123)
vx = [torch.from_numpy(va[i:i + args.ctx].astype(np.int64)) for i in np.random.default_rng(7).integers(0, len(va) - args.ctx - 1, 24)]
@torch.no_grad()
def val_loss(n=20):
    model.eval(); r = np.random.default_rng(123); tot = 0.0
    for _ in range(n):
        x, y = batch(va, args.micro, r)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"): lg, _ = model(x)
        tot += F.cross_entropy(lg.float().view(-1, lg.size(-1)), y.view(-1)).item()
    model.train(); return tot / n
log = {"args": vars(args), "params": n_par, "step": [], "train_loss": [], "val_loss": [], "sink_mean": [], "sink_max": []}
print(f"{steps} steps of {args.batch_tokens} tokens ({accum} micro-batches of {args.micro})"); t0 = time.time(); run = []
for step in range(steps):
    for g in opt.param_groups: g["lr"] = lr_at(step)
    tot = 0.0
    for _ in range(accum):
        x, y = batch(tr, args.micro, rng)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"): lg, _ = model(x)
        loss = F.cross_entropy(lg.float().view(-1, lg.size(-1)), y.view(-1)) / accum; loss.backward(); tot += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); run.append(tot)
    if step == 19: print(f"speed: {20 * args.batch_tokens / (time.time() - t0):,.0f} tokens/s -> full run about {steps * (time.time() - t0) / 20 / 60:.0f} min", flush=True)
    if (step + 1) % args.eval_every == 0 or step == steps - 1:
        vl = val_loss(); s, u = sink_stats(model, vx[:8]); log["step"].append(step + 1); log["train_loss"].append(float(np.mean(run[-args.eval_every:]))); log["val_loss"].append(vl)
        log["sink_mean"].append(float(s.mean())); log["sink_max"].append(float(s.max()))
        print(f"step {step + 1}/{steps}  train {log['train_loss'][-1]:.3f}  val {vl:.3f}  sink mean {s.mean():.3f} max {s.max():.3f} (uniform {u:.3f})  {(time.time() - t0) / 60:.1f} min", flush=True)
s, u = sink_stats(model, vx); final = val_loss(100)
log.update({"final_val_loss": final, "final_ppl": math.exp(final), "sink_matrix": s.tolist(), "uniform": u, "mean_sink": float(s.mean()), "max_head": float(s.max()),
            "frac_heads_above_0.5": float((s > 0.5).mean()), "frac_heads_above_0.3": float((s > 0.3).mean()), "minutes": (time.time() - t0) / 60})
os.makedirs("results", exist_ok=True); json.dump(log, open(f"results/gpt_{args.gate}{args.tag}.json", "w"))
torch.save({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, f"results/gpt_{args.gate}{args.tag}.pt")
print(f"\nFINAL gate={args.gate}: val loss {final:.3f} (ppl {math.exp(final):.1f})  mean sink {s.mean():.3f} ({s.mean() / u:.1f}x uniform)  max head {s.max():.3f}  heads>0.5: {(s > 0.5).mean():.2f}")

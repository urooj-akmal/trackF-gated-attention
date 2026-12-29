"""LoRA fine-tune of a small open LLM on the verified <think>/<answer> traces (Phase 2.2).
   python phase2/train_lora.py --model Qwen/Qwen2.5-1.5B --r 16 --alpha 32 --out outputs/lora_r16
Loss is computed on the completion only (the prompt tokens are masked with -100)."""
import sys, os, json, math, random, time, argparse
sys.path.insert(0, ".")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bsz", type=int, default=4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--max_len", type=int, default=1280)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="outputs/lora_r16")
ap.add_argument("--no_gc", action="store_true")
args = ap.parse_args()

random.seed(args.seed); torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32
os.makedirs(args.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None: tok.pad_token = tok.eos_token
try:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
model.to(dev); model.config.use_cache = False
if dev == "cuda" and not args.no_gc:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=targets, task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"LoRA r={args.r} alpha={args.alpha} (scale {args.alpha / args.r}) dropout={args.dropout} targets={targets}")
print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)")

def encode(path):
    rows, dropped = [], 0
    for line in open(path):
        r = json.loads(line)
        p = tok(r["prompt"], add_special_tokens=False).input_ids
        c = tok(r["completion"] + tok.eos_token, add_special_tokens=False).input_ids
        if len(p) + len(c) > args.max_len: dropped += 1; continue
        rows.append((p + c, [-100] * len(p) + c))
    return rows, dropped

train, d1 = encode("data/phase2/train.jsonl"); val, d2 = encode("data/phase2/val.jsonl")
lens = sorted(len(x[0]) for x in train)
print(f"train {len(train)} (dropped {d1} over {args.max_len} tokens)  val {len(val)}  "
      f"sequence tokens: median {lens[len(lens) // 2]}  max {lens[-1]}")

def batchify(rows):
    L = max(len(x[0]) for x in rows)
    ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in rows])
    lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in rows])
    att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in rows])
    return ids.to(dev), att.to(dev), lab.to(dev)

def fwd(rows):
    ids, att, lab = batchify(rows)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        return model(input_ids=ids, attention_mask=att, labels=lab).loss

@torch.no_grad()
def val_loss():
    model.eval(); tot = 0.0; n = 0
    for i in range(0, len(val), args.bsz):
        b = val[i:i + args.bsz]; tot += fwd(b).item() * len(b); n += len(b)
    model.train(); return tot / n

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
steps_per_epoch = math.ceil(len(train) / (args.bsz * args.accum))
total_steps = steps_per_epoch * args.epochs; warm = max(1, int(0.05 * total_steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))

step_losses, ep_train, ep_val = [], [], []
v0 = val_loss(); print(f"val loss before training: {v0:.4f}"); ep_val.append(v0)
model.train(); t0 = time.time(); step = 0
for ep in range(args.epochs):
    random.shuffle(train); run = []
    for i in range(0, len(train), args.bsz * args.accum):
        chunk = train[i:i + args.bsz * args.accum]; acc_loss = 0.0
        for j in range(0, len(chunk), args.bsz):
            mb = chunk[j:j + args.bsz]
            loss = fwd(mb) * len(mb) / len(chunk)
            loss.backward(); acc_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        step_losses.append(acc_loss); run.append(acc_loss)
        if step % 5 == 0: print(f"  step {step}/{total_steps}  loss {acc_loss:.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
    ep_train.append(sum(run) / len(run)); ep_val.append(val_loss())
    print(f"epoch {ep + 1}: train loss {ep_train[-1]:.4f}  val loss {ep_val[-1]:.4f}", flush=True)

model.save_pretrained(args.out)
json.dump({"config": vars(args), "targets": targets, "trainable": trainable, "total": total,
           "train_examples": len(train), "step_losses": step_losses, "epoch_train_loss": ep_train,
           "epoch_val_loss": ep_val, "seconds": time.time() - t0}, open(f"{args.out}/train_log.json", "w"))
plt.figure(figsize=(6, 3.5)); plt.plot(step_losses, label="train loss (per step)")
for e, v in enumerate(ep_val): plt.scatter([e * steps_per_epoch], [v], c="r", label="val loss" if e == 0 else None)
plt.xlabel("optimizer step"); plt.ylabel("loss"); plt.legend(); plt.title(f"LoRA r={args.r} alpha={args.alpha}")
os.makedirs("figures", exist_ok=True); plt.savefig(f"figures/phase2_loss_r{args.r}.png", dpi=150, bbox_inches="tight")
print(f"saved adapter to {args.out}  ({time.time() - t0:.0f}s of training)")

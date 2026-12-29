"""Train one arm of the gate x query/key factorial.
   python research/train.py --lora full --gate off      --seed 0   # A: your Phase 2 recipe (baseline)
   python research/train.py --lora full --gate headwise --seed 0   # B
   python research/train.py --lora noqk --gate off      --seed 0   # C: Q/K frozen
   python research/train.py --lora noqk --gate headwise --seed 0   # D
   python research/train.py --lora full --gate constant --seed 0   # E: input-independent control"""
import argparse, json, math, os, random, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gated_retrofit import attach_gates

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--data_dir", default="data/phase2")
ap.add_argument("--lora", choices=["full", "noqk"], default="full")
ap.add_argument("--gate", choices=["off", "headwise", "constant"], default="off")
ap.add_argument("--form", choices=["sigmoid", "scaled"], default="sigmoid")
ap.add_argument("--init_bias", type=float, default=4.0)
ap.add_argument("--gate_lr", type=float, default=1e-2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bsz", type=int, default=4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--max_len", type=int, default=1280)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_root", default="research_runs")
args = ap.parse_args()
random.seed(args.seed); torch.manual_seed(args.seed)
name = f"{args.lora}_{args.gate}_s{args.seed}"
out = os.path.join(args.out_root, name); os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev)
model.config.use_cache = False
targets = ["v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]      # gate_proj here is the MLP's
if args.lora == "full": targets = ["q_proj", "k_proj"] + targets
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
gates = None if args.gate == "off" else attach_gates(model, args.gate, args.form, args.init_bias)
if dev == "cuda":
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
lora_params = [p for p in model.parameters() if p.requires_grad]
gate_params = [] if gates is None else list(gates.parameters())
print(f"{name}: LoRA {sum(p.numel() for p in lora_params):,}  gate {sum(p.numel() for p in gate_params):,}")

def encode(split):
    rows = []
    for line in open(f"{args.data_dir}/{split}.jsonl"):
        r = json.loads(line)
        p = tok(r["prompt"], add_special_tokens=False).input_ids
        c = tok(r["completion"] + tok.eos_token, add_special_tokens=False).input_ids
        if len(p) + len(c) <= args.max_len: rows.append((p + c, [-100] * len(p) + c))
    return rows

def loss_of(rows):
    L = max(len(x) for x, _ in rows)
    ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in rows], device=dev)
    lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in rows], device=dev)
    att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in rows], device=dev)
    return model(input_ids=ids, attention_mask=att, labels=lab).loss

@torch.no_grad()
def val_loss():
    model.eval()
    v = sum(loss_of(val[i:i + args.bsz]).item() * len(val[i:i + args.bsz]) for i in range(0, len(val), args.bsz)) / len(val)
    model.train(); return v

train, val = encode("train"), encode("val")
print(f"examples kept: train {len(train)}  val {len(val)}")
if not train or not val: sys.exit("no examples fit --max_len; raise it or check --data_dir")
groups = [{"params": lora_params, "lr": args.lr}]
if gate_params: groups.append({"params": gate_params, "lr": args.gate_lr})
opt = torch.optim.AdamW(groups, weight_decay=0.0)
chunk_size = args.bsz * args.accum
total = math.ceil(len(train) / chunk_size) * args.epochs
warm = max(1, int(0.05 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
log = {"args": vars(args), "val": [val_loss()], "gate_mean": [], "train": []}
t0 = time.time(); model.train()
for ep in range(args.epochs):
    random.shuffle(train)
    for i in range(0, len(train), chunk_size):
        chunk, acc = train[i:i + chunk_size], 0.0
        for j in range(0, len(chunk), args.bsz):
            mb = chunk[j:j + args.bsz]
            loss = loss_of(mb) * len(mb) / len(chunk); loss.backward(); acc += loss.item()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        if gate_params: torch.nn.utils.clip_grad_norm_(gate_params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); log["train"].append(acc)
    log["val"].append(val_loss())
    if gates is not None: log["gate_mean"].append([g.last.mean().item() for g in gates])
    print(f"epoch {ep + 1}  val {log['val'][-1]:.4f}", flush=True)
log["seconds"] = time.time() - t0
model.save_pretrained(out)
if gates is not None:
    torch.save({"mode": args.gate, "form": args.form, "init_bias": args.init_bias, "state": gates.state_dict()}, f"{out}/gates.pt")
json.dump(log, open(f"{out}/train_log.json", "w"))
print("saved", out)

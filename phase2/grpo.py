"""Stage 2 of Phase 2: GRPO with verifiable rewards on top of the SFT-LoRA adapter.
   python phase2/grpo.py                       # starts from outputs/lora_r16, saves outputs/lora_grpo
   python phase2/eval.py --name grpo --adapter outputs/lora_grpo --max_new 1200
Rewards are rule based: correct number inside <answer></answer>, and the required <think>/<answer> format."""
import argparse, json, os, re, time
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--adapter", default="outputs/lora_r16")
ap.add_argument("--data", default="data/phase2/train.jsonl")
ap.add_argument("--out", default="outputs/lora_grpo")
ap.add_argument("--max_steps", type=int, default=100)
ap.add_argument("--bsz", type=int, default=16, help="completions per micro-batch; lower to 8 if out of memory")
ap.add_argument("--group", type=int, default=8, help="samples per problem")
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--max_new", type=int, default=800)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

def to_num(s):
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    return float(s) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None

def answer(text):
    m = re.search(r"<answer>\s*([^<]*?)\s*</answer>", text)
    return to_num(m.group(1)) if m else None

def clean(c):
    return re.sub(r"<\|[^|<>]*\|>|<eos>", "", c)

def correct_reward(completions, gold, **kw):
    out = []
    for c, g in zip(map(clean, completions), gold):
        a = answer(c)
        out.append(2.0 if a is not None and abs(a - float(g)) < 1e-6 else 0.0)
    return out

def format_reward(completions, **kw):
    return [0.5 if re.fullmatch(r"\s*<think>.*?</think>\s*<answer>[^<]*</answer>\s*", clean(c), re.S) else 0.0 for c in completions]

rows = []
for line in open(args.data):
    r = json.loads(line)
    g = to_num(str(r["gold"])) if "gold" in r else answer(r["completion"])
    if g is not None: rows.append({"prompt": r["prompt"], "gold": str(g)})
print(f"GRPO prompts: {len(rows)}")
data = Dataset.from_list(rows).shuffle(seed=args.seed)

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
if tok.pad_token is None: tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
model.enable_input_require_grads()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"trainable parameters: {trainable:,}")

cfg = GRPOConfig(
    output_dir=args.out, max_steps=args.max_steps, learning_rate=args.lr, seed=args.seed,
    per_device_train_batch_size=args.bsz, gradient_accumulation_steps=args.accum, num_generations=args.group,
    max_completion_length=args.max_new, temperature=0.8, loss_type="grpo", beta=0.0, disable_dropout=True,
    gradient_checkpointing=dev == "cuda", bf16=dev == "cuda", use_cpu=dev == "cpu",
    logging_steps=min(5, args.max_steps), save_strategy="steps", save_steps=25, save_total_limit=2, report_to="none")
trainer = GRPOTrainer(model=model, processing_class=tok, args=cfg, train_dataset=data,
                      reward_funcs=[correct_reward, format_reward])
t0 = time.time()
trainer.train()
trainer.model.save_pretrained(args.out)
log = trainer.state.log_history
json.dump({"config": vars(args), "trainable": trainable, "seconds": time.time() - t0, "log": log},
          open(os.path.join(args.out, "train_log.json"), "w"))
pts = [(e["step"], e["reward"]) for e in log if "reward" in e]
if pts:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 3.5)); plt.plot(*zip(*pts), marker="o")
    plt.xlabel("GRPO step"); plt.ylabel("mean reward (max 2.5)")
    os.makedirs("figures", exist_ok=True); plt.savefig("figures/grpo_reward.png", dpi=150, bbox_inches="tight")
print(f"saved adapter to {args.out} ({time.time() - t0:.0f}s)")

"""
Refined decoder-only training for the GenAI Phase 1 project.

Run from the genai_project/ directory:
  python phase1_transformers/train_decoder_refined.py --gate none --seed 0

The default model remains within the handout limits:
  d_model=256, layers=4, heads=4, max_len=256.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from common.attention import DecoderLM


SPECIAL = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
TOKEN_RE = re.compile(r"[a-zA-Z']+|\d|[^\w\s]|\n")


def tokenize(text: str) -> list[str]:
    """Keep the original project's digit-by-digit tokenization for fair comparison."""
    return TOKEN_RE.findall(text.lower())


def clean_answer(text: str) -> str:
    return re.sub(r"<<.*?>>", "", text)


def format_record(row: dict[str, Any]) -> str:
    if isinstance(row.get("text"), str):
        return row["text"]
    question = str(row["question"])
    answer = clean_answer(str(row["answer"]))
    return f"question: {question}\nanswer: {answer}"


def load_split(split: str, data_dir: str | None) -> list[str]:
    """Load local GSM8K-style JSONL, or fall back to Hugging Face GSM8K."""
    if data_dir:
        path = Path(data_dir) / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"Expected {path}. Local mode requires train.jsonl and test.jsonl."
            )
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
                records.append(format_record(row))
        return records

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The `datasets` package is required for Hugging Face mode. "
            "Install it with `pip install datasets`, or provide --data_dir "
            "containing train.jsonl and test.jsonl."
        ) from exc

    dataset = load_dataset("openai/gsm8k", "main", split=split)
    return [
        f"question: {q}\nanswer: {clean_answer(a)}"
        for q, a in zip(dataset["question"], dataset["answer"])
    ]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_examples(texts: list[str], max_len: int) -> tuple[list[dict[str, Any]], int]:
    examples: list[dict[str, Any]] = []
    dropped = 0
    for raw in texts:
        words = tokenize(raw)
        if "\nanswer:" not in raw:
            dropped += 1
            continue
        prompt = raw.split("\nanswer:", 1)[0] + "\nanswer:"
        prompt_len = len(tokenize(prompt))
        if len(words) + 2 > max_len or prompt_len >= len(words):
            dropped += 1
            continue
        examples.append(
            {
                "raw": raw,
                "words": words,
                "prompt_len": prompt_len,
            }
        )
    return examples, dropped


def build_vocab(train_examples: list[dict[str, Any]], min_freq: int) -> tuple[list[str], dict[str, int]]:
    counts = Counter(w for ex in train_examples for w in ex["words"])
    itos = ["<pad>", "<unk>", "<bos>", "<eos>"]
    itos.extend(sorted(w for w, count in counts.items() if count >= min_freq))
    stoi = {word: idx for idx, word in enumerate(itos)}
    return itos, stoi


def encode_examples(examples: list[dict[str, Any]], stoi: dict[str, int]) -> list[dict[str, Any]]:
    encoded = []
    for ex in examples:
        ids = [SPECIAL["<bos>"]]
        ids.extend(stoi.get(w, SPECIAL["<unk>"]) for w in ex["words"])
        ids.append(SPECIAL["<eos>"])
        encoded.append({**ex, "ids": ids})
    return encoded


def pack(batch: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if not batch:
        raise ValueError("Cannot pack an empty batch.")
    max_len = max(len(ex["ids"]) for ex in batch)
    ids = torch.full((len(batch), max_len), SPECIAL["<pad>"], dtype=torch.long)
    prompt_lens = torch.tensor([ex["prompt_len"] for ex in batch], dtype=torch.long)
    for i, ex in enumerate(batch):
        ids[i, : len(ex["ids"])] = torch.tensor(ex["ids"], dtype=torch.long)
    return ids.to(device), prompt_lens.to(device)


def target_selection(
    ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    objective: str,
) -> torch.Tensor:
    """Boolean mask over next-token targets. Prompt loss is optional."""
    targets = ids[:, 1:]
    selected = targets.ne(SPECIAL["<pad>"])
    if objective == "answer":
        # Sequence positions are [BOS=0, prompt=1..P, answer=P+1.., EOS].
        target_positions = torch.arange(1, ids.size(1), device=ids.device).unsqueeze(0)
        selected = selected & (target_positions > prompt_lens.unsqueeze(1))
    return selected


def loss_sum(
    logits: torch.Tensor,
    ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    objective: str,
) -> tuple[torch.Tensor, int]:
    targets = ids[:, 1:]
    selected = target_selection(ids, prompt_lens, objective)
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).view_as(targets)
    count = int(selected.sum().item())
    if count == 0:
        raise RuntimeError(f"Batch contains no target tokens for objective={objective!r}.")
    return (per_token * selected).sum(), count


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    device: torch.device,
    objective: str,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(examples), batch_size):
        ids, prompt_lens = pack(examples[start : start + batch_size], device)
        logits = model(ids[:, :-1])
        batch_total, count = loss_sum(logits, ids, prompt_lens, objective)
        total_loss += float(batch_total.item())
        total_tokens += count
    mean_loss = total_loss / max(total_tokens, 1)
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 40.0)),
        "tokens": total_tokens,
    }


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def train_epoch(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    objective: str,
    batch_size: int,
    grad_clip: float,
) -> float:
    model.train()
    order = list(range(len(examples)))
    random.shuffle(order)
    total_loss = 0.0
    total_tokens = 0

    for start in range(0, len(order), batch_size):
        batch = [examples[i] for i in order[start : start + batch_size]]
        ids, prompt_lens = pack(batch, device)
        logits = model(ids[:, :-1])
        batch_total, count = loss_sum(logits, ids, prompt_lens, objective)
        optimizer.zero_grad(set_to_none=True)
        (batch_total / count).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        total_loss += float(batch_total.detach().item())
        total_tokens += count

    return total_loss / max(total_tokens, 1)


def normalized_number(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.replace(",", "").strip()
    if not value:
        return None
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
        return format(number, ".12g")
    except ValueError:
        return value


def extract_final_answer(text: str) -> str | None:
    """Strict GSM8K-style parser: only count answers following the #### marker."""
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    return normalized_number(match.group(1)) if match else None


def readable_tokens(tokens: list[int], itos: list[str]) -> str:
    pieces = [itos[i] for i in tokens if i > 3]
    return " ".join(pieces).replace(" \n ", "\n").strip()


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: list[int],
    itos: list[str],
    device: torch.device,
    max_len: int,
) -> tuple[list[int], str]:
    model.eval()
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    for _ in range(max_len - len(prompt_ids)):
        logits = model(ids)[0, -1]
        next_id = int(torch.argmax(logits).item())
        if next_id == SPECIAL["<eos>"]:
            break
        generated.append(next_id)
        ids = torch.cat(
            [ids, torch.tensor([[next_id]], dtype=torch.long, device=device)],
            dim=1,
        )
    flat_text = "".join(itos[i] for i in generated if i > 3)
    return generated, flat_text


@torch.no_grad()
def generation_eval(
    model: torch.nn.Module,
    test_examples: list[dict[str, Any]],
    stoi: dict[str, int],
    itos: list[str],
    device: torch.device,
    max_len: int,
    gen_n: int,
) -> dict[str, Any]:
    if not test_examples:
        return {"evaluated": 0, "exact_match": None, "format_rate": None, "examples": []}

    n = min(gen_n, len(test_examples))
    # Identical example indices for every seed and gating condition.
    indices = sorted(random.Random(2026).sample(range(len(test_examples)), n))
    correct = 0
    formatted = 0
    examples_out = []

    for index in indices:
        ex = test_examples[index]
        prompt = ex["raw"].split("\nanswer:", 1)[0] + "\nanswer:"
        prompt_words = tokenize(prompt)
        prompt_ids = [SPECIAL["<bos>"]] + [
            stoi.get(w, SPECIAL["<unk>"]) for w in prompt_words
        ]
        generated_ids, generated_flat = generate(model, prompt_ids, itos, device, max_len)

        gold_tail = ex["raw"].split("####")[-1]
        gold_match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", gold_tail)
        gold = normalized_number(gold_match.group(0)) if gold_match else None
        pred = extract_final_answer(generated_flat)
        has_marker = "####" in generated_flat
        formatted += int(has_marker)
        hit = gold is not None and pred is not None and pred == gold
        correct += int(hit)

        if len(examples_out) < 10:
            examples_out.append(
                {
                    "question": ex["raw"].split("\nanswer:", 1)[0].replace("question: ", "", 1)[:500],
                    "generated": readable_tokens(generated_ids, itos)[:1000],
                    "generated_final": pred,
                    "gold_final": gold,
                    "exact_match": bool(hit),
                    "format_ok": bool(has_marker),
                }
            )

    return {
        "evaluated": n,
        "exact_match": correct / n,
        "exact_match_count": correct,
        "format_rate": formatted / n,
        "format_count": formatted,
        "sample_seed": 2026,
        "examples": examples_out,
    }


@torch.no_grad()
def sanity_checks(
    model: torch.nn.Module,
    test_examples: list[dict[str, Any]],
    device: torch.device,
    max_len: int,
    test_full_ppl: float,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    checks: dict[str, Any] = {}

    # Check 1: causal masking and padding invariance.
    candidate = next((ex for ex in test_examples if len(ex["ids"]) > 16), None)
    causal_ok = False
    padding_ok = False
    if candidate is not None:
        ids = torch.tensor([candidate["ids"]], dtype=torch.long, device=device)
        change_at = min(10, ids.size(1) - 2)
        changed = ids.clone()
        replacement = 4 if ids[0, change_at].item() != 4 else 5
        changed[0, change_at] = replacement
        out_a = model(ids)
        out_b = model(changed)
        causal_ok = bool(torch.allclose(out_a[:, :change_at], out_b[:, :change_at], atol=1e-5))

        if ids.size(1) + 2 <= max_len:
            padded = torch.cat(
                [ids, torch.full((1, 2), SPECIAL["<pad>"], dtype=torch.long, device=device)],
                dim=1,
            )
            out_pad = model(padded)
            padding_ok = bool(torch.allclose(out_a, out_pad[:, : ids.size(1)], atol=1e-5))

    checks["masking"] = {
        "causality_before_perturbation": causal_ok,
        "padding_invariance": padding_ok,
    }

    # Check 2: order sensitivity. Shuffle only the body; retain BOS/EOS.
    shuffled = []
    for i, ex in enumerate(test_examples):
        ids = list(ex["ids"])
        body = ids[1:-1]
        random.Random(i).shuffle(body)
        shuffled.append({**ex, "ids": [ids[0]] + body + [ids[-1]]})
    shuffled_metrics = evaluate_loss(model, shuffled, device, "full", batch_size)
    checks["order_sensitivity"] = {
        "real_test_perplexity": test_full_ppl,
        "shuffled_test_perplexity": shuffled_metrics["perplexity"],
        "shuffled_is_harder": shuffled_metrics["perplexity"] > test_full_ppl,
    }
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", default="none", choices=["none", "headwise", "elementwise"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--min_freq", type=int, default=2)
    parser.add_argument("--dev_fraction", type=float, default=0.05)
    parser.add_argument("--objective", choices=["full", "answer"], default="full")
    parser.add_argument("--gen_n", type=int, default=100)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--output_dir", default=".")
    args = parser.parse_args()

    if args.d_model % args.heads != 0:
        parser.error("--d_model must be divisible by --heads")
    if not (0.0 < args.dev_fraction < 0.3):
        parser.error("--dev_fraction must be between 0 and 0.3")
    if args.max_len < 32:
        parser.error("--max_len must be at least 32")

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    results_dir = output_dir / "results" / "decoder_refined"
    figures_dir = output_dir / "figures" / "decoder_refined"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_train = load_split("train", args.data_dir)
    raw_test = load_split("test", args.data_dir)
    train_all, dropped_train = make_examples(raw_train, args.max_len)
    test_examples, dropped_test = make_examples(raw_test, args.max_len)
    if len(train_all) < 20 or not test_examples:
        raise RuntimeError("Too few usable examples after max_len filtering.")

    # Fixed split independent of model seed: identical examples across all ablations.
    split_rng = random.Random(0)
    split_rng.shuffle(train_all)
    n_dev = max(1, int(len(train_all) * args.dev_fraction))
    dev_examples = train_all[:n_dev]
    train_examples = train_all[n_dev:]

    itos, stoi = build_vocab(train_examples, args.min_freq)
    train_examples = encode_examples(train_examples, stoi)
    dev_examples = encode_examples(dev_examples, stoi)
    test_examples = encode_examples(test_examples, stoi)

    test_tokens = [w for ex in test_examples for w in ex["words"]]
    unk_rate = sum(w not in stoi for w in test_tokens) / max(len(test_tokens), 1)

    print(
        f"device={device}  train={len(train_examples)}  dev={len(dev_examples)}  "
        f"test={len(test_examples)}  dropped_train={dropped_train}  "
        f"dropped_test={dropped_test}  vocab={len(itos)}  test_unk={unk_rate:.4f}"
    )
    print(
        f"objective={args.objective}  gate={args.gate}  seed={args.seed}  "
        f"model={args.d_model}x{args.layers}x{args.heads}  max_len={args.max_len}"
    )

    model = DecoderLM(
        len(itos),
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        d_ff=4 * args.d_model,
        max_len=args.max_len,
        dropout=args.dropout,
        gate_type=args.gate,
        pad_id=SPECIAL["<pad>"],
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"parameters={param_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    steps_per_epoch = math.ceil(len(train_examples) / args.batch_size)
    scheduler = make_scheduler(
        optimizer,
        total_steps=steps_per_epoch * args.epochs,
        warmup_ratio=args.warmup_ratio,
    )

    train_curve: list[float] = []
    dev_curve: list[float] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_epoch(
            model, train_examples, optimizer, scheduler, device,
            args.objective, args.batch_size, grad_clip=1.0,
        )
        dv = evaluate_loss(
            model, dev_examples, device, args.objective, args.batch_size
        )
        train_curve.append(tr_loss)
        dev_curve.append(dv["loss"])
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:02d}  train_loss={tr_loss:.4f}  "
            f"dev_loss={dv['loss']:.4f}  dev_ppl={dv['perplexity']:.2f}  "
            f"lr={current_lr:.2e}"
        )

        if dv["loss"] < best_loss - args.min_delta:
            best_loss = dv["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping after {epoch} epochs (best epoch {best_epoch})")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)

    test_full = evaluate_loss(model, test_examples, device, "full", args.batch_size)
    test_answer = evaluate_loss(model, test_examples, device, "answer", args.batch_size)
    dev_full = evaluate_loss(model, dev_examples, device, "full", args.batch_size)
    dev_answer = evaluate_loss(model, dev_examples, device, "answer", args.batch_size)

    # For direct comparability to the original decoder, keep full-sequence perplexity.
    print(
        f"\nbest_epoch={best_epoch}  "
        f"TEST full_ppl={test_full['perplexity']:.2f}  "
        f"TEST answer_ppl={test_answer['perplexity']:.2f}"
    )

    gen_metrics = generation_eval(
        model, test_examples, stoi, itos, device, args.max_len, args.gen_n
    )
    checks = sanity_checks(
        model, test_examples, device, args.max_len,
        test_full["perplexity"], args.batch_size,
    )
    print(
        f"greedy exact match={gen_metrics['exact_match_count']}/"
        f"{gen_metrics['evaluated']}  format_rate={gen_metrics['format_rate']}"
    )
    print(f"sanity checks: {json.dumps(checks, sort_keys=True)}")

    run_name = f"{args.gate}_{args.objective}_seed{args.seed}"
    checkpoint_path = results_dir / f"{run_name}.pt"
    metrics_path = results_dir / f"{run_name}.json"
    figure_path = figures_dir / f"{run_name}.png"

    checkpoint = {
        "state": best_state,
        "itos": itos,
        "stoi": stoi,
        "cfg": {
            "d_model": args.d_model,
            "heads": args.heads,
            "layers": args.layers,
            "d_ff": 4 * args.d_model,
            "dropout": args.dropout,
            "max_len": args.max_len,
            "gate": args.gate,
            "objective": args.objective,
            "pad_id": SPECIAL["<pad>"],
            "unk_id": SPECIAL["<unk>"],
            "bos_id": SPECIAL["<bos>"],
            "eos_id": SPECIAL["<eos>"],
        },
    }
    torch.save(checkpoint, checkpoint_path)

    metrics = {
        "run_name": run_name,
        "seed": args.seed,
        "gate": args.gate,
        "objective": args.objective,
        "params": param_count,
        "train_examples": len(train_examples),
        "dev_examples": len(dev_examples),
        "test_examples": len(test_examples),
        "dropped_train_examples": dropped_train,
        "dropped_test_examples": dropped_test,
        "vocab_size": len(itos),
        "test_unk_rate": unk_rate,
        "best_epoch": best_epoch,
        "epochs_completed": len(train_curve),
        "best_dev_objective_loss": best_loss,
        "dev_full": dev_full,
        "dev_answer": dev_answer,
        "test_full": test_full,
        "test_answer": test_answer,
        "generation": gen_metrics,
        "sanity_checks": checks,
        "train_curve": train_curve,
        "dev_curve": dev_curve,
        "checkpoint": str(checkpoint_path),
        "config": vars(args),
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(7, 4))
        plt.plot(train_curve, label="train")
        plt.plot(dev_curve, label="dev")
        plt.axvline(best_epoch - 1, linestyle="--", alpha=0.5, label=f"best epoch {best_epoch}")
        plt.xlabel("epoch")
        plt.ylabel(f"loss ({args.objective} objective)")
        plt.title(f"Decoder-only | {args.gate} gate | seed {args.seed}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figure_path, dpi=160)
        plt.close()
    except ImportError:
        print("matplotlib not installed; skipped loss-curve figure.")

    print(f"saved checkpoint: {checkpoint_path}")
    print(f"saved metrics:    {metrics_path}")
    print(f"saved curve:      {figure_path}")


if __name__ == "__main__":
    main()


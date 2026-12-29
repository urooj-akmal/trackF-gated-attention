"""Offline checks on a tiny random Qwen2 (no download). python test_gated_retrofit.py"""
import copy, torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from peft import LoraConfig, get_peft_model
from gated_retrofit import attach_gates, sink_stats

def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg._attn_implementation = "eager"
    return Qwen2ForCausalLM(cfg).eval()

ids = torch.randint(0, 200, (2, 20))
base = tiny()
with torch.no_grad():
    ref = base(ids).logits
ref_raw, _ = sink_stats(base, None, ids[:1])

def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    assert ok

for mode in ("headwise", "constant"):
    m = copy.deepcopy(base); gates = attach_gates(m, mode, "scaled")
    with torch.no_grad():
        check(f"{mode}/scaled gate is an exact identity at init", torch.allclose(m(ids).logits, ref, atol=1e-5))

m = copy.deepcopy(base); gates = attach_gates(m, "headwise", "sigmoid", 4.0)
with torch.no_grad():
    out = m(ids).logits
check("sigmoid gate starts near 0.982", abs(gates[0].last.mean().item() - 0.98201) < 1e-4)
check("sigmoid gate changes outputs slightly", 0 < (out - ref).abs().max().item() < 1.0)

with torch.no_grad():
    for g in gates:                                          # push gates far from 1, input-dependent
        g.weight.normal_(0, 1.0); g.bias.zero_()
    a = m(ids).logits
    changed = ids.clone(); changed[:, -1] = (changed[:, -1] + 1) % 200
    b = m(changed).logits
check("causality holds with the gate", torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5))
raw, eff = sink_stats(m, gates, ids[:1])
check("layer-0 softmax weights are unchanged by any gate (frozen Q/K)", torch.allclose(raw[0], ref_raw[0], atol=1e-6))
check("deeper layers can change only indirectly", not torch.allclose(raw[1:], ref_raw[1:], atol=1e-6))
check("effective sink mass is below raw when gates < 1", bool((eff < raw).all()))

with torch.no_grad():                                       # KV-cache generation must match a full forward
    full = m(ids[:1], use_cache=False).logits
    first = m(ids[:1, :10], use_cache=True)
    cache, steps = first.past_key_values, [first.logits]
    for t in range(10, 20):
        o = m(ids[:1, t:t + 1], past_key_values=cache, use_cache=True)
        cache = o.past_key_values; steps.append(o.logits)
check("cached decoding equals full forward", torch.allclose(torch.cat(steps, 1), full, atol=1e-4))

lm = get_peft_model(tiny(), LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
gates = attach_gates(lm, "headwise", "sigmoid")
lm.train(); lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
lm.enable_input_require_grads()
lm(input_ids=ids, labels=ids, use_cache=False).loss.backward()
check("gates get gradients with PEFT + gradient checkpointing",
      all(p.grad is not None and p.grad.abs().sum() > 0 for p in gates.parameters()))
check("frozen base weights get no gradient",
      all(p.grad is None for n, p in lm.named_parameters() if "lora_" not in n))
merged = lm.merge_and_unload().eval(); 
print("gate parameters on Qwen2.5-1.5B (28 layers, 12 heads, d=1536):", 28 * (12 * 1536 + 12))
print("all checks passed")

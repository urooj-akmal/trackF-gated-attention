"""Add a Gated-Attention output gate (Qiu et al.) to an already-pretrained decoder LLM via hooks.

The gate multiplies each head's output (the input of o_proj) by a function of the attention layer input.
It never touches Q, K or the softmax, so with frozen Q/K the FIRST layer's attention weights cannot change.

gate modes
  headwise : one input-dependent value per head and token (paper's main variant)
  constant : one learned value per head, input-independent (control: rescaling without token dependence)
gate forms
  sigmoid : sigmoid(z), z bias starts at `init_bias` (paper's form; starts near 0.98 for init_bias=4)
  scaled  : 2*sigmoid(z), starts exactly at 1 (identity; a deviation from the paper, report it as such)
"""
import torch
import torch.nn as nn


class AttnGate(nn.Module):
    def __init__(self, d_model, n_heads, mode="headwise", form="sigmoid", init_bias=4.0):
        super().__init__()
        assert mode in ("headwise", "constant") and form in ("sigmoid", "scaled")
        self.mode, self.form, self.n_heads = mode, form, n_heads
        b0 = 0.0 if form == "scaled" else init_bias
        self.bias = nn.Parameter(torch.full((n_heads,), float(b0)))
        if mode == "headwise":
            self.weight = nn.Parameter(torch.zeros(n_heads, d_model))

    def forward(self, x):                                   # x: (B, T, d_model)
        z = self.bias.float().expand(*x.shape[:2], self.n_heads)
        if self.mode == "headwise":
            z = z + nn.functional.linear(x.float(), self.weight.float())
        g = torch.sigmoid(z)
        return 2 * g if self.form == "scaled" else g        # (B, T, H)


def find_attention_layers(model):
    layers = [m for n, m in model.named_modules() if n.endswith("self_attn") and hasattr(m, "o_proj")]
    if not layers:
        raise ValueError("no self_attn modules with o_proj found")
    return layers


def attach_gates(model, mode="headwise", form="sigmoid", init_bias=4.0):
    """Attach one gate per attention layer. Call AFTER get_peft_model / merge_and_unload.
    Returns an nn.ModuleList holding the gates (they are not part of model.state_dict())."""
    cfg = model.config
    n_heads, d_model = cfg.num_attention_heads, cfg.hidden_size
    device = next(model.parameters()).device
    gates = nn.ModuleList()
    for attn in find_attention_layers(model):
        gate = AttnGate(d_model, n_heads, mode, form, init_bias).to(device)
        gates.append(gate)

        def stash(module, args, kwargs):
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            module._gate_input = x

        def apply(module, args, attn=attn, gate=gate):
            out = args[0]                                   # (B, T, H * d_head)
            g = gate(attn._gate_input)
            gate.last = g.detach()
            d_head = out.shape[-1] // gate.n_heads
            return (out * g.repeat_interleave(d_head, dim=-1).to(out.dtype),)

        attn.register_forward_pre_hook(stash, with_kwargs=True)
        attn.o_proj.register_forward_pre_hook(apply)
    return gates


@torch.no_grad()
def sink_stats(model, gates, input_ids):
    """First-token statistics for one unpadded sequence (model loaded with attn_implementation='eager').
    raw       : mean softmax weight on token 0 over queries 1..T-1, per (layer, head)
    effective : the same weight multiplied by that head's gate, i.e. what actually reaches o_proj"""
    atts = model(input_ids, output_attentions=True, use_cache=False).attentions
    raw, eff = [], []
    for i, a in enumerate(atts):
        a0 = a[0, :, 1:, 0].float()                          # (H, T-1)
        g = gates[i].last[0, 1:, :].T.float() if gates is not None else torch.ones_like(a0)
        raw.append(a0.mean(-1))
        eff.append((a0 * g).mean(-1))
    return torch.stack(raw).cpu(), torch.stack(eff).cpu()

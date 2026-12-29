import math
import torch
import torch.nn as nn


def causal_mask(T, device=None):
    # True = allowed to look. Token i may see tokens 0..i only.
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device)).view(1, 1, T, T)


def padding_mask(keep):
    # keep: (B, T_k) bool, True for real tokens, False for padding.
    return keep[:, None, None, :]  # (B, 1, 1, T_k)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, gate_type="none"):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert gate_type in ("none", "headwise", "elementwise")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.gate_type = gate_type

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        if gate_type == "headwise":
            self.gate_proj = nn.Linear(d_model, n_heads)
        elif gate_type == "elementwise":
            self.gate_proj = nn.Linear(d_model, d_model)

        self.last_gate = None  # saved for diagnostics

    def forward(self, x_q, x_kv, mask=None):
        B, T_q, _ = x_q.shape
        T_k = x_kv.shape[1]

        q = self.q_proj(x_q)
        k = self.k_proj(x_kv)
        v = self.v_proj(x_kv)

        q = q.view(B, T_q, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T_k, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T_k, self.n_heads, self.d_head).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        out = weights @ v  # (B, H, T_q, d_head)

        # Gate: computed from the layer input, applied after attention, before out_proj
        if self.gate_type == "headwise":
            g = torch.sigmoid(self.gate_proj(x_q))           # (B, T_q, H)
            g = g.transpose(1, 2).unsqueeze(-1)              # (B, H, T_q, 1)
            out = out * g
            self.last_gate = g.detach()
        elif self.gate_type == "elementwise":
            g = torch.sigmoid(self.gate_proj(x_q))           # (B, T_q, d_model)
            g = g.view(B, T_q, self.n_heads, self.d_head).transpose(1, 2)
            out = out * g
            self.last_gate = g.detach()

        out = out.transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        out = self.out_proj(out)
        return out, weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1).float()            # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))                 # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, gate_type="none", cross_attn=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, gate_type)
        self.cross_attn = None
        if cross_attn:
            self.ln_c = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads, gate_type)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask=None, enc_out=None, cross_mask=None):
        h = self.ln1(x)
        a, w = self.self_attn(h, h, self_mask)
        x = x + self.drop(a)
        if self.cross_attn is not None:
            h = self.ln_c(x)
            c, _ = self.cross_attn(h, enc_out, cross_mask)
            x = x + self.drop(c)
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x, w


class EncoderClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, d_model=128, n_heads=4, n_layers=2,
                 d_ff=512, max_len=128, dropout=0.1, gate_type="none", pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout, gate_type) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)
        self.scale = math.sqrt(d_model)

    def forward(self, ids):
        keep = ids != self.pad_id                       # (B, T) True = real token
        mask = padding_mask(keep)                       # (B, 1, 1, T), no causal mask
        x = self.drop(self.pos(self.embed(ids) * self.scale))
        for blk in self.blocks:
            x, _ = blk(x, self_mask=mask)
        x = self.ln_f(x)
        k = keep.unsqueeze(-1).float()                  # (B, T, 1)
        pooled = (x * k).sum(1) / k.sum(1).clamp(min=1) # mean over real tokens only
        return self.classifier(pooled)                  # (B, n_classes)


class DecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, d_ff=512,
                 max_len=256, dropout=0.1, gate_type="none", pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout, gate_type) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.scale = math.sqrt(d_model)

    def forward(self, ids, return_attn=False):
        B, T = ids.shape
        keep = ids != self.pad_id
        mask = causal_mask(T, ids.device) & padding_mask(keep)   # (B, 1, T, T)
        x = self.drop(self.pos(self.embed(ids) * self.scale))
        attns = []
        for blk in self.blocks:
            x, w = blk(x, self_mask=mask)
            attns.append(w)
        logits = self.head(self.ln_f(x))                          # (B, T, vocab)
        return (logits, attns) if return_attn else logits


class EncoderDecoder(nn.Module):
    """T5-style seq2seq. Encoder: padding mask only. Decoder: causal+padding self-attention,
    plus cross-attention where Q comes from the decoder and K,V from the encoder output."""
    def __init__(self, vocab_size, d_model=256, n_heads=4, n_enc=3, n_dec=3, d_ff=1024,
                 max_src=256, max_tgt=32, dropout=0.1, gate_type="none", pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)   # shared by both sides
        self.enc_pos = PositionalEncoding(d_model, max_src)
        self.dec_pos = PositionalEncoding(d_model, max_tgt)
        self.drop = nn.Dropout(dropout)
        self.enc_blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout, gate_type) for _ in range(n_enc)])
        self.dec_blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout, gate_type, cross_attn=True) for _ in range(n_dec)])
        self.ln_enc = nn.LayerNorm(d_model)
        self.ln_dec = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.scale = math.sqrt(d_model)

    def encode(self, src):
        keep = src != self.pad_id                                  # (B, S)
        mask = padding_mask(keep)                                  # (B, 1, 1, S)
        x = self.drop(self.enc_pos(self.embed(src) * self.scale))
        for blk in self.enc_blocks:
            x, _ = blk(x, self_mask=mask)
        return self.ln_enc(x), keep

    def decode(self, tgt_in, enc_out, src_keep, return_cross=False):
        B, T = tgt_in.shape
        self_mask = causal_mask(T, tgt_in.device) & padding_mask(tgt_in != self.pad_id)   # (B, 1, T, T)
        cross_mask = padding_mask(src_keep)                                                 # (B, 1, 1, S)
        x = self.drop(self.dec_pos(self.embed(tgt_in) * self.scale))
        for blk in self.dec_blocks:
            x, _ = blk(x, self_mask=self_mask, enc_out=enc_out, cross_mask=cross_mask)
        return self.head(self.ln_dec(x))                                                    # (B, T, V)

    def forward(self, src, tgt_in):
        enc_out, keep = self.encode(src)
        return self.decode(tgt_in, enc_out, keep)

    @torch.no_grad()
    def generate(self, src, bos, eos, max_len=16):
        enc_out, keep = self.encode(src)
        out = torch.full((src.size(0), 1), bos, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(out, enc_out, keep)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            out = torch.cat([out, nxt[:, None]], 1)
            done |= nxt == eos
            if done.all():
                break
        return out[:, 1:]



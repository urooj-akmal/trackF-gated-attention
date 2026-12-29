import math
import torch
import torch.nn as nn
from common.attention import EncoderDecoder, causal_mask, padding_mask


class PointerEncoderDecoder(EncoderDecoder):
    """Encoder-decoder with a pointer-generator output layer (See et al., 2017).

    final(w) = p_gen * P_vocab(w) + (1 - p_gen) * sum of copy-attention over source positions holding w
    The copy attention is one dedicated attention head from the final decoder state over the encoder output.
    forward/decode return the LOG of the final distribution, so F.cross_entropy on it equals the NLL.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        d = self.head.in_features
        self.copy_q = nn.Linear(d, d)
        self.copy_k = nn.Linear(d, d)
        self.gen_gate = nn.Linear(d, 1)
        self._src = None
        self.last_pgen = None

    def encode(self, src):
        self._src = src                       # remembered so decode() can map copy-attention to token ids
        return super().encode(src)

    def decode(self, tgt_in, enc_out, src_keep, return_cross=False):
        B, T = tgt_in.shape
        self_mask = causal_mask(T, tgt_in.device) & padding_mask(tgt_in != self.pad_id)
        cross_mask = padding_mask(src_keep)
        x = self.drop(self.dec_pos(self.embed(tgt_in) * self.scale))
        for blk in self.dec_blocks:           # same computation as TransformerBlock.forward
            h = blk.ln1(x)
            a, _ = blk.self_attn(h, h, self_mask)
            x = x + blk.drop(a)
            h = blk.ln_c(x)
            c, _ = blk.cross_attn(h, enc_out, cross_mask)
            x = x + blk.drop(c)
            x = x + blk.drop(blk.ffn(blk.ln2(x)))
        h = self.ln_dec(x)                                                   # (B, T, d)
        p_vocab = torch.softmax(self.head(h), dim=-1)                        # (B, T, V)
        p_gen = torch.sigmoid(self.gen_gate(h))                              # (B, T, 1)
        scores = self.copy_q(h) @ self.copy_k(enc_out).transpose(1, 2) / math.sqrt(h.size(-1))   # (B, T, S)
        scores = scores.masked_fill(~src_keep[:, None, :], -1e9)
        copy_attn = torch.softmax(scores, dim=-1)
        idx = self._src.unsqueeze(1).expand(-1, T, -1)                       # (B, T, S) token ids
        p_copy = torch.zeros_like(p_vocab).scatter_add(2, idx, copy_attn)    # (B, T, V)
        self.last_pgen = p_gen.detach()
        return torch.log(p_gen * p_vocab + (1 - p_gen) * p_copy + 1e-9)


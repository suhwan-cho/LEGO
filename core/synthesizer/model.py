"""The view synthesizer F: a decoder-only LVSM transformer (arXiv:2410.17242) that renders one
egocentric RGB frame from one exocentric frame and the two cameras' Pluecker ray maps.

    (exo RGB [3,448,784], exo rays [6,448,784], ego rays [6,448,448]) -> ego RGB [3,448,448]

`LVSMPixelF` is a 1:1 structural clone of the public LVSM scene-level decoder-only model
(coast01/LVSM, `scene_decoder_only_256.pt`), from which the released synthesizer was fine-tuned:
  * tokens: 8x8 patches, (ph pw c) flattening; input-view token = [RGB*2-1 (3), o x d (3), d (3)]
    (LVSM orders the Pluecker channels [m, d]; ours are [d, m], swapped in `_md`)
  * query token: pose only, 6 channels [m, d]
  * block: pre-LN without bias + fused qkv + head-dim RMSNorm on q/k + GELU MLP x4
  * a LayerNorm before the blocks; head = LN -> Linear(dim -> 8*8*3) -> sigmoid
The moment scale differs from LVSM's per-scene normalisation (we divide by 2.5 m and keep metric
scale).

The confidence used by LEGO is not a separate head: it is read from this model's own attention
(ego queries -> exo keys of the last 8 blocks) during the render pass, see conditions.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class QKNormAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.dh = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = nn.RMSNorm(self.dh)
        self.k_norm = nn.RMSNorm(self.dh)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


def _mlp(dim, ratio=4.0):
    return nn.Sequential(
        nn.Linear(dim, int(dim * ratio), bias=False), nn.GELU(),
        nn.Linear(int(dim * ratio), dim, bias=False))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, bias=False)
        self.attn = QKNormAttention(dim, heads)
        self.n2 = nn.LayerNorm(dim, bias=False)
        self.mlp = _mlp(dim)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


def patchify(x, patch):
    """[B, C, H, W] -> [B, (H/p)*(W/p), p*p*C]"""
    B, C, H, W = x.shape
    x = x.view(B, C, H // patch, patch, W // patch, patch)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // patch) * (W // patch), patch * patch * C)


class LVSMPixelF(nn.Module):
    PATCH = 8

    def __init__(self, dim=768, depth=24, heads=12):
        super().__init__()
        self.dim = dim
        p2 = self.PATCH * self.PATCH
        self.exo_embed = nn.Linear(p2 * 9, dim, bias=False)      # LVSM image_tokenizer.1
        self.query_embed = nn.Linear(p2 * 6, dim, bias=False)    # LVSM target_pose_tokenizer.1
        self.input_ln = nn.LayerNorm(dim, bias=False)            # LVSM transformer_input_layernorm
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, bias=False)                # LVSM image_token_decoder.0
        self.head = nn.Linear(dim, p2 * 3, bias=False)           # LVSM image_token_decoder.1

    @staticmethod
    def _md(pl):
        """our Pluecker order [d(3), m(3)] -> LVSM order [m(3), d(3)]"""
        return torch.cat([pl[:, 3:], pl[:, :3]], dim=1)

    def forward(self, exo_rgb, exo_pluecker, ego_pluecker, return_qtokens=False):
        """exo_rgb [B,V,3,He,We] in [0,1]; exo_pluecker [B,6,He,We] (shared by the V views) or
        [B,V,6,He,We]; ego_pluecker [B,6,Hq,Wq] -> ego RGB [B,3,Hq,Wq] in [0,1].
        There is no positional embedding (rays carry position), so the token count may vary."""
        B = exo_rgb.shape[0]
        p = self.PATCH
        if exo_pluecker.dim() == 4:
            exo = exo_rgb[:, 0]
            xt = self.exo_embed(patchify(torch.cat([exo * 2 - 1, self._md(exo_pluecker)], dim=1), p))
        else:
            xt = torch.cat([self.exo_embed(patchify(torch.cat(
                [exo_rgb[:, v] * 2 - 1, self._md(exo_pluecker[:, v])], dim=1), p))
                for v in range(exo_rgb.shape[1])], dim=1)
        qt = self.query_embed(patchify(self._md(ego_pluecker), p))
        n_exo = xt.shape[1]
        x = self.input_ln(torch.cat([xt, qt], dim=1))
        for blk in self.blocks:
            x = blk(x)
        q = self.norm(x[:, n_exo:])
        y = self.head(q)
        gh, gw = ego_pluecker.shape[-2] // p, ego_pluecker.shape[-1] // p
        y = y.view(B, gh, gw, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(B, 3, gh * p, gw * p)
        out = torch.sigmoid(y)
        return (out, q) if return_qtokens else out

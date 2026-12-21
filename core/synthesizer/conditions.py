"""Building the LEGO conditions from the frozen synthesizer (paper Sec. 3.2 and App.).

One pass of F per frame gives three signals per clip; tools/precompute.py writes them to disk:

  grayconf  [16,13,56,56]  conditioning latent: the render with low-confidence pixels set to
                           mid-gray (tau = 0.30), encoded by the Wan-VAE in video mode
  render    [16,13,56,56]  the unmasked render, VAE-encoded (ARC's rendering target E)
  conf      [13,56,56]     ARC's confidence on the DiT token grid

Confidence = top-16 mass of the synthesizer's own attention from an ego query token to the exo
key tokens, averaged over heads and over the last 8 of the 24 blocks, with the softmax
re-normalised over the exo keys only. It is a peakedness measure (the same idea as photometric
confidence in multi-view stereo): a uniform distribution gives ~0.003, so tau = 0.30 keeps only
queries whose evidence is about 100x more concentrated than chance. No labels are involved.

Two grids are used on purpose:
  * the gate works on the full 56x56 query grid (5,488 exo keys);
  * ARC works on the 28x28 DiT token grid: the attention is 2x2 average-pooled on both the
    query and the key side (1,372 keys), re-normalised, and the top-16 mass is taken there.
ARC's confidence is computed on the 13 frames that align with the latent frames
(pixel frame 0, 4, 8, ..., 48) and bilinearly upsampled to 56x56.

`conf_quant8`: the Ego-Exo4D conditions of the paper's Table 1 were derived from pooled maps that
had been stored as 8-bit (per-frame min/max); the round-trip biases the confidence upward by
about 0.04 on average (small keys collapse to zero and the re-normalisation redistributes their
mass). `quantize_roundtrip` reproduces it when asked; the transfer sets were run without it.
"""
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as TF

from core.weights import WAN_DIR
from .model import LVSMPixelF
from .raymap import EXO_H, EXO_W, ego_rays, exo_pluecker_for, pluecker, relative_w2c

N_FRAMES = 49                       # pixel frames per clip
LAT_F = 13                          # latent frames (1 + 48/4)
FRAME_OF_LATENT = [0] + [4 * k for k in range(1, LAT_F)]   # latent k <- pixel frame
DEPTH, LAST_K, TOPK = 24, 8, 16     # F blocks; confidence from the last 8
QH = 56                             # ego query grid (448/8): the gate's resolution
NEXO = 56 * 98                      # exo tokens (448/8 x 784/8)
GE_H, GE_W, GX_H, GX_W = 28, 28, 28, 49   # DiT token grids (2x2-pooled): ARC's resolution
GRAY = 128                          # gate fill value (mid-gray is neutral for the VAE)
DEFAULT_TAU = 0.30
VAE_PATH = str(WAN_DIR)


def read_video(path, n=N_FRAMES):
    cap = cv2.VideoCapture(path)
    frames = []
    for _ in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != n:
        raise IOError(f"{path}: {len(frames)}/{n} frames")
    return frames


def load_f(ckpt_path, device="cuda"):
    """Synthesizer + a per-block capture of the attention inputs (needed for the confidence)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    f = LVSMPixelF(dim=ck["args"]["dim"], depth=DEPTH, heads=ck["args"].get("heads") or 12)
    f.load_state_dict(ck["model"])
    f = f.to(device).eval()
    cap = {}
    for li, blk in enumerate(f.blocks):
        blk.attn.register_forward_pre_hook((lambda i: lambda mod, ar: cap.__setitem__(i, ar[0]))(li))
    return f, cap, ck


def pool_qk(a):
    """[H, 3136, 5488] -> [H, 784, 1372]: 2x2 average pooling of both the query and key grids."""
    H = a.shape[0]
    a = a.view(H, 56, 56, NEXO).permute(0, 3, 1, 2)
    a = TF.avg_pool2d(a, 2).permute(0, 2, 3, 1).reshape(H, 784, 56, 98)
    a = TF.avg_pool2d(a.reshape(H * 784, 1, 56, 98), 2).reshape(H, 784, GX_H * GX_W)
    return a


def quantize_roundtrip(maps):
    """Per-frame 8-bit min/max quantisation and dequantisation of the pooled maps [13,784,1372]."""
    mn = maps.amin(dim=(1, 2), keepdim=True)
    mx = maps.amax(dim=(1, 2), keepdim=True)
    q = ((maps - mn) / (mx - mn).clamp_min(1e-12) * 255.0).round()
    return q / 255.0 * (mx - mn) + mn


def _last8_attention(f, cap):
    """Ego->exo attention of the last 8 blocks from the captured block inputs: a generator of
    [H, 3136, 5488] softmax maps (over the exo keys), one per block."""
    for li in range(DEPTH - LAST_K, DEPTH):
        x = cap[li]
        at = f.blocks[li].attn
        B, N, D = x.shape
        q, k, _ = at.qkv(x).view(B, N, 3, at.h, at.dh).permute(2, 0, 3, 1, 4)
        q, k = at.q_norm(q), at.k_norm(k)
        lg = (q[0, :, NEXO:, :].float() @ k[0, :, :NEXO, :].float().transpose(-1, -2)) / at.dh ** 0.5
        yield lg.softmax(-1)


@torch.no_grad()
def render_and_conf(f, cap, clip_dir, entry, device, data_dir=None, conf_quant8=False):
    """Render the 49 ego frames of one clip and both confidence maps from the same F passes.

    Returns (frames uint8 [49,448,448,3] RGB, gate conf [49,56,56], ARC conf [13,56,56])."""
    exo_np = read_video(os.path.join(clip_dir, "exo.mp4"))
    h, w = exo_np[0].shape[:2]
    exo_pl = exo_pluecker_for(entry, h, w)
    if (h, w) != (EXO_H, EXO_W):
        exo_np = [cv2.resize(fr, (EXO_W, EXO_H), interpolation=cv2.INTER_AREA) for fr in exo_np]
    rays = ego_rays(entry, clip_dir=clip_dir, data_dir=data_dir)
    E_exo = np.asarray(entry["camera_extrinsics"])
    epl = exo_pl.permute(2, 0, 1)[None].to(device)

    frames, conf_gate, arc_maps = [], [], {}
    want = set(FRAME_OF_LATENT)
    for t in range(N_FRAMES):
        exo = torch.from_numpy(exo_np[t]).permute(2, 0, 1).float().div(255.0)[None, None].to(device)
        ego_pl = pluecker(rays, relative_w2c(np.asarray(entry["ego_extrinsics"][t]), E_exo)
                          ).permute(2, 0, 1)[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = f(exo, epl, ego_pl)
        frames.append((y.float().clamp(0, 1)[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        acc56 = acc28 = None
        for a in _last8_attention(f, cap):
            a56 = a.mean(0)                                   # gate: full grid, head mean
            acc56 = a56 if acc56 is None else acc56 + a56
            if t in want:
                a28 = pool_qk(a).mean(0)                      # ARC: pooled grid, head mean
                acc28 = a28 if acc28 is None else acc28 + a28
        conf_gate.append((acc56 / LAST_K).topk(TOPK, -1).values.sum(-1).view(QH, QH).cpu().numpy())
        if t in want:
            arc_maps[t] = (acc28 / LAST_K).cpu()
    maps = torch.stack([arc_maps[t] for t in FRAME_OF_LATENT])                    # [13,784,1372]
    if conf_quant8:
        maps = quantize_roundtrip(maps)
    P = maps / maps.sum(-1, keepdim=True).clamp_min(1e-12)
    conf = P.topk(TOPK, dim=-1).values.sum(-1).view(LAT_F, GE_H, GE_W)
    conf = TF.interpolate(conf.unsqueeze(1), size=(QH, QH), mode="bilinear",
                          align_corners=False).squeeze(1).clamp(0, 1)
    return np.stack(frames), np.stack(conf_gate), conf.numpy()


def gray_mask(frames, confs, tau):
    """Gate: pixels inside the image circle with conf < tau -> gray. The circle (pixels F ever
    painted) is kept; outside it the frame stays black, as the sensor would be.
    Returns (masked frames, circle pixel count, kept fraction)."""
    lum = frames.max(axis=3)
    inside = lum.max(axis=0) >= 8
    out = frames.copy()
    kept, tot = 0, max(int(inside.sum()) * frames.shape[0], 1)
    for t in range(frames.shape[0]):
        c = cv2.resize(confs[t], (frames.shape[2], frames.shape[1]), interpolation=cv2.INTER_NEAREST)
        out[t][(c < tau) & inside] = GRAY
        kept += int(((c >= tau) & inside).sum())
    return out, float(inside.sum()), kept / tot


def load_vae(vae_path, device="cuda"):
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(vae_path, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    vae.requires_grad_(False)
    mean = torch.tensor(vae.config.latents_mean, device=device).view(16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device).view(16, 1, 1, 1)
    return vae, mean, std


@torch.no_grad()
def encode_clip(vae, frames, mean, std, device):
    """[49,448,448,3] uint8 -> normalised Wan-VAE video-mode latent [16,13,56,56] fp16 (mode())."""
    x = torch.from_numpy(np.asarray(frames)).to(device).permute(3, 0, 1, 2)[None]   # [1,3,49,H,W]
    x = x.to(torch.bfloat16) / 127.5 - 1.0
    lat = vae.encode(x).latent_dist.mode().float()[0]
    return ((lat - mean) / std).to(torch.float16).cpu().numpy()

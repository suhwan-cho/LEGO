"""Adaptive Rendering Consistency (ARC), paper Sec. 3.4. Inference-time only, no weights.

During the first S1*n denoising steps the generator's clean-video estimate for the egocentric half
is pulled toward the synthesizer render E in proportion to a per-region weight
    m = clamp(W * conf^POW * 1[conf >= TAU], 0, 1)
and the remaining steps run unconstrained. In `x0` mode (the paper setting) this is a velocity
correction without re-noising:
    x0_hat = z - sigma_i * v
    v     <- v - (m / sigma_i) * (E - x0_hat)          (i.e. x0_hat <- (1-m) x0_hat + m E)
`eps` mode is the RePaint-style re-noising blend used as an ablation.

Per clip ARC reads E = <conditions>/render/<split>/<clip>.fpix.npy (the unmasked render latent)
and conf = <conditions>/conf/<split>/<clip>.conf.npy ([13,56,56], see tools/precompute.py).
Paper setting: mode x0, W 1.0, POW 2.0, TAU 0.0, S1 0.8 (`ArcConfig` defaults).
Implemented as a proxy around `pipe.scheduler` that intercepts `step()`.
"""
import os
from dataclasses import dataclass

import numpy as np
import torch

EGO_LW = 56            # ego latent columns (448 px / 8)
SIGMA_FLOOR = 0.05     # avoid dividing by ~0 at the last steps


@dataclass
class ArcConfig:
    w: float = 1.0        # weight scale
    pow: float = 2.0      # confidence exponent
    tau: float = 0.0      # confidence gate; 0 = weighting only
    s1: float = 0.8       # fraction of the steps ARC is active, from the first step
    mode: str = "x0"      # x0 (paper) | eps (ablation)

    def __str__(self):
        return f"mode={self.mode} W={self.w} POW={self.pow} TAU={self.tau} S1={self.s1}"


def load_signals(cond_root, split, clip):
    obs = np.load(os.path.join(cond_root, "render", split, f"{clip}.fpix.npy")).astype(np.float32)
    conf = np.load(os.path.join(cond_root, "conf", split, f"{clip}.conf.npy")).astype(np.float32)
    return torch.from_numpy(obs)[None], torch.from_numpy(conf)


class StepProxy:
    """Wraps pipe.scheduler; `step()` applies the ARC correction to the ego slice while armed."""

    def __init__(self, sched, cfg):
        object.__setattr__(self, "_sched", sched)
        object.__setattr__(self, "_cfg", cfg)
        object.__setattr__(self, "_clip", None)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_sched"), k)

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_sched"), k, v)

    def arm(self, clip, obs, conf):
        cfg = object.__getattribute__(self, "_cfg")
        m0 = (cfg.w * conf.pow(cfg.pow) * (conf >= cfg.tau)).clamp(0.0, 1.0)      # [13,56,56]
        for k, v in dict(_clip=clip, _obs=obs, _m0=m0, _i=0, _ew=None, _gen=None, _hits=0).items():
            object.__setattr__(self, k, v)
        print(f"[arc] {clip}: mean weight {float(m0.mean()):.4f}", flush=True)

    def disarm(self):
        object.__setattr__(self, "_clip", None)

    def step(self, noise_pred, t, latents, **kw):
        g = lambda k: object.__getattribute__(self, k)   # noqa: E731
        sched, cfg = g("_sched"), g("_cfg")
        if g("_clip") is None:
            return sched.step(noise_pred, t, latents, **kw)
        dev = latents.device
        if g("_ew") is None:                              # first step of this clip: signals to the GPU
            object.__setattr__(self, "_ew", g("_obs").to(dev))
            object.__setattr__(self, "_m", g("_m0").to(dev)[None, None])
            object.__setattr__(self, "_gen", torch.Generator(device=dev).manual_seed(20260907))
        i, n = g("_i"), len(sched.timesteps)
        ew, m = g("_ew"), g("_m")
        sig_i = float(sched.sigmas[i])
        apply = (i + 1) <= round(cfg.s1 * n)

        if apply and cfg.mode == "x0":
            sig_t = max(sig_i, SIGMA_FLOOR)
            np_ego = noise_pred[..., -EGO_LW:].float()
            x0h = latents[..., -EGO_LW:].float() - sig_t * np_ego         # clean estimate, ego half
            corr = (ew - x0h) * m                                            # weighted pull toward the render
            noise_pred = noise_pred.clone()
            noise_pred[..., -EGO_LW:] = (np_ego - corr / sig_t).to(noise_pred.dtype)
            object.__setattr__(self, "_hits", g("_hits") + 1)

        out = sched.step(noise_pred, t, latents, **kw)
        if apply and cfg.mode == "eps":                   # RePaint-style: re-noise E to this level and blend
            z = out[0] if isinstance(out, tuple) else out.prev_sample
            eps = torch.randn(ew.shape, generator=g("_gen"), device=dev, dtype=torch.float32)
            zk = (1.0 - sig_i) * ew + sig_i * eps
            z[..., -EGO_LW:] = (z[..., -EGO_LW:].float() + m * (zk - z[..., -EGO_LW:].float())).to(z.dtype)
            object.__setattr__(self, "_hits", g("_hits") + 1)
        object.__setattr__(self, "_i", i + 1)
        return out


def install(pipe, cfg):
    """Replace pipe.scheduler by the ARC proxy (once) and return it."""
    proxy = getattr(pipe, "_arc_proxy", None)
    if proxy is None:
        proxy = StepProxy(pipe.scheduler, cfg)
        object.__setattr__(pipe, "scheduler", proxy)
        object.__setattr__(pipe, "_arc_proxy", proxy)
        print(f"[arc] {cfg}", flush=True)
    return proxy

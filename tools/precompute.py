"""Build the LEGO conditions for a split with the frozen synthesizer.

For every clip of the split the synthesizer renders the 49 egocentric frames and exposes its
ego->exo attention; from that single pass three files are written (core/synthesizer/conditions.py):

  <out>/grayconf/<split>/<clip>.fpix.npy   [16,13,56,56] fp16  conditioning latent (gated render)
  <out>/render/<split>/<clip>.fpix.npy     [16,13,56,56] fp16  unmasked render latent (ARC target)
  <out>/conf/<split>/<clip>.conf.npy       [13,56,56]    fp16  ARC confidence

Splits: seen | unseen (Ego-Exo4D) | egohumans | egobody | nymeria (core/datasets.py).
The ego camera model is picked from the meta entry, so the same command serves every set.

    python tools/precompute.py --split unseen                        # 100 clips, one GPU
    for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python tools/precompute.py --split seen \
        --shard $i --num_shards 4 & done; wait                 # or: GPUS=0,1,2,3 bash scripts/precompute.sh seen

The ARC confidence of the Ego-Exo4D splits goes through the 8-bit round-trip of the paper run by
default (--arc_conf_quant8 auto, docs/CONDITION.md); every other split uses the exact confidence.

--split_dir reads the clips from another directory with the same layout (meta_with_uid.json +
videos/<clip>/), e.g. the two bundled clips, which belong to the unseen split:
    python tools/precompute.py --split unseen --split_dir example/egoexo4d --out results/example_conditions
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root, for `core`

import argparse
import json
import os

import cv2
import numpy as np
import torch

from core import weights
from core.datasets import ROOT, SPLITS, dataset_of, load_meta, split_dir
from core.synthesizer.conditions import (DEFAULT_TAU, GRAY, VAE_PATH, encode_clip, gray_mask, load_f,
                                         load_vae, render_and_conf)

cv2.setNumThreads(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(SPLITS), required=True)
    ap.add_argument("--split_dir", default="",
                    help="read meta_with_uid.json and videos/ from this directory instead of the split's own "
                         "(the outputs are still filed under --split)")
    ap.add_argument("--f_ckpt", default=str(weights.SYNTHESIZER),
                    help="synthesizer checkpoint (downloaded if the default is missing)")
    ap.add_argument("--vae_path", default=VAE_PATH,
                    help="Wan2.1-I2V-14B-480P-Diffusers directory; only vae/ is used (downloaded if the default is missing)")
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU, help="confidence gate threshold (paper: 0.30)")
    ap.add_argument("--arc_conf_quant8", choices=["auto", "on", "off"], default="auto",
                    help="pass the pooled attention maps through the 8-bit round-trip the paper's Ego-Exo4D "
                         "conditions went through (raises the ARC confidence by ~0.04; docs/CONDITION.md). "
                         "auto: on for the Ego-Exo4D splits (seen, unseen), off for every other split")
    ap.add_argument("--out", default=f"{ROOT}/data/conditions")
    ap.add_argument("--data_dir", default=f"{ROOT}/data/egoexo4d",
                    help="raw Ego-Exo4D download (Aria calibration fallback when a clip has no copy)")
    ap.add_argument("--only", default="", help="comma-separated clip names (default: the whole split)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--save_mp4", action="store_true", help="also write the gated render as mp4 (preview)")
    a = ap.parse_args()
    quant8 = a.arc_conf_quant8 == "on" or (a.arc_conf_quant8 == "auto" and dataset_of(a.split) == "egoexo4d")
    device = "cuda"

    a.f_ckpt = weights.ensure_synthesizer(a.f_ckpt)
    a.vae_path = weights.ensure_wan(a.vae_path, parts=["vae"])
    f, cap, ck = load_f(a.f_ckpt, device)
    vae, mean, std = load_vae(a.vae_path, device)
    print(f"[precompute] synthesizer {a.f_ckpt} (step {ck.get('step')}), tau={a.tau}, "
          f"ARC confidence 8-bit round-trip {'on' if quant8 else 'off'}", flush=True)

    sdir = Path(a.split_dir).resolve() if a.split_dir else split_dir(a.split)
    dirs = {k: os.path.join(a.out, k, a.split) for k in ("grayconf", "render", "conf")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    if a.split_dir:
        meta = json.load(open(sdir / "meta_with_uid.json"))
        meta = [(k, meta[k]) for k in sorted(meta)]
    else:
        meta = list(load_meta(a.split).items())
    if a.only:
        want = {x for x in a.only.split(",") if x}
        meta = [(c, e) for c, e in meta if c in want]
    todo = [(c, e) for i, (c, e) in enumerate(meta) if i % a.num_shards == a.shard]
    if a.shard == 0:
        json.dump({"f_ckpt": a.f_ckpt, "f_step": int(ck.get("step", -1)), "tau": a.tau, "gray": GRAY,
                   "gate_conf": "last 8 blocks, head mean, ego->exo softmax over exo keys, top-16 mass, 56x56",
                   "arc_conf": "same attention 2x2-pooled to 28x28 / 28x49, "
                               + ("8-bit round-trip, " if quant8 else "")
                               + "re-normalised, top-16 mass, bilinear -> 56x56",
                   "arc_conf_quant8": quant8},
                  open(os.path.join(a.out, f"spec_{a.split}.json"), "w"), indent=1)
    print(f"[{a.split} shard {a.shard}/{a.num_shards}] {len(todo)} clips -> {a.out}", flush=True)

    keeps, n_ok = [], 0
    for clip, entry in todo:
        outs = {k: os.path.join(d, f"{clip}.{'conf' if k == 'conf' else 'fpix'}.npy") for k, d in dirs.items()}
        if all(os.path.exists(p) for p in outs.values()) and not a.overwrite:
            continue
        try:
            cdir = str(sdir / "videos" / clip)
            frames, cgate, carc = render_and_conf(f, cap, cdir, entry, device, data_dir=a.data_dir,
                                                  conf_quant8=quant8)
            masked, _, keep = gray_mask(frames, cgate, a.tau)
            keeps.append(keep)
            for key, arr in (("grayconf", encode_clip(vae, masked, mean, std, device)),
                             ("render", encode_clip(vae, frames, mean, std, device)),
                             ("conf", carc.astype(np.float16))):
                np.save(outs[key] + ".tmp.npy", arr)
                os.replace(outs[key] + ".tmp.npy", outs[key])
            if a.save_mp4:
                vw = cv2.VideoWriter(os.path.join(dirs["grayconf"], f"{clip}.fpix.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 30, (masked.shape[2], masked.shape[1]))
                for fr in masked:
                    vw.write(fr[..., ::-1])
                vw.release()
            n_ok += 1
            if n_ok % 25 == 0:
                print(f"[{a.split} s{a.shard}] {n_ok}/{len(todo)}  kept {100*np.mean(keeps):.1f}%", flush=True)
        except Exception as ex:
            print(f"[FAIL] {clip}: {type(ex).__name__}: {ex}", flush=True)
    print(f"[{a.split} s{a.shard}] done {n_ok}  kept {100*np.mean(keeps) if keeps else 0:.1f}% of the image circle",
          flush=True)


if __name__ == "__main__":
    main()

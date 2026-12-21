"""Object-criteria record extraction: SAM2 segment-and-track + DINOv3 crop embeddings.

For every clip, objects are segmented on frame 0 of the ground-truth and of the generated ego
video (SAM2 automatic mask generator), tracked through all frames (SAM2 video predictor), and
every same-frame (GT object, generated object) pair is written as one 16-field record. The
matching threshold and the metric definitions are applied later (object_aggregate.py), so a
re-scoring under a different protocol needs no GPU.

SAM2 tracks are cached on disk per (segmentation variant, video) under checkpoints/eval/sam2_cache,
so re-runs cost no SAM2 time.

Record fields (16):
  0 simB_cls 1 simB_patch 2 simL_pre 3 simL_post 4 simL_cls 5 assign_cos (1:1 Hungarian, -1 if unassigned)
  6 loc_bbox 7 loc_contour 8 bbox_iou 9 cont_shape 10 cont_img 11 regBF 12 regMaskIoU
  13 gtTrack 14 genTrack 15 clipIdx

    python -m core.eval.object_extract --datasets lego__unseen:unseen:results/lego/unseen \
        --shard 0 --num_shards 4 --out results/eval/object_records
A dataset spec is "<name>:<split>:<generated dir>"; the GT comes from the split's meta.
"""
import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from core.datasets import ROOT, load_meta, localize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # repository root, for eval.py
cv2.setNumThreads(0)
import eval as E  # noqa: E402  (the shared model builders and crop helpers live in eval.py)

CACHE = os.path.join(ROOT, "checkpoints", "eval", "sam2_cache")

# segmentation variants: (points_per_side, min seed bbox px, min_mask_region_area). The protocol
# uses vD_big; the others were swept during calibration (docs/EVAL_PROTOCOL.md Sec. 5).
VARIANTS = {
    "vA_base":  (32, 8, 0),
    "vB_16":    (32, 16, 500),
    "vC_mid":   (32, 24, 1000),
    "vD_big":   (32, 32, 2000),
    "vE_c16":   (16, 24, 1000),
    "vF_huge":  (32, 40, 4000),
    "vG_p64":   (64, 24, 1000),
    "vH_b56":   (32, 56, 8000),
    "vI_b72":   (32, 72, 16000),
    "vJ_p16big": (16, 40, 4000),
    "vK_p64big": (64, 40, 4000),
}


def vkey(v):
    pps, mb, mm = VARIANTS[v]
    return f"{v}_p{pps}b{mb}m{mm}"


def cache_path(v, video_path):
    h = hashlib.md5(os.path.abspath(video_path).encode()).hexdigest()[:12]
    d = os.path.join(CACHE, vkey(v))
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{h}.npz")


def load_tracks(p):
    if not os.path.exists(p):
        return None
    try:
        z = np.load(p)
        H, W = int(z["shape"][0]), int(z["shape"][1])
        tr = {}
        for name in z.files:
            if not name.endswith("_idx"):
                continue
            oid = int(name[:-4])
            packed = z[f"{oid}_msk"]
            for row, fi in enumerate(z[name]):
                tr.setdefault(oid, {})[int(fi)] = (
                    np.unpackbits(packed[row])[:H * W].reshape(H, W).astype(bool))
        return tr
    except Exception:
        return None


def save_tracks(p, tracks, shape):
    try:
        d = {"shape": np.asarray(shape, np.int32)}
        for oid, fm in tracks.items():
            idxs = sorted(fm)
            d[f"{oid}_idx"] = np.asarray(idxs, np.int32)
            d[f"{oid}_msk"] = np.stack([np.packbits(fm[i].ravel()) for i in idxs])
        np.savez_compressed(p + ".tmp.npz", **d)
        os.replace(p + ".tmp.npz", p)
    except Exception as e:
        print(f"[cache] save failed {e}", flush=True)


def segment_track(models, amg, frames, min_bbox, cpath):
    hit = load_tracks(cpath)
    if hit is not None:
        return hit
    seeds = [m["segmentation"] for m in amg.generate(frames[0])
             if m["bbox"][2] >= min_bbox and m["bbox"][3] >= min_bbox]
    tracks = {}
    if seeds:
        vp = models["vp"]
        with tempfile.TemporaryDirectory() as td:
            for i, fr in enumerate(frames):
                cv2.imwrite(f"{td}/{i:05d}.jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            st = vp.init_state(video_path=td)
            for oid, m in enumerate(seeds):
                vp.add_new_mask(st, 0, oid, m)
            for fidx, oids, logits in vp.propagate_in_video(st):
                for k, oid in enumerate(oids):
                    mk = (logits[k] > 0).squeeze(0).cpu().numpy()
                    if mk.sum() >= 64:
                        tracks.setdefault(int(oid), {})[int(fidx)] = mk
            vp.reset_state(st)
    save_tracks(cpath, tracks, frames[0].shape[:2])
    return tracks


def cmid(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    p = max(cs, key=cv2.contourArea).mean(axis=0)[0]
    return float(p[0]), float(p[1])


def records(models, device, gen, gt, amg, min_bbox, v, gen_p, gt_p, ci):
    from scipy.optimize import linear_sum_assignment
    t_gt = segment_track(models, amg, gt, min_bbox, cache_path(v, gt_p))
    t_gn = segment_track(models, amg, gen, min_bbox, cache_path(v, gen_p))
    out = []
    for fi in range(len(gt)):
        gi = [o for o, fm in t_gt.items() if fi in fm]
        gj = [o for o, fm in t_gn.items() if fi in fm]
        if not gi or not gj:
            continue
        Mg = [t_gt[o][fi] for o in gi]
        Mm = [t_gn[o][fi] for o in gj]
        fg = E._embed_crops(models, device, gt[fi], Mg)
        fm = E._embed_crops(models, device, gen[fi], Mm)
        if fg[0] is None or fm[0] is None:
            continue
        kg, km = fg[5], fm[5]
        S = {}
        S["Bc"] = (fg[0] @ fm[0].T).float().cpu().numpy()
        S["Bp"] = (fg[1] @ fm[1].T).float().cpu().numpy()
        for nm, ia in (("Lpre", 2), ("Lpost", 3), ("Lcls", 4)):
            S[nm] = ((fg[ia] @ fm[ia].T).float().cpu().numpy()
                     if fg[ia] is not None and fm[ia] is not None else np.full_like(S["Bp"], -1.0))
        asg = np.zeros_like(S["Bp"], bool)
        if S["Bp"].size:
            ri, cidx = linear_sum_assignment(-S["Bp"])
            asg[ri, cidx] = True
        for a, ka in enumerate(kg):
            A = Mg[ka]; xa, ya, wa, ha = E._bbox_of(A)
            ca = (xa + wa / 2.0, ya + ha / 2.0); cma = cmid(A)
            for b, kb in enumerate(km):
                B = Mm[kb]; xb, yb, wb, hb = E._bbox_of(B)
                cb = (xb + wb / 2.0, yb + hb / 2.0); cmb = cmid(B)
                loc = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))
                locc = float(np.hypot(cma[0] - cmb[0], cma[1] - cmb[1])) if cma and cmb else -1.0
                ix1, iy1 = max(xa, xb), max(ya, yb)
                ix2, iy2 = min(xa + wa, xb + wb), min(ya + ha, yb + hb)
                it = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                iou = float(it / (wa * ha + wb * hb - it + 1e-9))
                cg = A[ya:ya + ha, xa:xa + wa]; cm_ = B[yb:yb + hb, xb:xb + wb]
                rm = cv2.resize(cm_.astype(np.uint8), (wa, ha), interpolation=cv2.INTER_NEAREST) > 0
                si = int(np.logical_and(cg, rm).sum())
                cshape = float(si / (int(cg.sum()) + int(rm.sum()) - si + 1e-9))
                mi = int(np.logical_and(A[iy1:iy2, ix1:ix2], B[iy1:iy2, ix1:ix2]).sum()) if it else 0
                cimg = float(mi / (int(A.sum()) + int(B.sum()) - mi + 1e-9))
                W, H = max(wa, wb) + 12, max(ha, hb) + 12
                wA = E._cwin(A, int(ca[0]), int(ca[1]), W, H)
                wB = E._cwin(B, int(cb[0]), int(cb[1]), W, H)
                rbf = E._bnd_f(wA, wB)
                ri_ = int(np.logical_and(wA, wB).sum())
                rmi = float(ri_ / (int(wA.sum()) + int(wB.sum()) - ri_ + 1e-9))
                out.append((S["Bc"][a, b], S["Bp"][a, b], S["Lpre"][a, b], S["Lpost"][a, b],
                            S["Lcls"][a, b], float(S["Bp"][a, b]) if asg[a, b] else -1.0,
                            loc, locc, iou, cshape, cimg, rbf, rmi,
                            float(gi[ka]), float(gj[kb]), float(ci)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="vD_big")
    ap.add_argument("--datasets", required=True, help="comma-separated '<name>:<split>:<gen_dir>' specs")
    ap.add_argument("--clips", type=int, default=9999, help="only the first N clips of each split")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--out", default=f"{ROOT}/results/eval/object_records")
    a = ap.parse_args()
    specs = {}
    for spec in a.datasets.split(","):
        nm, sp, gd = spec.split(":", 2)
        specs[nm] = (sp, gd)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda:0"
    models = E._build_object_models(device)
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_hf
    sam = build_sam2_hf("facebook/sam2-hiera-large", device=device)

    for v in a.variants.split(","):
        pps, min_bbox, mmra = VARIANTS[v]
        amg = SAM2AutomaticMaskGenerator(sam, points_per_side=pps, min_mask_region_area=mmra)
        for ds, (split, gdir) in specs.items():
            outp = os.path.join(a.out, f"{ds}.{v}.s{a.shard}.npy")
            if os.path.exists(outp):
                print(f"[skip] {outp}", flush=True)
                continue
            meta_j = load_meta(split)
            jobs = [(i, c) for i, c in enumerate(list(meta_j)[:a.clips]) if i % a.num_shards == a.shard]
            rows = []
            for n, (ci, clip) in enumerate(jobs):
                gp = os.path.join(gdir, f"{clip}.mp4")
                gtp = localize(meta_j[clip], split, clip)["ego_video_path"]
                if not os.path.exists(gp):
                    print(f"[{ds}/{v}] {clip} no generated video - skipped", flush=True)
                    continue
                gen = E.ego_crop(E.read_video(gp)); gt = E.read_video(gtp)
                if gen is None or gt is None:
                    continue
                t = min(len(gen), len(gt))
                with torch.no_grad():
                    rows += records(models, device, gen[:t], gt[:t], amg, min_bbox, v, gp, gtp, ci)
                print(f"[{ds}/{v} s{a.shard}] {n+1}/{len(jobs)} rows={len(rows)}", flush=True)
            np.save(outp, np.asarray(rows, dtype=np.float32))
            print(f"[{ds}/{v} s{a.shard}] saved {len(rows)}", flush=True)


if __name__ == "__main__":
    main()

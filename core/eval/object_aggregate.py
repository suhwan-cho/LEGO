"""Object criteria (Location Error / IoU / Contour) from the extracted records.

Records (core/eval/object_extract.py) hold every candidate (GT object, generated object) pair of
every frame with 16 fields; this module applies the protocol (docs/EVAL_PROTOCOL.md Sec. 3):
  segmentation : SAM2 "vD_big" (points_per_side 32, seed bbox >= 32 px, min_mask_region_area 2000)
  matching     : DINOv3 ViT-L pre-LN patch-mean cosine (field 2), per frame, all pairs with
                 cos >= 0.90 (paper eq. 8)
  LocErr       : bbox-centre L2 (field 6, eq. 9);   IoU: bbox IoU (field 8, eq. 10)
  Contour      : crop-aligned mask IoU (field 9, eq. 11)
  aggregation  : mean within a clip, then mean over clips
Calibration: the released EgoX weights reproduce the paper's unseen row (146.5 / 0.091 vs 149.9 /
0.092 for LocErr / IoU). Changing tau, feature or definition needs no re-extraction.

    python -m core.eval.object_aggregate --name lego__unseen [--records_dir results/eval/object_records]
"""
import argparse
import glob
import os

import numpy as np

from core.datasets import ROOT

PROTOCOL = dict(variant="vD_big", sim_field=2, tau=0.90, mode="all",
                loc_field=6, iou_field=8, cont_field=9, agg="perclip")
RECORDS_DIR = f"{ROOT}/results/eval/object_records"


def aggregate(name, records_dir=RECORDS_DIR, variant=None):
    """-> dict(LocErr, IoU, Contour, n_pairs, n_clips) or None when there are no usable records."""
    fs = sorted(glob.glob(f"{records_dir}/{name}.{variant or PROTOCOL['variant']}.s*.npy"))
    if not fs:
        return None
    # shards with zero records are saved as 1-D (0,) arrays; keep only non-empty 2-D ones
    arrs = [a for a in (np.load(f) for f in fs) if a.ndim == 2 and len(a)]
    if not arrs:
        return None
    A = np.concatenate(arrs).astype(np.float64)
    sel = A[A[:, PROTOCOL["sim_field"]] >= PROTOCOL["tau"]]
    if len(sel) < 30:
        return None
    cols = np.stack([sel[:, PROTOCOL["loc_field"]], sel[:, PROTOCOL["iou_field"]], sel[:, PROTOCOL["cont_field"]]], 1)
    ci = sel[:, 15].astype(np.int64)
    o = np.argsort(ci, kind="stable")
    _, st, cn = np.unique(ci[o], return_index=True, return_counts=True)
    per = np.add.reduceat(cols[o], st, axis=0) / cn[:, None]
    m = per.mean(0)
    return dict(LocErr=float(m[0]), IoU=float(m[1]), Contour=float(m[2]),
                n_pairs=int(len(sel)), n_clips=int(len(st)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="record set name, e.g. lego__unseen")
    ap.add_argument("--records_dir", default=RECORDS_DIR)
    args = ap.parse_args()
    m = aggregate(args.name, args.records_dir)
    if m is None:
        print(f"{args.name}: no or insufficient records in {args.records_dir}")
        return
    print(f"{args.name:34s} LocErr {m['LocErr']:7.2f}  IoU {m['IoU']:.3f}  Contour {m['Contour']:.3f}"
          f"  (pairs {m['n_pairs']}, clips {m['n_clips']})")


if __name__ == "__main__":
    main()

"""
eval.py - LEGO evaluation on the Ego-Exo4D benchmark of EgoX (arXiv:2512.08269) and the transfer sets.

Scores generated videos with the criteria reported in the LEGO paper (docs/EVAL_PROTOCOL.md):
  Image  : PSNR / SSIM / LPIPS / CLIP-I        - generated ego frames vs. ground-truth ego frames
  Video  : FVD (I3D) on the ego view; VBench Temporal Flickering / Motion Smoothness / Dynamic
           Degree on the ego view (Table 1) and on the full [exo | ego] canvas (EgoX protocol)
  Object : Location Error / IoU / Contour       - SAM2 segments and tracks objects in both videos,
           DINOv3 crop embeddings, every same-frame pair with cosine >= 0.9 is a correspondence,
           then bbox-centre L2, bbox IoU and crop-aligned mask IoU

Sets (core/datasets.py): egoexo4d = seen (388 clips of training takes) + unseen (100 clips of
novel takes); egohumans, egobody, nymeria = 200-clip transfer sets scored with the same code.
The result table prints the paper's LEGO row next to the re-run.

One command per dataset (conditions -> generation of the missing clips -> scores -> table):
    bash scripts/eval.sh --dataset egoexo4d          # = python eval.py run --dataset egoexo4d --gpus ...
Individual steps:
    python eval.py infer-meta --set unseen                                   # meta for infer.py
    python eval.py eval --set unseen --gen_dir results/lego/unseen --gpus 0,1 # score a directory
    python eval.py table --dir results/lego --sets seen,unseen               # combine into one table

Each metric group degrades gracefully (n/a) if its dependency is missing:
  pip install lpips scikit-image cd-fvd            # image + FVD
  pip install sam2 && huggingface-cli login        # object (SAM2 + DINOv3; DINOv3 is gated)
  pip install --no-deps vbench==0.1.5             # video (VBench dims)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from core import weights
from core.datasets import DATASETS, EVAL_SPLITS, ROOT, load_meta, localize, split_dir

REPO = ROOT                                   # where checkpoints/, dataset/, data/ and results/ live
CODE = Path(__file__).resolve().parent         # where the code lives; subprocesses run from here
EVAL_WEIGHTS = REPO / "checkpoints" / "eval"          # evaluation model weights and caches (gitignored)
os.environ.setdefault("VBENCH_CACHE_DIR", str(EVAL_WEIGHTS / "vbench"))  # before any vbench import
EGO_W = 448                      # the ego view is 448x448; generated mp4s are the 1232-wide (exo|ego) canvas
DYNDEG_FIXED_THRES = 2.0         # legacy-VBench fixed RAFT threshold (no resolution scaling), see docs
# VBench runs in a subprocess; LEGO_VBENCH_PYTHON can point at another interpreter that has it installed
VBENCH_PY = os.environ.get("LEGO_VBENCH_PYTHON", sys.executable)


COLS = ["PSNR", "SSIM", "LPIPS", "CLIP-I", "FVD", "TempFlick", "MotionSmooth", "DynDeg",
        "LocErr", "IoU", "Contour", "TempFlick_canvas", "MotionSmooth_canvas", "DynDeg_canvas"]
ARROWS = {"PSNR": "^", "SSIM": "^", "LPIPS": "v", "CLIP-I": "^", "FVD": "v", "TempFlick": "^",
          "MotionSmooth": "^", "DynDeg": "^", "LocErr": "v", "IoU": "^", "Contour": "^",
          "TempFlick_canvas": "^", "MotionSmooth_canvas": "^", "DynDeg_canvas": "^"}


def _row(*values):
    return dict(zip(COLS, values))


# The LEGO rows of the paper, printed next to a re-run:
#   PSNR .. DynDeg        Table 1 (every criterion on the egocentric view)
#   LocErr / IoU / Contour  the object-level table of the appendix (Ego-Exo4D only)
#   *_canvas              the EgoX-protocol table of the appendix (TF / MS / DD on the full canvas)
PAPER = {
    "seen":      _row(20.28, 0.689, 0.310, 0.925, 155.56, 0.976, 0.989, 0.992, 107.69, 0.279, 0.674, 0.989, 0.994, 0.987),
    "unseen":    _row(15.91, 0.505, 0.504, 0.897, 404.77, 0.977, 0.991, 1.000, 143.25, 0.097, 0.609, 0.990, 0.995, 1.000),
    "egohumans": _row(15.52, 0.530, 0.545, 0.819, 332.41, 0.968, 0.985, 1.000, None, None, None, 0.985, 0.992, 1.000),
    "nymeria":   _row(15.23, 0.534, 0.561, 0.821, 210.27, 0.977, 0.992, 1.000, None, None, None, 0.988, 0.994, 1.000),
}
PAPER_LABEL, OURS_LABEL = "LEGO (paper)", "LEGO (this run)"
VBENCH_VIEWS = {"ego": "", "canvas": "_canvas"}      # view -> column suffix


def log(m): print(f"[eval] {m}", flush=True)


def read_video(path, n_frames=49):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if frames else None     # [T,H,W,3] uint8


def ego_crop(frames):
    """Generated mp4s are the full (exo|ego) canvas; the ego view is the rightmost 448 columns."""
    if frames is not None and frames.shape[2] > EGO_W:
        frames = frames[:, :, -EGO_W:]
    return frames


# --------------------------------------------------------------------------- #
# object criteria: models and crop helpers (used by core/eval/object_extract.py) #
# --------------------------------------------------------------------------- #
def _build_object_models(device):
    from sam2.build_sam import build_sam2_video_predictor_hf
    from transformers import AutoImageProcessor, AutoModel
    vp = build_sam2_video_predictor_hf("facebook/sam2-hiera-large", device=device)
    enc_name = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    try:
        proc = AutoImageProcessor.from_pretrained(enc_name)
        enc = AutoModel.from_pretrained(enc_name).to(device).eval()
    except Exception as e:
        # no fallback by design: the object criteria must use DINOv3 as the paper does
        raise RuntimeError(
            f"DINOv3 ({enc_name}) could not be loaded: {e}\n"
            f"  GATED model: request access at https://huggingface.co/{enc_name}\n"
            f"  then `huggingface-cli login` (or run with --metrics image,video).") from e
    # The protocol's matching feature: DINOv3 ViT-L, patch-token mean BEFORE the final LayerNorm.
    # At the paper's tau = 0.9 this reproduces the paper's unseen row (LocErr 146.5 vs 149.9);
    # post-LN features top out near 0.9 and cannot produce the paper's match-set size.
    enc_l_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    try:
        proc_l = AutoImageProcessor.from_pretrained(enc_l_name, use_fast=True)
        enc_l = AutoModel.from_pretrained(enc_l_name).to(device).eval()
    except Exception as e:
        log(f"WARNING: {enc_l_name} unavailable ({type(e).__name__}) - object criteria will be n/a")
        proc_l = enc_l = None
    return {"vp": vp, "proc": proc, "enc": enc, "proc_l": proc_l, "enc_l": enc_l}


def _bbox_of(mask):
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def _embed_crops(models, device, frame, masks):
    """DINOv3 embeddings of every object crop (bbox, no masking) in ONE frame, L2-normalised.
    Returns (ViT-B CLS, ViT-B patch-mean, ViT-L pre-LN patch-mean, ViT-L post-LN patch-mean,
    ViT-L CLS, kept indices); crops with a side below 8 px are dropped."""
    import torch
    crops, keep = [], []
    for k, m in enumerate(masks):
        x, y, w, h = _bbox_of(m)
        if w >= 8 and h >= 8:
            crops.append(frame[y:y+h, x:x+w]); keep.append(k)
    if not crops:
        return None, None, None, None, None, []
    with torch.no_grad():
        px = models["proc"](images=crops, return_tensors="pt").pixel_values.to(device)
        hs = models["enc"](pixel_values=px).last_hidden_state
        f_cls = hs[:, 0]
        f_mean = hs[:, 5:].mean(1)         # patch tokens (skip CLS + 4 register tokens)
        f_lpre = f_lpm = f_lcls = None
        if models.get("enc_l") is not None:
            pxl = models["proc_l"](images=crops, return_tensors="pt").pixel_values.to(device)
            out_l = models["enc_l"](pixel_values=pxl, output_hidden_states=True)
            pre = out_l.hidden_states[-1]          # before the final LayerNorm
            post = out_l.last_hidden_state
            f_lpre = torch.nn.functional.normalize(pre[:, 5:].mean(1), dim=-1)
            f_lpm = torch.nn.functional.normalize(post[:, 5:].mean(1), dim=-1)
            f_lcls = torch.nn.functional.normalize(post[:, 0], dim=-1)
        return (torch.nn.functional.normalize(f_cls, dim=-1),
                torch.nn.functional.normalize(f_mean, dim=-1), f_lpre, f_lpm, f_lcls, keep)


def _bnd_f(a, b, tol=6):
    """DAVIS boundary F-measure between two bool masks (tol = ceil(0.008 * diagonal) at 448 px)."""
    import cv2
    k3 = np.ones((3, 3), np.uint8)
    ba = a & (cv2.erode(a.astype(np.uint8), k3) == 0)
    bb = b & (cv2.erode(b.astype(np.uint8), k3) == 0)
    na, nb = int(ba.sum()), int(bb.sum())
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    da = cv2.dilate(ba.astype(np.uint8), kd) > 0
    db = cv2.dilate(bb.astype(np.uint8), kd) > 0
    P = float((bb & da).sum()) / nb
    R = float((ba & db).sum()) / na
    return 0.0 if P + R == 0 else 2 * P * R / (P + R)


def _cwin(m, cx, cy, W, H):
    """Crop a (H, W) window centred at (cx, cy), zero-padded at the borders."""
    out = np.zeros((H, W), bool)
    x1, y1 = cx - W // 2, cy - H // 2
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(m.shape[1], x1 + W), min(m.shape[0], y1 + H)
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = m[sy1:sy2, sx1:sx2]
    return out


# --------------------------------------------------------------------------- #
# image criteria: one worker process per GPU                                   #
# --------------------------------------------------------------------------- #
def _clip_metrics_worker(payload):
    gpu, jobs = payload["gpu"], payload["jobs"]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)   # isolate: stray .cuda() calls stay on this GPU
    import torch
    device = "cuda:0"
    out = {"psnr": [], "ssim": [], "lpips": [], "clipi": [], "clips": 0}
    from skimage.metrics import peak_signal_noise_ratio as sk_psnr
    from skimage.metrics import structural_similarity as sk_ssim
    import lpips
    from transformers import CLIPModel, CLIPImageProcessor
    lpips_model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device).eval()
    clip_proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")

    for k, (gidx, clip, gt_path, gen_path) in enumerate(jobs):
        gen, gt = ego_crop(read_video(gen_path)), read_video(gt_path)
        if gen is None or gt is None:
            continue
        t = min(len(gen), len(gt)); gen, gt = gen[:t], gt[:t]
        with torch.no_grad():
            # PSNR / SSIM on the luminance channel: with the released EgoX weights this reproduces
            # the paper's SSIM to three decimals, RGB reads ~0.02 lower (docs/EVAL_PROTOCOL.md)
            def _lum(x): return 0.299*x[..., 0].astype(np.float64) + 0.587*x[..., 1] + 0.114*x[..., 2]
            gen_y = [_lum(p) for p in gen]; gt_y = [_lum(g) for g in gt]
            out["psnr"].append(np.mean([sk_psnr(g, p, data_range=255) for g, p in zip(gt_y, gen_y)]))
            out["ssim"].append(np.mean([sk_ssim(g, p, data_range=255,
                                                gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
                                        for g, p in zip(gt_y, gen_y)]))
            a = torch.from_numpy(gen).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
            b = torch.from_numpy(gt).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
            out["lpips"].append(torch.cat([lpips_model(a[i:i+16], b[i:i+16]).flatten()
                                           for i in range(0, len(a), 16)]).mean().item())

            def _emb(fr):
                feats = []
                for i in range(0, len(fr), 16):
                    px = clip_proc(images=list(fr[i:i+16]), return_tensors="pt").pixel_values.to(device)
                    feats.append(torch.nn.functional.normalize(clip_model.get_image_features(pixel_values=px), dim=-1))
                return torch.cat(feats)
            out["clipi"].append((_emb(gen) * _emb(gt)).sum(-1).mean().item())
        out["clips"] += 1
        if (k + 1) % 5 == 0 or k + 1 == len(jobs):
            print(f"[eval][gpu{gpu}] {k+1}/{len(jobs)} clips done", flush=True)
    return out


# --------------------------------------------------------------------------- #
# video criteria: FVD (cd-fvd) and VBench (subprocess per GPU)                 #
# --------------------------------------------------------------------------- #
def _prep_vbench_dir(jobs, entries, out_dir, view):
    """Videos of one VBench shard.

    view "ego"    : the generated egocentric view only (rightmost 448 columns, re-encoded). This is
                    the convention of the paper's Table 1: the exocentric half of the canvas is the
                    observed input, not a generation.
    view "canvas" : the full 1232x448 [exo | ego] canvas, the EgoX protocol (it reproduces the
                    TFlick / MSmooth values reported by EgoX). Ego-only outputs are composed with
                    the input exo."""
    import cv2, imageio
    n = 0
    for gidx, clip, _gt, gen_path in jobs:
        dst = Path(out_dir) / f"{clip}.mp4"
        gen = read_video(gen_path)
        if gen is None:
            continue
        if view == "ego":
            imageio.mimsave(dst, list(gen[:, :, -EGO_W:]), fps=30)
        elif gen.shape[2] > EGO_W:
            os.symlink(os.path.abspath(gen_path), dst)
        else:
            exo_p = entries[clip].get("exo_video_path")
            exo = read_video(exo_p) if exo_p and os.path.exists(exo_p) else None
            if exo is None:
                continue
            H = gen.shape[1]
            if exo.shape[1] != H or exo.shape[2] != 784:
                exo = np.stack([cv2.resize(f, (784, H), interpolation=cv2.INTER_AREA) for f in exo])
            t = min(len(exo), len(gen))
            imageio.mimsave(dst, list(np.concatenate([exo[:t], gen[:t]], axis=2)), fps=30)
        n += 1
    return n


def cmd_vbench_shard(args):
    """Internal: one VBench shard (runs in its own process so the torch.load patch stays local)."""
    import torch
    dims = ["temporal_flickering", "motion_smoothness", "dynamic_degree"]
    import vbench as vbench_pkg
    from vbench import VBench
    import vbench.dynamic_degree as _dd
    _orig_sp = _dd.DynamicDegree.set_params

    def _fixed_sp(self, frame, count):     # legacy fixed RAFT threshold instead of resolution scaling
        _orig_sp(self, frame, count)
        self.params["thres"] = float(DYNDEG_FIXED_THRES)
    _dd.DynamicDegree.set_params = _fixed_sp
    orig_load = torch.load
    torch.load = lambda *a, **kw: orig_load(*a, **{**kw, "weights_only": False})
    with tempfile.TemporaryDirectory() as tmp:
        outd = Path(tmp) / "out"; outd.mkdir()
        vb = VBench(torch.device("cuda:0"),
                    str(Path(vbench_pkg.__file__).parent / "VBench_full_info.json"), str(outd))
        vb.evaluate(videos_path=args.videos_dir, name="lego", dimension_list=dims, mode="custom_input")
        res = json.load(open(outd / "lego_eval_results.json"))
        json.dump({d: float(res[d][0]) for d in dims if d in res}, open(args.out_json, "w"))
    torch.load = orig_load


def _run_vbench(jobs, entries, gpus, view):
    """VBench on the given view ("ego" | "canvas") via one subprocess per GPU. Returns {dim: value}."""
    if subprocess.run([VBENCH_PY, "-c", "import vbench"], capture_output=True).returncode != 0:
        log(f"VBench skipped: `import vbench` fails under {VBENCH_PY} (pip install --no-deps vbench==0.1.5)"); return {}
    dims = ["temporal_flickering", "motion_smoothness", "dynamic_degree"]
    with tempfile.TemporaryDirectory() as tmp:
        shards = [jobs[i::len(gpus)] for i in range(len(gpus))]
        procs, outs, ns = [], [], []
        for g, sh in zip(gpus, shards):
            if not sh:
                continue
            vd = Path(tmp) / f"v{g}"; vd.mkdir()
            n = _prep_vbench_dir(sh, entries, vd, view)
            if n == 0:
                continue
            oj = Path(tmp) / f"res_{g}.json"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g),
                   "VBENCH_CACHE_DIR": os.environ.get("VBENCH_CACHE_DIR", str(EVAL_WEIGHTS / "vbench"))}
            procs.append(subprocess.Popen([VBENCH_PY, os.path.abspath(__file__), "vbench-shard",
                                           "--videos_dir", str(vd), "--out_json", str(oj)], env=env, cwd=CODE))
            outs.append(oj); ns.append(n)
        for p in procs:
            p.wait()
        agg = {}
        for d in dims:
            vals = [(json.load(open(oj))[d], n) for oj, n in zip(outs, ns)
                    if oj.exists() and d in json.load(open(oj))]
            if vals:
                agg[d] = sum(v * n for v, n in vals) / sum(n for _, n in vals)
        return agg


def _cdfvd_score(jobs, gpus):
    """FVD with the cd-fvd package (the paper's citation): I3D, one 16-frame sequence per video,
    resolution 224, ego crop. With the released EgoX weights: 451 vs. the paper's 441 (unseen)."""
    import imageio
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpus[0]))
    with tempfile.TemporaryDirectory() as tmp:
        gen_d = Path(tmp) / "gen"; gt_d = Path(tmp) / "gt"
        gen_d.mkdir(); gt_d.mkdir()
        n = 0
        for gidx, clip, gt_path, gen_path in jobs:
            g, t = ego_crop(read_video(gen_path)), read_video(gt_path)
            if g is None or t is None:
                continue
            imageio.mimsave(gen_d / f"{clip}.mp4", list(g), fps=30)
            imageio.mimsave(gt_d / f"{clip}.mp4", list(t), fps=30)
            n += 1
        if n < 2:
            return None
        from cdfvd import fvd as _cdfvd
        ev = _cdfvd.cdfvd("i3d", ckpt_path=None, seed=42, n_real="full", n_fake="full",
                          compute_feats=False, device="cuda", half_precision=False)
        ev.compute_real_stats(ev.load_videos(str(gt_d), data_type="video_folder", resolution=224, sequence_length=16))
        ev.compute_fake_stats(ev.load_videos(str(gen_d), data_type="video_folder", resolution=224, sequence_length=16))
        return float(ev.compute_fvd_from_stats())


# --------------------------------------------------------------------------- #
# the results table                                                           #
# --------------------------------------------------------------------------- #
GROUPS = [("Image criteria", ["PSNR", "SSIM", "LPIPS", "CLIP-I"]),
          ("Video criteria, ego view", ["FVD", "TempFlick", "MotionSmooth", "DynDeg"]),
          ("Object criteria", ["LocErr", "IoU", "Contour"]),
          ("VBench, full canvas", ["TempFlick_canvas", "MotionSmooth_canvas", "DynDeg_canvas"])]
HEAD = {"PSNR": "PSNR^", "SSIM": "SSIM^", "LPIPS": "LPIPSv", "CLIP-I": "CLIP-I^", "FVD": "FVDv",
        "TempFlick": "TF^", "MotionSmooth": "MS^", "DynDeg": "DD^", "LocErr": "LocErrv", "IoU": "IoU^",
        "Contour": "Cont^", "TempFlick_canvas": "TF^", "MotionSmooth_canvas": "MS^", "DynDeg_canvas": "DD^"}
NAME_W, CELL_W = 16, 7
LINE_W = NAME_W + sum(3 + len(c) * (CELL_W + 1) - 1 for _, c in GROUPS)


def fmt(v, col):
    if v is None:
        return "n/a"
    return f"{v:.2f}" if col in ("PSNR", "LocErr", "FVD") else f"{v:.3f}"


def _cells(name, cell_of):
    return f"{name:<{NAME_W}}" + "".join(
        " | " + " ".join(f"{cell_of(c):>{CELL_W}}" for c in cols) for _, cols in GROUPS)


def _table_row(name, src):
    return _cells(name, lambda c: fmt(src.get(c), c))


def _block(set_name, ours, n_clips=None):
    """One block: the paper's LEGO row (where the paper reports the set) + the row of this run."""
    label = {"seen": "Ego-Exo4D, seen scenes", "unseen": "Ego-Exo4D, unseen scenes"}.get(set_name, set_name)
    if n_clips:
        label += f" ({n_clips} clips)"
    rows = [f"--- {label} " + "-" * max(0, LINE_W - len(label) - 5)]
    if set_name in PAPER:
        rows.append(_table_row(PAPER_LABEL, PAPER[set_name]))
    rows.append(_table_row(OURS_LABEL, ours or {}))
    return rows


def render_table(blocks, title_extra=""):
    groups = " " * NAME_W + "".join(
        " | " + g[:len(c) * (CELL_W + 1) - 1].center(len(c) * (CELL_W + 1) - 1) for g, c in GROUPS)
    lines = ["=" * LINE_W,
             f" LEGO evaluation{title_extra}   (^ higher is better, v lower is better; TF / MS / DD = VBench "
             "temporal flickering / motion smoothness / dynamic degree)",
             "=" * LINE_W, groups, _cells("Method", lambda c: HEAD[c]), "=" * LINE_W]
    for b in blocks:
        lines.extend(b)
        lines.append("=" * LINE_W)
    return lines


def write_table(set_name, ours, n_clips, out_path, notes):
    lines = render_table([_block(set_name, ours, n_clips)], f" - {set_name.upper()}")
    if set_name in PAPER:
        paper = PAPER[set_name]
        delta = []
        for k in COLS:
            if ours.get(k) is None or paper.get(k) is None:
                continue
            d = ours[k] - paper[k]
            better = (d <= 0) if ARROWS[k] == "v" else (d >= 0)
            delta.append(f"  {k:<20} this run - paper = {d:+.3f}  ({'better/equal' if better else 'worse'})")
        lines += ["Deltas to the paper's LEGO row (regenerating the videos moves PSNR by about +-0.2 dB):", *delta, ""]
    txt = "\n".join([*lines, "Notes:", *[f"  - {n}" for n in notes], ""])
    Path(out_path).write_text(txt)
    print("\n" + txt)
    jp = Path(out_path).with_suffix(".json")
    json.dump({"set": set_name, "n_clips": n_clips, "metrics": ours, "notes": notes}, open(jp, "w"), indent=2)
    log(f"results written -> {out_path}  (+ {jp.name})")


def cmd_table(args):
    """Combine results_<set>.json files of a run directory into one table."""
    base = Path(getattr(args, "dir", ".") or ".")
    sets = [s for s in str(args.sets).split(",") if s]
    blocks, found = [], []
    for s in sets:
        jp = base / f"results_{s}.json"
        J = json.load(open(jp)) if jp.exists() else {}
        if jp.exists():
            found.append(s)
        blocks.append(_block(s, J.get("metrics", {}), J.get("n_clips")))
    txt = "\n".join(render_table(blocks)) + "\n"
    Path(args.out).write_text(txt)
    print("\n" + txt)
    log(f"combined table ({'+'.join(found) or 'no results yet'}) -> {args.out}")


# --------------------------------------------------------------------------- #
# subcommands                                                                 #
# --------------------------------------------------------------------------- #
def cmd_infer_meta(args):
    """Write <split>/meta_infer.json in infer.py's `test_datasets` format (only clips whose videos exist)."""
    root = split_dir(args.set)
    meta = load_meta(args.set)
    out, skipped = [], 0
    for clip, e in meta.items():
        e = localize(e, args.set, clip)
        if not Path(e["exo_video_path"]).exists():
            skipped += 1
            continue
        out.append({
            "exo_path": e["exo_video_path"],
            "ego_gt_path": e["ego_video_path"],
            "prompt": e["prompt"],
            "camera_intrinsics": e["camera_intrinsics"],
            "camera_extrinsics": e["camera_extrinsics"],
            "ego_intrinsics": e["ego_intrinsics"],
            "ego_extrinsics": e["ego_extrinsics"],
        })
    p = root / "meta_infer.json"
    json.dump({"test_datasets": out}, open(p, "w"), indent=2)
    log(f"[{args.set}] wrote {len(out)} inference entries -> {p}"
        + (f" ({skipped} skipped: videos not built yet)" if skipped else ""))
    return p, len(out)


def _object_metrics(split, gen_dir, gpus):
    """Object criteria: extract the records (core/eval/object_extract.py, sharded over GPUs) unless
    they exist next to the generated videos, then aggregate (core/eval/object_aggregate.py)."""
    from core.eval import object_aggregate as agg
    gen_dir = os.path.realpath(gen_dir)
    records_dir = os.path.join(os.path.dirname(gen_dir), "object_records")
    m = agg.aggregate(split, records_dir)
    if m is None:
        log(f"[object] extracting records for '{split}' with SAM2 + DINOv3 on GPUs {gpus} ...")
        procs = []
        for i, g in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "core.eval.object_extract", "--variants", agg.PROTOCOL["variant"],
                 "--datasets", f"{split}:{split}:{gen_dir}", "--shard", str(i), "--num_shards", str(len(gpus)),
                 "--out", records_dir], env=env, cwd=CODE))
        rc = [q.wait() for q in procs]
        if any(rc):
            log(f"[object][ERROR] extraction failed (rc={rc})")
            return None
        m = agg.aggregate(split, records_dir)
        if m is None:
            return None
    m = dict(m)
    m["records"] = f"{records_dir}/{split}.{agg.PROTOCOL['variant']}.s*.npy"
    return m


def cmd_eval(args):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    gpus = [g.strip() for g in str(getattr(args, "gpus", "0") or "0").split(",") if g.strip()]
    meta = load_meta(args.set)
    entries = {clip: localize(e, args.set, clip) for clip, e in meta.items()}
    groups = set(args.metrics.split(","))

    jobs, missing = [], 0
    for gidx, (clip, e) in enumerate(entries.items()):
        gen_p = Path(args.gen_dir) / f"{clip}.mp4"
        if gen_p.exists() and Path(e["ego_video_path"]).exists():
            jobs.append((gidx, clip, e["ego_video_path"], str(gen_p)))
        else:
            missing += 1
    log(f"[{args.set}] {len(jobs)} generated clips found in {args.gen_dir}"
        + (f" ({missing} missing)" if missing else ""))
    if not jobs:
        sys.exit("[eval][ERROR] no (generated, ground truth) pairs found - check --gen_dir")

    ours, notes = {}, []
    notes.append(f"generated videos: {args.gen_dir} (rightmost {EGO_W} px cropped as the ego view)")
    n_eval = len(jobs)
    if "image" in groups:
        ctx = mp.get_context("spawn")
        slices = [jobs[i::len(gpus)] for i in range(len(gpus))]
        payloads = [{"gpu": g, "jobs": s} for g, s in zip(gpus, slices) if s]
        log(f"image criteria sharded over {len(payloads)} GPU worker(s) {gpus[:len(payloads)]} "
            f"(~{len(slices[0])} clips/GPU) ...")
        try:
            with ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
                results = list(ex.map(_clip_metrics_worker, payloads))
        except Exception as e:
            sys.exit(f"[eval][ERROR] metric worker failed: {e}")
        R = {k: sum((r[k] for r in results), []) for k in ("psnr", "ssim", "lpips", "clipi")}
        n_eval = sum(r["clips"] for r in results)
        ours.update({"PSNR": np.mean(R["psnr"]) if R["psnr"] else None,
                     "SSIM": np.mean(R["ssim"]) if R["ssim"] else None,
                     "LPIPS": np.mean(R["lpips"]) if R["lpips"] else None,
                     "CLIP-I": np.mean(R["clipi"]) if R["clipi"] else None})
        notes.append("PSNR/SSIM on the luminance (Y) channel; LPIPS = AlexNet; CLIP-I = openai/clip-vit-base-patch32")
    if "object" in groups:
        obj = _object_metrics(args.set, args.gen_dir, gpus)
        if obj:
            ours.update({k: obj[k] for k in ("LocErr", "IoU", "Contour")})
            ours["_object"] = obj
            notes.append("object: SAM2 (points_per_side 32, seed bbox >= 32 px, min_mask_region_area 2000) on frame 0")
            notes.append("  + SAM2 video propagation; DINOv3 ViT-L pre-LN patch-mean cosine, all same-frame pairs")
            notes.append("  with cos >= 0.90 (eq. 8); LocErr = bbox-centre L2, IoU = bbox IoU, Contour = crop-aligned mask IoU")
            notes.append(f"  records: {obj['records']} ({obj['n_pairs']} pairs, {obj['n_clips']} clips)")
            notes.append("  calibration: the released EgoX weights reproduce the unseen row published by EgoX (146.5/0.091 vs 149.9/0.092)")
        else:
            notes.append("object: record extraction failed or produced too few matches - see the log above")
    if "video" in groups:
        log("computing FVD via cd-fvd (I3D, 16 frames, res 224, ego crop) ...")
        ours["FVD"] = _cdfvd_score(jobs, gpus)
        notes.append("FVD = cd-fvd package, I3D, one 16-frame sequence per video, res 224, ego crop")
        views = [v for v in str(getattr(args, "vbench", "ego,canvas")).split(",") if v]
        for view, suffix in VBENCH_VIEWS.items():
            if view not in views:
                continue
            where = "generated ego view" if view == "ego" else "full 1232x448 canvas"
            log(f"computing VBench dims on the {where} (sharded subprocesses) ...")
            vagg = _run_vbench(jobs, entries, gpus, view)
            for col, dim in (("TempFlick", "temporal_flickering"),
                             ("MotionSmooth", "motion_smoothness"), ("DynDeg", "dynamic_degree")):
                ours[col + suffix] = vagg.get(dim)
        notes.append("VBench = temporal_flickering / motion_smoothness / dynamic_degree; TF / MS / DD on the generated")
        notes.append("  ego view (Table 1 of the paper) and on the full 1232x448 [exo | ego] canvas (EgoX protocol);")
        notes.append(f"  dynamic_degree uses the legacy fixed RAFT threshold {DYNDEG_FIXED_THRES}")
    notes.append(f"{n_eval}/{len(meta)} clips evaluated" + (f"; {missing} missing generations" if missing else ""))

    write_table(args.set, ours, n_eval, args.out, notes)


# --------------------------------------------------------------------------- #
# run: conditions -> generation of the missing clips -> scores -> table        #
# --------------------------------------------------------------------------- #
def _gpu_mem_used(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                              "-i", str(gpu)], capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out)
    except Exception:
        return -1


def _shard_run(cmd_of_shard, gpus, log_dir, tag):
    """Run one subprocess per GPU (CUDA_VISIBLE_DEVICES set), wait, return the return codes."""
    procs = []
    for i, g in enumerate(gpus):
        cmd = cmd_of_shard(i, len(gpus))
        if cmd is None:
            continue
        lf = open(log_dir / f"{tag}_gpu{g}.log", "ab")
        lf.write((f"\n$ CUDA_VISIBLE_DEVICES={g} " + " ".join(map(str, cmd)) + "\n").encode()); lf.flush()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        procs.append((g, subprocess.Popen(cmd, env=env, cwd=CODE, stdout=lf, stderr=subprocess.STDOUT)))
    return {g: p.wait() for g, p in procs}


def _missing_conditions(split, conditions, clips):
    kinds = {"grayconf": "fpix.npy", "render": "fpix.npy", "conf": "conf.npy"}
    return [c for c in clips if any(not os.path.exists(os.path.join(conditions, k, split, f"{c}.{ext}"))
                                    for k, ext in kinds.items())]


def _ensure_conditions(split, clips, conditions, gpus, log_dir, synthesizer, model_path):
    miss = _missing_conditions(split, conditions, clips)
    if not miss:
        log(f"[{split}] conditions present for all {len(clips)} clips in {conditions}")
        return
    log(f"[{split}] building conditions for {len(miss)} clips on GPUs {gpus} (tools/precompute.py) ...")
    rc = _shard_run(lambda i, n: [sys.executable, "tools/precompute.py", "--split", split, "--out", conditions,
                                  "--f_ckpt", synthesizer, "--vae_path", model_path, "--only", ",".join(miss),
                                  "--shard", str(i), "--num_shards", str(n)],
                    gpus, log_dir, f"precompute_{split}")
    still = _missing_conditions(split, conditions, clips)
    if still:
        sys.exit(f"[eval][ERROR] {len(still)} clips still have no conditions (e.g. {still[0]}); "
                 f"see {log_dir}/precompute_{split}_gpu*.log (rc={rc})")


def _run_inference(split, meta_p, n_entries, gpus, out_dir, subset, lora_path, model_path, conditions, log_dir):
    """Generate the clips of the split that do not exist yet in out_dir, round-robin over the GPUs."""
    entries = json.load(open(meta_p))["test_datasets"]
    n = min(subset, n_entries) if subset else n_entries
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i, e in enumerate(entries[:n])
            if not (out_dir / f"{e['exo_path'].split('/')[-2]}.mp4").exists()]
    if not todo:
        log(f"[{split}] all {n} clips already generated in {out_dir} -> skipping generation")
        return n
    log(f"[{split}] generating {len(todo)} missing clips (of {n}) on GPUs {gpus} ...")
    t0 = time.time()

    def cmd(i, ng):
        idx = todo[i::ng]
        if not idx:
            return None
        return [sys.executable, "infer.py", "--model_path", model_path, "--lora_path", lora_path,
                "--meta_data_file", str(meta_p), "--conditions", conditions, "--split", split,
                "--out", str(out_dir), "--idx_list", ",".join(map(str, idx))]
    rc = _shard_run(cmd, gpus, log_dir, f"infer_{split}")
    done = sum((out_dir / f"{e['exo_path'].split('/')[-2]}.mp4").exists() for e in entries[:n])
    bad = [g for g, r in rc.items() if r != 0]
    log(f"[{split}] generation finished: {done}/{n} clips ({(time.time() - t0) / 60:.0f} min)"
        + (f"; shard(s) on GPU {bad} exited non-zero - see {log_dir}/infer_{split}_gpu*.log and re-run" if bad else ""))
    return done


def cmd_run(args):
    if args.sets:
        sets = [s for s in args.sets.split(",") if s]
    elif args.dataset:
        sets = list(DATASETS[args.dataset])
    else:
        sys.exit("[eval][ERROR] give --dataset (egoexo4d | egohumans | egobody | nymeria) or --sets")
    bad = [s for s in sets if s not in EVAL_SPLITS]
    if bad:
        sys.exit(f"[eval][ERROR] unknown set(s) {bad}; known: {EVAL_SPLITS}")
    gpus = [g.strip() for g in str(args.gpus).split(",") if g.strip()]
    out = Path(args.out).resolve()
    log_dir = out / "logs"; log_dir.mkdir(parents=True, exist_ok=True)
    lora = str(Path(args.lora_path).resolve())
    if not args.skip_infer:     # resolve (or download) the weights once, before the per-GPU shards start
        try:
            lora = weights.ensure_lora(lora)
            args.synthesizer = str(Path(weights.ensure_synthesizer(args.synthesizer)).resolve())
            args.model_path = str(Path(weights.ensure_wan(args.model_path)).resolve())
        except FileNotFoundError as e:
            sys.exit(f"[eval][ERROR] {e}")
    conditions = str(Path(args.conditions).resolve())

    for s in sets:
        meta = load_meta(s)
        clips = [c for c, e in meta.items() if Path(localize(e, s, c)["exo_video_path"]).exists()]
        if not clips:
            sys.exit(f"[eval][ERROR] no videos found for split '{s}' under {split_dir(s)}/videos - build the data first (docs/DATA.md)")
        if len(clips) < len(meta):
            log(f"[{s}] WARNING: videos exist for {len(clips)}/{len(meta)} clips only")
        out_dir = out / s
        if not args.skip_infer:
            busy = [g for g in gpus if _gpu_mem_used(g) > 30000]
            if busy:
                log(f"WARNING: GPU(s) {busy} already hold >30 GB; generation needs >= 80 GB VRAM per GPU")
            _ensure_conditions(s, clips[:args.subset] if args.subset else clips, conditions, gpus, log_dir, args.synthesizer, args.model_path)
            meta_p, n_entries = cmd_infer_meta(argparse.Namespace(set=s))
            _run_inference(s, meta_p, n_entries, gpus, out_dir, args.subset, lora, args.model_path, conditions, log_dir)
        cmd_eval(argparse.Namespace(set=s, gen_dir=str(out_dir), out=str(out / f"results_{s}.txt"),
                                    metrics=args.metrics, gpus=args.gpus, vbench=args.vbench))

    cmd_table(argparse.Namespace(sets=",".join(sets), out=str(out / "results_table.txt"), dir=str(out)))
    log(f"DONE - {out}/: results_<set>.txt, results_table.txt, <set>/*.mp4")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("run", help="one command: conditions -> missing generations -> scores -> table")
    p0.add_argument("--dataset", choices=list(DATASETS), help="all splits of a dataset")
    p0.add_argument("--sets", default="", help="comma-separated splits instead of --dataset (e.g. unseen)")
    p0.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="comma-separated GPU ids")
    p0.add_argument("--out", default=str(REPO / "results" / "lego"), help="run directory")
    p0.add_argument("--lora_path", default=str(weights.LORA))
    p0.add_argument("--model_path", default=str(weights.WAN_DIR))
    p0.add_argument("--synthesizer", default=str(weights.SYNTHESIZER))
    p0.add_argument("--conditions", default=str(REPO / "data" / "conditions"))
    p0.add_argument("--subset", type=int, default=0, help="only the first N clips of each split")
    p0.add_argument("--skip-infer", dest="skip_infer", action="store_true", help="score existing outputs only")
    p0.add_argument("--metrics", default="image,object,video")
    p0.add_argument("--vbench", default="ego,canvas", help="VBench views: ego (Table 1) and/or canvas (EgoX protocol)")
    p0.set_defaults(fn=cmd_run)

    p2 = sub.add_parser("infer-meta", help="write <split>/meta_infer.json for infer.py")
    p2.add_argument("--set", choices=EVAL_SPLITS, required=True)
    p2.set_defaults(fn=cmd_infer_meta)

    p3 = sub.add_parser("eval", help="score a directory of generated videos")
    p3.add_argument("--set", choices=EVAL_SPLITS, required=True)
    p3.add_argument("--gen_dir", required=True, help="directory of generated <clip>.mp4 (infer.py --out)")
    p3.add_argument("--out", default=None, help="output txt (default results_<set>.txt)")
    p3.add_argument("--metrics", default="image,object,video", help="comma subset of image,object,video")
    p3.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="GPUs for the sharded metrics")
    p3.add_argument("--vbench", default="ego,canvas", help="VBench views: ego (Table 1) and/or canvas (EgoX protocol)")
    p3.set_defaults(fn=cmd_eval)

    p4 = sub.add_parser("table", help="combine results_<set>.json files into one table")
    p4.add_argument("--dir", default=".", help="directory containing results_<set>.json")
    p4.add_argument("--sets", default="seen,unseen")
    p4.add_argument("--out", default="results_table.txt")
    p4.set_defaults(fn=cmd_table)

    p5 = sub.add_parser("vbench-shard", help="(internal) one VBench shard")
    p5.add_argument("--videos_dir", required=True)
    p5.add_argument("--out_json", required=True)
    p5.set_defaults(fn=cmd_vbench_shard)

    args = ap.parse_args()
    if args.cmd == "eval" and args.out is None:
        args.out = f"results_{args.set}.txt"
    args.fn(args)


if __name__ == "__main__":
    main()

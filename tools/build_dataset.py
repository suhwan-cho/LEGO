"""
tools/build_dataset.py - build the LEGO evaluation clips (seen / unseen) from Ego-Exo4D.

The repository ships the dataset *recipe* (`dataset/<split>/meta_with_uid.json`, one entry per
49-frame clip) with the caption, the exo camera used (`best_camera`) and the camera geometry. This
script fetches only the referenced Ego-Exo4D takes and cuts the clips; no depth, point cloud or
rendering is involved (LEGO is lifting-free).

  download  - `egoexo` CLI: downscaled 448p videos + trajectories (Aria calibration) of the takes
  assemble  - dataset/<split>/videos/<clip>/{exo.mp4, ego.mp4, online_calibration.jsonl}
              and a path-localized meta_with_uid.json (the recipe is kept as *.recipe.json)

    pip install ego4d                     # provides `egoexo`; requires Ego-Exo4D access
    python tools/build_dataset.py download --split unseen --out-root dataset/val
    python tools/build_dataset.py assemble --split unseen --out-root dataset/val
    python tools/build_dataset.py download --split seen   --out-root dataset/val
    python tools/build_dataset.py assemble --split seen   --out-root dataset/val

`--split` names the directory under --out-root that holds meta_with_uid.json. Both stages are
resumable. Formats match the EgoX release: exo center-cropped to 784x448, ego 448x448, 30 fps.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root, for `core`

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

NFRAMES = 49                      # clip length; latent frames = 1 + 48/4 = 13
FPS = 30
DOWNSCALE = "448"                 # Ego-Exo4D downscaled video resolution used by EgoX/LEGO
ARIA_RGB = "aria01_214-1.mp4"     # the Aria RGB stream (ego GT); *_214-1 only, never a SLAM stream
ARIA_RGB_GLOB = "aria*214-1.mp4"
WINDOW_RE = re.compile(r"_(\d+)_(\d+)$")


class Cfg:
    def __init__(self, a):
        here = Path(__file__).resolve().parents[1]      # repository root
        self.data_dir = Path(a.data_dir).resolve() if a.data_dir else here / "data" / "egoexo4d"
        self.out_root = Path(a.out_root).resolve() if a.out_root else here / "dataset"
        self.workers = max(1, a.workers)
        self.dry_run = a.dry_run


def log(msg):
    print(f"[build] {msg}", flush=True)


def die(msg, code=1):
    print(f"[build][ERROR] {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def run(cmd, cwd=None):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"command failed (exit {p.returncode}): {' '.join(map(str, cmd))}")


# ----------------------------------------------------------------------------- meta / clip helpers
def recipe_path(cfg, split):
    bak = cfg.out_root / split / "meta_with_uid.recipe.json"
    return bak if bak.exists() else cfg.out_root / split / "meta_with_uid.json"


def load_meta(cfg, split):
    p = recipe_path(cfg, split)
    if not p.exists():
        die(f"missing recipe meta: {p}")
    return json.load(open(p))


def base_take(clip):
    """'cmu_bike13_2_1000_1048' -> 'cmu_bike13_2'."""
    return WINDOW_RE.sub("", clip)


def window_of(clip):
    m = WINDOW_RE.search(clip)
    if not m:
        raise ValueError(f"clip key has no _<start>_<end> window: {clip}")
    return int(m.group(1)), int(m.group(2))


def src_video(cfg, take, cam):
    return cfg.data_dir / "takes" / take / "frame_aligned_videos" / "downscaled" / DOWNSCALE / f"{cam}.mp4"


def aria_video(cfg, take):
    d = cfg.data_dir / "takes" / take / "frame_aligned_videos" / "downscaled" / DOWNSCALE
    pref = d / ARIA_RGB
    if pref.exists():
        return pref
    rgb = sorted(d.glob(ARIA_RGB_GLOB))
    return rgb[0] if rgb else pref


# ----------------------------------------------------------------------------- stage 1: download
def stage_download(cfg, split):
    if not cfg.dry_run and shutil.which("egoexo") is None:
        die("`egoexo` CLI not found. Install it:  pip install ego4d")
    takes = sorted({base_take(k) for k in load_meta(cfg, split)})
    log(f"{len(takes)} unique Ego-Exo4D takes referenced by split={split}")
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    log("downloading Ego-Exo4D metadata (takes.json) ...")
    if not cfg.dry_run:
        run(["egoexo", "-o", cfg.data_dir, "--parts", "metadata", "-y"])
    takes_json = cfg.data_dir / "takes.json"
    if not takes_json.exists():
        if cfg.dry_run:
            log("[dry-run] takes.json not present yet; skipping UID resolution")
            return
        die(f"takes.json not found at {takes_json} after metadata download")
    name2uid = {t["take_name"]: t["take_uid"] for t in json.load(open(takes_json))}
    uids = [name2uid[t] for t in takes if t in name2uid]
    missing = [t for t in takes if t not in name2uid]
    if missing:
        log(f"WARNING: {len(missing)} take(s) not in takes.json (skipped): {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    parts = ["downscaled_takes/" + DOWNSCALE, "take_trajectory"]     # videos + Aria calibration
    log(f"downloading parts={parts} for {len(uids)} takes ...")
    if not cfg.dry_run and uids:
        run(["egoexo", "-o", cfg.data_dir, "--parts", *parts, "--uids", *uids, "--num_workers", cfg.workers, "-y"])
    log("download stage complete.")


# ----------------------------------------------------------------------------- stage 2: assemble
def trim_encode(src_mp4, start, out_mp4, crop_w=None):
    """Frames [start, start+NFRAMES) of src_mp4 -> out_mp4 @ FPS. crop_w center-crops the width:
    the exo view MUST be 784 wide like the EgoX release (the loaders resize to 784x448)."""
    vf = f"trim=start_frame={start}:end_frame={start+NFRAMES},setpts=PTS-STARTPTS"
    if crop_w:
        vf += f",crop='min(iw\\,{crop_w})':ih"
    with tempfile.TemporaryDirectory() as tmp:
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src_mp4, "-vf", vf,
             "-start_number", "0", "-vsync", "0", Path(tmp) / "frame_%06d.png"])
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", FPS,
             "-i", Path(tmp) / "frame_%06d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4])


def assemble_one(cfg, split, clip, entry):
    take, cam = base_take(clip), entry["best_camera"]
    s, _ = window_of(clip)
    exo_src, aria_src = src_video(cfg, take, cam), aria_video(cfg, take)
    calib_src = cfg.data_dir / "takes" / take / "trajectory" / "online_calibration.jsonl"
    if not exo_src.exists():
        return ("fail", clip, f"missing exo video {exo_src}")
    if not aria_src.exists():
        return ("fail", clip, f"missing Aria RGB (aria*_214-1) video for {take}")
    vid = cfg.out_root / split / "videos" / clip
    if not cfg.dry_run:
        vid.mkdir(parents=True, exist_ok=True)
        trim_encode(exo_src, s, vid / "exo.mp4", crop_w=784)
        trim_encode(aria_src, s, vid / "ego.mp4")
        if calib_src.exists():   # per-take Aria calibration used by the synthesizer's ray map
            shutil.copy(calib_src, vid / "online_calibration.jsonl")
    new = dict(entry)            # prompt, best_camera and geometry verbatim
    new["take_name"] = clip
    new["exo_path"] = str(vid / "exo.mp4")
    new["exo_video_path"] = str(vid / "exo.mp4")
    new["ego_video_path"] = str(vid / "ego.mp4")
    new["ego_prior_path"] = ""   # EgoX point-cloud prior; not used by LEGO
    return ("ok", clip, new)


def _assemble_worker(args):
    cfg, split, clip, entry = args
    try:
        return assemble_one(cfg, split, clip, entry)
    except Exception as ex:  # noqa: BLE001
        return ("fail", clip, f"{type(ex).__name__}: {ex}")


def stage_assemble(cfg, split):
    if not cfg.dry_run and shutil.which("ffmpeg") is None:
        die("ffmpeg not found on PATH (needed to cut/encode the clips).")
    src_meta = cfg.out_root / split / "meta_with_uid.json"
    bak = cfg.out_root / split / "meta_with_uid.recipe.json"
    if not bak.exists() and not cfg.dry_run:
        shutil.copy(src_meta, bak)                # keep the pristine recipe; src_meta becomes localized
    meta = load_meta(cfg, split)
    clips = list(meta)
    log(f"[{split}] assembling {len(clips)} clips with {cfg.workers} workers -> {cfg.out_root/split}")
    out_meta, ok, fail = {}, 0, 0
    with Pool(cfg.workers) as pool:
        for i, (status, clip, payload) in enumerate(pool.imap_unordered(_assemble_worker, [(cfg, split, c, meta[c]) for c in clips], chunksize=4)):
            if status == "ok":
                out_meta[clip] = payload; ok += 1
            else:
                fail += 1; log(f"  FAIL {clip}: {payload}")
            if (i + 1) % 200 == 0 or i + 1 == len(clips):
                log(f"  ...{i+1}/{len(clips)} (ok={ok} fail={fail})")
    if not cfg.dry_run:
        json.dump(out_meta, open(src_meta, "w"), indent=2)
    log(f"[{split}] wrote {len(out_meta)} localized entries -> {src_meta} (recipe kept at {bak.name})")
    if fail:
        log(f"[{split}] {fail} clip(s) not assembled (see FAIL lines); they are omitted from the localized meta.")


def main():
    ap = argparse.ArgumentParser(description="Build the LEGO evaluation clips from the shipped meta_with_uid.json recipe.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("stage", choices=["download", "assemble", "all"])
    ap.add_argument("--split", required=True, help="directory under --out-root holding meta_with_uid.json (seen | unseen)")
    ap.add_argument("--out-root", dest="out_root", default="", help="dataset root (use dataset/val for seen/unseen; default <repo>/dataset)")
    ap.add_argument("--data-dir", dest="data_dir", default="", help="Ego-Exo4D download dir (default <repo>/data/egoexo4d)")
    ap.add_argument("--workers", type=int, default=8, help="download connections / assemble processes")
    ap.add_argument("--dry-run", action="store_true", help="plan only; no downloads or encoding")
    a = ap.parse_args()
    cfg = Cfg(a)
    log(f"data_dir={cfg.data_dir}  out_root={cfg.out_root}  split={a.split}")
    t0 = time.time()
    if a.stage in ("download", "all"):
        stage_download(cfg, a.split)
    if a.stage in ("assemble", "all"):
        stage_assemble(cfg, a.split)
    log(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

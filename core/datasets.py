"""Where the data lives: the evaluation sets, their splits and the on-disk layout.

A *split* is a directory holding `meta_with_uid.json` (one entry per clip, see docs/DATA.md) and,
once built, `videos/<clip>/{exo.mp4, ego.mp4}`. Split names are unique across datasets, so every
downstream artifact is keyed by split only:

    data/conditions/{grayconf,render,conf}/<split>/   synthesizer conditions (tools/precompute.py)
    results/<run>/<split>/<clip>.mp4                   generated videos (infer.py)
    results/<run>/results_<split>.{txt,json}           scores (eval.py)

Set LEGO_ROOT to keep checkpoints/, dataset/, data/ and results/ outside the repository checkout.
"""
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("LEGO_ROOT", Path(__file__).resolve().parents[1]))

# dataset -> {split: directory relative to ROOT}
DATASETS = {
    "egoexo4d":  {"seen": "dataset/val/seen", "unseen": "dataset/val/unseen"},
    "egohumans": {"egohumans": "dataset/egohumans"},
    "egobody":   {"egobody": "dataset/egobody"},
    "nymeria":   {"nymeria": "dataset/nymeria"},
}
SPLITS = {s: p for d in DATASETS.values() for s, p in d.items()}
EVAL_SPLITS = list(SPLITS)


def split_dir(split):
    """Absolute directory of a split."""
    if split not in SPLITS:
        raise KeyError(f"unknown split {split!r}; known: {', '.join(SPLITS)}")
    return ROOT / SPLITS[split]


def dataset_of(split):
    """Dataset name a split belongs to (None if the split is not registered)."""
    return next((d for d, s in DATASETS.items() if split in s), None)


def load_meta(split):
    """meta_with_uid.json of a split as a (clip -> entry) dict, clips in sorted order."""
    p = split_dir(split) / "meta_with_uid.json"
    meta = json.load(open(p))
    return {k: meta[k] for k in sorted(meta)}


def localize(entry, split, clip):
    """Resolve the recipe's relative paths to absolute video paths for this machine.

    The shipped recipe stores `exo_path` as `./videos/<clip>/exo.mp4`; the ego video sits next
    to it. Entries that already carry absolute `exo_video_path` / `ego_video_path` (written by
    tools/build_dataset.py) are kept as they are."""
    sdir = split_dir(split)
    e = dict(entry)
    vid = sdir / "videos" / clip
    e.setdefault("exo_video_path", str(vid / "exo.mp4"))
    e.setdefault("ego_video_path", str(vid / "ego.mp4"))
    for k in ("exo_video_path", "ego_video_path"):
        if not Path(e[k]).is_absolute():
            e[k] = str(sdir / e[k])
    return e


def clip_dir(split, clip):
    return split_dir(split) / "videos" / clip

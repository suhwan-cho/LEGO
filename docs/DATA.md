# Data

## Layout

Every evaluation set is a *split* directory (`core/datasets.py`):

```
dataset/
  val/seen/            388 clips of the training takes           (Ego-Exo4D)
                       meta_with_uid.json + videos/<clip>/{exo.mp4, ego.mp4, online_calibration.jsonl}
  val/unseen/          100 clips of takes never used in training (Ego-Exo4D)
  egohumans/           200 clips                                 (transfer set)
  egobody/             200 clips                                 (transfer set)
  nymeria/             200 clips                                 (transfer set)
  train/clips.json     the 3,508 training clips, names and exocentric cameras only (docs/TRAINING.md)
```

The repository ships the **recipe** of each split, `meta_with_uid.json`, with one entry per clip:

```
"<clip>": {
  "exo_path": "./videos/<clip>/exo.mp4",     # ego.mp4 sits next to it
  "prompt": "...",                            # text prompt (see Captions)
  "camera_intrinsics", "camera_extrinsics",   # exo pinhole: K at the native resolution (centred
                                              #   principal point, rescaled in code), world->camera
  "ego_intrinsics", "ego_extrinsics",         # ego camera; ego_extrinsics is per frame [49,3,4]
  ...                                         # dataset-specific fields (below)
}
```

Clips are 49 frames at 30 fps: an exocentric view cropped to 784x448 and the egocentric fisheye
view at 448x448. Videos are not redistributable, so they are built from the original datasets;
the conditions and generated videos are then keyed by split name only (`data/conditions/<kind>/<split>/`,
`results/<run>/<split>/`).

## Ego-Exo4D (seen, unseen)

The recipe (clip windows, the exo camera used, the GPT-4o prompts released by EgoX, calibration)
is the EgoX benchmark split. `tools/build_dataset.py` downloads only the referenced takes with the
`egoexo` CLI (needs Ego-Exo4D access) and cuts the clips with `ffmpeg`:

```bash
pip install ego4d
python tools/build_dataset.py download --split unseen --out-root dataset/val
python tools/build_dataset.py assemble --split unseen --out-root dataset/val
python tools/build_dataset.py download --split seen   --out-root dataset/val
python tools/build_dataset.py assemble --split seen   --out-root dataset/val
```

`assemble` writes `videos/<clip>/{exo.mp4, ego.mp4, online_calibration.jsonl}` and adds absolute
`exo_video_path` / `ego_video_path` to the meta (the pristine recipe is kept as
`meta_with_uid.recipe.json`). The raw download goes to `data/egoexo4d/` (`--data-dir`).

**Aria calibration.** The synthesizer's egocentric rays use the per-take Aria
`FisheyeRadTanThinPrism` calibration from `online_calibration.jsonl` (part of the
`take_trajectory` download; `assemble` copies it next to each clip, and `tools/precompute.py` also
looks in the raw download `data/egoexo4d/takes/<take>/trajectory/`). Without the file the code
falls back to `ego_intrinsics` with the default Aria distortion; it runs, but the rays differ
slightly from the ones used in the paper.

## Transfer sets (EgoHumans, EgoBody, Nymeria)

The three recipes list the source sequence, camera and frame window of every clip together with
the camera parameters used in the paper, so the clips can be rebuilt from the original datasets
(EgoHumans, EgoBody, Nymeria; all require their own licence). No script is provided for that
step. EgoBody is not reported in the paper. The egocentric camera model is
chosen from the recipe by `core/synthesizer/raymap.py:ego_rays`:

| set | ego camera | recipe fields |
|---|---|---|
| EgoHumans | Aria fisheye, upright 448 frame | `fisheye624` (f, cx, cy, k0..k5), `take_name`, `scenario`, `take`, `aria`, `exo_cam`, `start` |
| Nymeria | Aria fisheye, upright 448 frame; exo = the observer's Aria rectified to a pinhole | `fisheye624`, `exo_fisheye624`, `exo_rect`, `seq`, `obs_frame0`, `head_frame0` |
| EgoBody | equidistant fisheye centred on the 448 canvas (the HoloLens view re-projected) | `ego_model = "aria_fisheye"`, `fisheye_fx`, `fisheye_fy`, `rec`, `scene`, `exo_sub`, `start_frame`, `frames` |

Place the rebuilt clips at `dataset/<set>/videos/<clip>/{exo.mp4, ego.mp4}`; nothing else
changes (`bash scripts/eval.sh --dataset egohumans`).

## Captions

The Ego-Exo4D prompts are the GPT-4o captions released with EgoX. All other clips (the transfer
sets, in-the-wild videos) were captioned with **Qwen2.5-VL-7B-Instruct** using the same system
prompt and the same two-block format (`tools/caption.py`; 8 evenly spaced exo frames, length matched
to the Ego-Exo4D distribution). No API key is needed.

## Your own videos

LEGO is lifting-free, not pose-free: it needs the exo camera intrinsics and the per-frame ego
camera pose relative to the exo camera (from a head-mounted device, MoCap, or SfM), plus the ego
camera model. Write a `meta_with_uid.json` in the format above under `dataset/<name>/` (register
the name in `core/datasets.py:DATASETS`), put the videos under `videos/<clip>/`, then

```bash
python tools/caption.py --split <name> && python tools/caption.py --split <name> --merge
python tools/precompute.py --split <name>
python eval.py infer-meta --set <name>
python infer.py --meta_data_file dataset/<name>/meta_infer.json --split <name> --out results/<name>
```

`example/egoexo4d/` (two clips with their conditions) shows the complete format. Its
`online_calibration.jsonl` files keep only the first record, the one the code reads.

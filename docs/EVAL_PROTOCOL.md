# Evaluation protocol

`eval.py` scores exocentric-to-egocentric generations with the 11 criteria of the EgoX paper
(arXiv:2512.08269, Table 1). The EgoX evaluation code is not public, so every axis that paper
leaves open was fixed by reproducing its numbers with the released EgoX weights and the
official inference settings (LoRA rank 256, GGA, cos_sim 3.0, 50 steps, guidance 5.0, seed 42).
The result is one protocol under which all methods are scored. The calibrated settings are the
defaults of `eval.py`. Sections 1 to 5 describe that protocol, and "the paper" there is the EgoX
paper; Sec. 6 lists the numbers of the LEGO paper that this code reproduces.

Sets: **seen** (388 validation clips of the training takes), **unseen** (100 clips of takes never
used in training); the transfer sets EgoHumans, EgoBody and Nymeria (200 clips each) are scored
with the same code.

## 1. Inputs

| item | convention |
|---|---|
| clip | 49 frames, 30 fps |
| generation | outputs wider than 448 px are the full [exo \| ego] canvas: the rightmost 448 px is the ego view; 448-px outputs are used as they are |
| ground truth | the clip's ego video, 448x448 |
| length | both truncated to the shorter one |
| colour | OpenCV decode, RGB uint8, no resizing for scoring |
| aggregation | unless stated: frame -> mean within the clip -> mean over clips |

## 2. Image criteria

Per frame, averaged within the clip, then over clips.

- **PSNR** on the luminance channel `Y = 0.299 R + 0.587 G + 0.114 B` (float64),
  `skimage.metrics.peak_signal_noise_ratio(data_range=255)`. RGB PSNR is not used (Y reproduces
  the paper, Sec. 5).
- **SSIM** on the same Y channel with `structural_similarity(data_range=255, gaussian_weights=True,
  sigma=1.5, use_sample_covariance=False)` (the Wang et al. configuration).
- **LPIPS**: `lpips` package, AlexNet, inputs `uint8 / 127.5 - 1`.
- **CLIP-I**: `openai/clip-vit-base-patch32`, official image processor, L2-normalised
  `get_image_features`, cosine between generated and ground-truth frames.

## 3. Object criteria (Location Error / IoU / Contour)

The paper's "segment and track" description, made concrete:

1. **Segment + track**, for the ground-truth and the generated ego video separately. SAM2
   automatic mask generator (`facebook/sam2-hiera-large`, `points_per_side=32`,
   `min_mask_region_area=2000`, other parameters default) on frame 0; seeds whose box is smaller
   than 32x32 px are dropped. The seeds are propagated through all 49 frames with the SAM2 video
   predictor; a track is absent in frames where its mask has fewer than 64 pixels. Tracks are
   cached on disk per video (`checkpoints/eval/sam2_cache`).
2. **Embedding**: each object's bbox crop (no masking, sides >= 8 px) through DINOv3 ViT-L/16
   (`facebook/dinov3-vitl16-pretrain-lvd1689m`), taking the mean of the patch tokens of the last
   hidden state **before** the final LayerNorm, L2-normalised. HF `AutoImageProcessor` defaults.
   The paper does not name the feature; of the five candidates swept (ViT-B/L, CLS/patch-mean,
   pre/post-LN) this is the only one under which the paper's tau = 0.9 matching produces the
   paper's unseen row.
3. **Matching**, per frame: every (ground-truth object, generated object) pair with cosine
   >= 0.90 is a correspondence (paper eq. 8, literally; no one-to-one assignment).
4. **Per matched pair**: Location Error = L2 distance of the bbox centres (448x448 pixel
   coordinates, eq. 9); IoU = bbox IoU (eq. 10); Contour = mask IoU after aligning the two masks
   by their boxes (each mask cropped to its box, the generated crop resized to the ground-truth
   box with nearest interpolation; eq. 11 read as a shape comparison). Computing eq. 11 in image
   coordinates cannot exceed the bbox IoU and therefore cannot produce the paper's Contour.
5. **Aggregation**: pair -> mean within the clip -> mean over clips; clips without a match are
   excluded (`n_clips` in the json).

Extraction and aggregation are separate: `core/eval/object_extract.py` stores 16 raw fields per
candidate pair (five similarities, the one-to-one assignment cosine, two location errors, bbox
IoU, four contour definitions, track and clip ids) in `<run>/object_records/`, and
`core/eval/object_aggregate.py` applies the protocol above. Re-scoring under a different
threshold, feature or definition needs no GPU.

## 4. Video criteria

- **FVD**: `cd-fvd` package (the EgoX paper's citation), I3D backbone, `resolution=224,
  sequence_length=16`, one 16-frame sequence per video whose start frame the package draws at
  random with seed 42 (the same frames for every method), full statistics over the set.
  Generated = ego crop, ground truth = ego video.
- **Temporal Flickering / Motion Smoothness / Dynamic Degree** (VBench 0.1.5), computed on two
  views (`--vbench ego,canvas`, both by default):
  - the **generated egocentric view** (the rightmost 448 columns, re-encoded with imageio at
    30 fps). The exocentric half of the canvas is the observed input, so Table 1 of the LEGO
    paper reports these values (`TempFlick`, `MotionSmooth`, `DynDeg` in the json);
  - the **full 1232x448 canvas**, the EgoX protocol, which reproduces the values reported by
    EgoX (`*_canvas` in the json; the EgoX-protocol table in the appendix of the LEGO paper).
    Ego-only outputs are composed as [input exo | generated ego]; the exo is resized to
    784 x H with INTER_AREA when needed.

  The vbench package pins old versions of
  transformers and numpy that the generator cannot use; it is installed with `pip install
  --no-deps vbench==0.1.5` (the three criteria run unchanged under the current versions, verified
  against an isolated install to 1e-9). Dynamic
  Degree uses the **fixed RAFT threshold 2.0** of the legacy VBench code: the current version
  scales the threshold with the resolution and does not reproduce the EgoX paper (0.77 vs 0.989).

## 5. Calibration: EgoX paper numbers reproduced with the released EgoX weights

| criterion | setting | seen (ours / EgoX paper) | unseen (ours / EgoX paper) |
|---|---|---|---|
| PSNR | Y channel | 15.57 / 16.05 | 13.53 / 14.38 |
| SSIM | Y channel | 0.556 / 0.556 | 0.437 / 0.457 |
| LPIPS | AlexNet | 0.466 / 0.498 | 0.542 / 0.552 |
| CLIP-I | ViT-B/32 | 0.903 / 0.896 | 0.886 / 0.877 |
| LocErr | Sec. 3 | 125.27 / 61.81\* | **146.49 / 149.93** |
| IoU | Sec. 3 | 0.176 / 0.363\* | **0.091 / 0.092** |
| Contour | Sec. 3 | 0.622 / 0.546\* | 0.572 / 0.481 |
| FVD | I3D / 224 / 16 f / ego | 197.9 / 184.5 | 455.1 / 440.6 |
| Temporal Flickering | full canvas | 0.985 / 0.977 | 0.986 / 0.981 |
| Motion Smoothness | full canvas | 0.993 / 0.990 | 0.994 / 0.992 |
| Dynamic Degree | fixed threshold 2.0 | 0.990 / 0.974 | 0.990 / 0.989 |

The eight image and video criteria reproduce on both sets within noise (the residual PSNR gap
of 0.5-0.9 dB is generation-side: it appears with seed changes on the same clip, not with scoring
changes). The unseen object row reproduces to within 2.3 % (LocErr) and 1.1 % (IoU).

\* The paper's **seen** object row could not be reproduced by any combination of the open axes
(11 SAM2 seed granularities x 5 DINOv3 features x 2 readings of eq. 8 x 3 mask-IoU implementations
x 2 aggregations, and a free sweep over tau and matching rules on top). Since the unseen row and
all seen image/video criteria reproduce under the same protocol, the discrepancy is isolated to
that row of the paper and it is quoted as literature only.

## 6. LEGO numbers

The rows of the LEGO paper that `bash scripts/eval.sh` reproduces with the released weights
(they are also printed next to every re-run, `eval.py:PAPER`):

| set | PSNR | SSIM | LPIPS | CLIP-I | FVD | TF / MS / DD, ego view | LocErr / IoU / Contour | TF / MS / DD, full canvas |
|---|---|---|---|---|---|---|---|---|
| seen (388) | 20.28 | 0.689 | 0.310 | 0.925 | 155.56 | 0.976 / 0.989 / 0.992 | 107.7 / 0.279 / 0.674 | 0.989 / 0.994 / 0.987 |
| unseen (100) | 15.91 | 0.505 | 0.504 | 0.897 | 404.77 | 0.977 / 0.991 / 1.000 | 143.3 / 0.097 / 0.609 | 0.990 / 0.995 / 1.000 |
| EgoHumans (200) | 15.52 | 0.530 | 0.545 | 0.819 | 332.41 | 0.968 / 0.985 / 1.000 | - | 0.985 / 0.992 / 1.000 |
| Nymeria (200) | 15.23 | 0.534 | 0.561 | 0.821 | 210.27 | 0.977 / 0.992 / 1.000 | - | 0.988 / 0.994 / 1.000 |

The image criteria, FVD and the ego-view VBench scores are Table 1; the object criteria and the
full-canvas VBench scores are reported in the appendix. Scoring a fixed set of videos
reproduces these values exactly (Sec. 8); regenerating the videos adds the variation described
there.

## 7. Running it

```bash
bash scripts/eval.sh --dataset egoexo4d                      # everything, both sets
bash scripts/eval.sh --sets unseen --metrics image,video     # one set, some criteria
python eval.py eval --set unseen --gen_dir results/lego/unseen --metrics image,object,video \
       --gpus 0,1,2,3 --out results/lego/results_unseen.txt   # score an existing directory
```

- `scripts/eval.sh` builds the missing conditions, generates the missing clips (nothing is
  regenerated) and scores them. It uses every GPU of the machine; restrict it with
  `export GPUS=0,1,2,3`.
- Generation is the expensive part: about 14 minutes per clip on an H200, about 110 GPU-hours for
  the 488 Ego-Exo4D clips.
- The object criteria use the gated DINOv3 weights: accept the licence on Hugging Face and run
  `huggingface-cli login` first.

- Image criteria are sharded over GPUs per clip; FVD and VBench run on the whole set. The result
  does not depend on the number of GPUs.
- Outputs: `results_<set>.txt` (table with the LEGO paper row and the deltas to it) and
  `results_<set>.json` (raw values); `eval.py table` combines several sets.

## 8. Fixed versions

Scoring is reproducible to the last digit on the same generated videos with: torch 2.5.1+cu121,
sam2 1.1.0 (its AMG defaults: `points_per_batch=64, pred_iou_thresh=0.8, stability_score_thresh=0.95,
stability_score_offset=1.0, mask_threshold=0.0, box_nms_thresh=0.7, crop_n_layers=0,
multimask_output=True`), transformers 4.57.6, lpips 0.1.4, scikit-image 0.25.2, cd-fvd 0.1.1,
av 17.1.0, imageio 2.37.3, vbench 0.1.5, opencv-python 4.11.0, numpy 2.2.6. Regenerating the videos adds run-to-run
variation of about +-0.2 dB PSNR (seed chain, library versions, GPU non-determinism).

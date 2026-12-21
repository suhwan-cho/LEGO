# The synthesizer condition

LEGO conditions the video generator on a render produced by the view synthesizer F instead of a
lifted point cloud. This note gives the exact definition of the three signals `tools/precompute.py`
writes (paper Sec. 3.2 and Appendix) so they can be re-derived or verified.

## The synthesizer

F is `core/synthesizer/model.py:LVSMPixelF`, a 24-block decoder-only LVSM transformer (dim 768,
12 heads, 8x8 patches) initialised from the public LVSM scene-level checkpoint and fine-tuned on
Ego-Exo4D. Per frame it maps (exo RGB 448x784, exo rays, ego rays) to the
ego RGB frame 448x448. Rays are Pluecker maps in the exo camera frame (`core/synthesizer/raymap.py`);
the ego camera model is the dataset's fisheye (Aria for Ego-Exo4D).

## Confidence

The confidence is read from F's own attention during the render pass; there is no extra head and
no label:

- blocks 16..23 (the last 8 of 24), all heads averaged;
- attention from each ego query token to the exo key tokens, with the softmax re-normalised over
  the exo keys only (the joint softmax also covers the ego tokens);
- `conf[q]` = sum of the 16 largest attention values of query q.

This is the mass of the peak of the attention distribution, the same idea as photometric
confidence in multi-view stereo. Sixteen keys are 0.3 % of the exo tokens, so a uniform
distribution scores about 0.003; the gate threshold tau = 0.30 keeps queries whose evidence is
roughly 100x more concentrated than chance.

Two grids are used on purpose (they differ by about 2x in scale):

| signal | query grid | exo keys | used by |
|---|---|---|---|
| gate confidence | 56x56 (every 8-px patch) | 5,488 | the gray mask of the condition |
| ARC confidence | 28x28 (2x2 average-pooled, the DiT token grid) | 1,372 (also pooled) | ARC weights |

ARC's confidence is computed for the 13 frames aligned with the latent frames (pixel frames
0, 4, 8, ..., 48), bilinearly upsampled to 56x56 and clipped to [0, 1].

One detail of the paper run: the Ego-Exo4D conditions behind Table 1 were derived from pooled
maps that had been stored as 8-bit (per-frame min/max) before the top-16 mass was taken. The
round-trip shifts the confidence upward by about 0.04 on average (small keys collapse to zero and
the re-normalisation redistributes their mass), i.e. ARC weights `conf^2` about 25 % larger.
`tools/precompute.py` reproduces it for the Ego-Exo4D splits (`--arc_conf_quant8 auto`, the
default; `core/synthesizer/conditions.py:quantize_roundtrip`), so that the conditions it builds
for seen and unseen are the ones of the paper. The transfer sets (EgoHumans, EgoBody, Nymeria)
were run with the exact confidence, which is what `auto` uses for every other split;
`--arc_conf_quant8 on` / `off` forces either behaviour.

## The three outputs

For every clip (`data/conditions/<kind>/<split>/`):

| file | shape | content |
|---|---|---|
| `grayconf/<clip>.fpix.npy` | [16, 13, 56, 56] fp16 | conditioning latent: render with every pixel inside the image circle whose gate confidence is below tau = 0.30 set to mid-gray (128), then Wan-VAE encoded in video mode and normalised with the VAE's latent mean/std |
| `render/<clip>.fpix.npy` | [16, 13, 56, 56] fp16 | the unmasked render, encoded the same way (ARC's rendering target E) |
| `conf/<clip>.conf.npy` | [13, 56, 56] fp16 | ARC confidence |

The image circle is the set of pixels F ever paints in the clip (max over frames of the max
channel >= 8); pixels outside stay black as the fisheye sensor would be. Masking happens in
pixel space before the VAE.

Why gray instead of a blurry render: the gate decides whether a correspondence can be trusted,
not whether the render is sharp. Where the attention is spread out the rendered value is an
average of unrelated evidence and misleads the generator; a neutral fill lets the generator
decide. A fixed absolute threshold also adapts to the frame: easy frames keep most of the circle,
frames F cannot solve become almost entirely gray, which is the intended behaviour.

## How the generator uses them

- The egocentric half (56 of the 154 latent columns) of Wan's 16-channel conditioning latent is
  replaced with `grayconf` (`core/inference/pipeline.py`), as it was during training. The exo
  half is the clean exo latent as in EgoX.
- ARC (`core/inference/arc.py`) uses `render` and `conf` during the first 80 % of the denoising
  steps: `m = clamp(conf^2, 0, 1)` and the clean-video estimate of the ego half is moved toward E
  by a fraction m, expressed as a velocity correction.

## Reproducibility

Rendering and confidence are deterministic on a given GPU and library version (bit-identical
re-runs). Across machines the bf16 attention differs at the 1e-2 relative level, which after the
VAE amounts to a mean absolute latent difference of about 0.05 (latent std ~1); expect the
benchmark numbers to move within run-to-run noise when the conditions are rebuilt on other hardware.
The two clips in `example/egoexo4d/` come with the conditions of the paper run, so a rebuild can
be compared with them:

```bash
python tools/precompute.py --split unseen --split_dir example/egoexo4d --out results/example_conditions
python infer.py --meta_data_file example/egoexo4d/meta_infer.json \
    --conditions results/example_conditions --out results/example_rebuilt
```

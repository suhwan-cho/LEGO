# Reproducing the training

Under company policy the training code of LEGO cannot be released. This note specifies how the two
released components were trained, in enough detail to retrain them with public code:

- the **view synthesizer** is a standard supervised fine-tuning of the public LVSM checkpoint; the
  model, the ray maps and the data format are in this repository, only the data loader and the
  optimisation loop have to be written (Sec. 2);
- the **generator LoRA** is trained with the public
  [EgoX](https://github.com/DAVIAN-Robotics/EgoX) trainer and two small changes (Sec. 4).

Training has three stages. Stage 2 uses a tool of this repository unchanged.

| stage | what | output |
|---|---|---|
| 1 | fine-tune the view synthesizer on Ego-Exo4D | a synthesizer checkpoint (`.pt`) |
| 2 | build the conditions of the training clips with that synthesizer | `data/conditions/grayconf/train/` |
| 3 | train the LoRA of Wan2.1-I2V-14B on those conditions | a LoRA file (`.safetensors`) |

## 1. Training data

Both components are trained on the Ego-Exo4D training split of EgoX: **3,508 clips of 49 frames
from 1,394 takes**. No training clip is an evaluation clip, and the takes of the unseen clips
are not in this split.

`dataset/train/clips.json` lists the split. A clip name is `<take>_<first frame>_<last frame>`
(frame indices of the 30 fps frame-aligned take videos), and `best_camera` is the exocentric
camera. The videos are cut exactly like the evaluation clips (exocentric view centre-cropped to
784x448, Aria RGB view at 448x448, 30 fps):

```bash
cp dataset/train/clips.json dataset/train/meta_with_uid.json
python tools/build_dataset.py download --split train --out-root dataset
python tools/build_dataset.py assemble --split train --out-root dataset
```

This writes `dataset/train/videos/<clip>/{exo.mp4, ego.mp4, online_calibration.jsonl}`. The list
holds no cameras and no prompts. Before training, every entry of `dataset/train/meta_with_uid.json`
needs the fields that the evaluation recipes carry (docs/DATA.md):

- `camera_intrinsics`, `camera_extrinsics`: the exocentric pinhole camera, intrinsics at the native
  resolution and a world-to-camera extrinsic;
- `ego_intrinsics`, `ego_extrinsics`: the Aria camera, with one world-to-camera extrinsic per frame
  (`[49, 3, 4]`), in the same world frame;
- `prompt`: the text prompt. The released model was trained with the GPT-4o captions of EgoX.
  `tools/caption.py` writes captions with the same system prompt and format using Qwen2.5-VL.

This is the meta format of EgoX (see its README for the camera parameters).
`dataset/val/*/meta_with_uid.json` and `example/egoexo4d/` are complete examples.

## 2. View synthesizer

The model is `core/synthesizer/model.py:LVSMPixelF` and the ray maps are built by
`core/synthesizer/raymap.py`. A training sample is one frame of one clip:

| | |
|---|---|
| input | exocentric frame `t` (448x784, values in [0, 1]), its Pluecker ray map, and the Pluecker ray map of the egocentric camera at frame `t` |
| target | egocentric frame `t` (448x448, values in [0, 1]) |
| samples | every frame of every training clip (3,508 x 49), shuffled |

`core/synthesizer/conditions.py:render_and_conf` builds exactly these inputs for inference
(`exo_pluecker_for`, `ego_rays`, `pluecker(rays, relative_w2c(ego_extrinsics[t], camera_extrinsics))`);
training uses the same calls. The loss covers the whole frame, the area outside the fisheye image
circle included.

| setting | value |
|---|---|
| initialisation | public LVSM scene-level decoder, `scene_decoder_only_256.pt` from [coast01/LVSM](https://huggingface.co/coast01/LVSM); all weights are fine-tuned |
| loss | mean squared error + 0.5 x LPIPS (VGG, images scaled to [-1, 1]) |
| optimiser | AdamW, learning rate 2e-5, betas (0.9, 0.95), weight decay 0.05 on weight matrices and 0 on the normalisation weights |
| schedule | 10,000 steps: linear warm-up over 500 steps, then cosine decay to zero |
| batch size | 16 in total |
| gradients | clipped to norm 1.0; an update is skipped when the norm before clipping exceeds 20 |
| precision | bf16 autocast in the forward pass, loss in fp32 |
| compute | about 3.5 hours on 4 H200 GPUs |

The released checkpoint is the one after the last step.

**Loading the LVSM checkpoint.** `LVSMPixelF` has the structure of the LVSM model, so its
checkpoint (weights under the key `model`) loads strictly once the keys are renamed:

| LVSM | `LVSMPixelF` |
|---|---|
| `image_tokenizer.1` | `exo_embed` |
| `target_pose_tokenizer.1` | `query_embed` |
| `transformer_input_layernorm` | `input_ln` |
| `transformer_blocks.<i>` | `blocks.<i>` |
| `.norm1.`, `.norm2.` | `.n1.`, `.n2.` |
| `.attn.to_qkv.` | `.attn.qkv.` |
| `.attn.fc.` | `.attn.proj.` |
| `.mlp.mlp.` | `.mlp.` |
| `image_token_decoder.0` | `norm` |
| `image_token_decoder.1` | `head` |
| `loss_computer.*` | dropped |

Two conventions differ from LVSM and are absorbed by the fine-tuning: the model swaps the Pluecker
channel order internally (`_md`), and the ray moments keep metric scale, divided by 2.5 m, instead
of LVSM's per-scene normalisation.

**Checkpoint format.** `tools/precompute.py` expects a dict with `model` (the state dict), `args`
(`{"dim": 768, "depth": 24, "heads": 12}`) and `step`.

## 3. Conditions of the training clips

Register the split as for your own videos (docs/DATA.md), by adding
`"train": {"train": "dataset/train"}` to `DATASETS` in `core/datasets.py`, and run the released
tool with the synthesizer of stage 1:

```bash
GPUS=0,1,2,3 bash scripts/precompute.sh train --f_ckpt <your synthesizer.pt>
```

Give the checkpoint explicitly: without `--f_ckpt` the tool uses the released synthesizer and
downloads it if it is missing.

Training uses `data/conditions/grayconf/train/<clip>.fpix.npy` only: the render with the
low-confidence region set to gray (threshold 0.30), encoded by the Wan VAE, `[16, 13, 56, 56]`.
docs/CONDITION.md defines it.

## 4. Generator

The generator is trained with the EgoX trainer (`finetune.py`, model `wan-i2v`, training type
`lora`) on the same `dataset/train/meta_with_uid.json`, with the settings of its
`scripts/finetune.sh` except for the number of steps:

| setting | value |
|---|---|
| backbone | Wan2.1-I2V-14B-480P (diffusers) |
| LoRA | rank 256, alpha 256, on `to_q`, `to_k`, `to_v`, `to_out.0` of the self- and cross-attention of all 40 blocks |
| canvas | 49 x 448 x 1232: the exocentric frame (784 wide) next to the egocentric frame (448 wide) |
| optimiser | the trainer's defaults: AdamW, learning rate 2e-5, betas (0.9, 0.95), weight decay 1e-4, gradient clipping 1.0, constant learning rate after 100 warm-up steps |
| steps | 20,000 (`--train_steps 20000` in place of `--train_epochs`) |
| batch size | 1 per GPU on 4 GPUs, no gradient accumulation |
| precision, seed | bf16, 42 |
| compute | 17.0 s per step on 4 H200 GPUs, about 95 hours; the EgoX trainer needs about 140 GB of VRAM per GPU |

The released LoRA is the checkpoint at 20,000 steps.

**Two changes to the EgoX trainer.** Both are in the loss computation
(`core/finetune/models/wan_i2v/sft_trainer.py:compute_loss` of EgoX), which reads the conditioning
latent from `batch["encoded_exo_ego_prior_video"]`:

1. **Synthesizer condition.** The conditioning latent is 154 columns wide: 98 for the exocentric
   view and 56 for the egocentric view. EgoX fills the egocentric columns with the VAE latent of
   its point-cloud render. LEGO overwrites them with the clip's `grayconf` latent of Sec. 3:

   ```
   cond[..., -56:] = grayconf_latent        # [B, 16, 13, 56, 56], float
   ```

   The dataset therefore has to return that latent for each clip. It no longer needs the
   point-cloud render (`ego_Prior.mp4`) or the depth maps; a black video can stand in for the
   render, since its latent is replaced.
2. **No geometry-guided attention.** The four GGA inputs of the transformer (`attention_GGA`,
   `attention_mask_GGA`, `point_vecs_per_frame`, `cam_rays`) are set to `None`, which makes every
   block use plain attention.

Everything else is the EgoX recipe unchanged: the exocentric half of the latent is kept clean and
only the egocentric half is noised, the flow-matching loss is taken on the egocentric tokens
only, and the text prompt and the CLIP image embedding condition the model as in EgoX.
`core/inference/pipeline.py:LegoPipeline` is the inference counterpart of change 1, and
`core/inference/arc.py` (ARC) needs no training.

## 5. Checking a retrained model

Save the LoRA as a `.safetensors` file and score it like the released weights:

```bash
python eval.py run --dataset egoexo4d --gpus 0,1,2,3 --out results/retrained \
    --synthesizer <your synthesizer.pt> --lora_path <your LoRA.safetensors> \
    --conditions data/conditions_retrained
```

`--conditions` must point to a new directory so that the conditions are rebuilt with the retrained
synthesizer. The table prints the paper's row next to the result. A retrained model is expected to
differ from the released one by more than the regeneration noise of about ±0.2 dB PSNR, since
both training stages depend on hardware and library versions.

<h1 align="center"><img src="assets/lego_head.svg" height="34" align="top"> LEGO: A Lifting-Free Approach for<br>Exocentric-to-Egocentric Video Generation</h1>

<p align="center">
<a href="https://suhwan-cho.github.io/">Suhwan Cho</a><sup>*</sup>&nbsp;&nbsp;
<a href="https://yc4ny.github.io/">Yonwoo Choi</a><sup>*</sup>&nbsp;&nbsp;
<a href="https://kimsj0302.github.io/kimsj0302_academic/">Soongjin Kim</a><sup>*</sup>&nbsp;&nbsp;
Jicheol Park&nbsp;&nbsp;
Taegyu Lim<br>
<b>ICLR 2027</b><br>
GenGenAI<br>
<sub><sup>*</sup>Equal contribution</sub>
</p>

<p align="center">
<a href="https://suhwan-cho.github.io/LEGO/"><img src="https://img.shields.io/badge/Project-Page-267366"></a>
<a href="https://arxiv.org/abs/2610.12442"><img src="https://img.shields.io/badge/arXiv-2610.12442-b31b1b?logo=arxiv&logoColor=white"></a>
<a href="https://huggingface.co/suhwan-cho/lego"><img src="https://img.shields.io/badge/Model-Hugging_Face-yellow?logo=huggingface"></a>
</p>

<p align="center"><img src="assets/teaser.gif" width="100%"></p>

**TL;DR** Given a single third-person video, LEGO generates what a person in it sees, without estimating depth or building a point cloud.

This repository contains the inference code for the released weights and the evaluation code that
reproduces the LEGO rows of the paper's tables. The training code is not released;
[docs/TRAINING.md](docs/TRAINING.md) describes how to reproduce the training.

- **View synthesizer.** An LVSM-style transformer renders the egocentric frames directly from the
  exocentric frames and the ray maps of the two cameras, and exposes a confidence map read from
  its own attention.
- **Confidence-gated conditioning.** The render, with low-confidence regions set to gray, fills
  the egocentric half of the conditioning latent of Wan2.1-I2V-14B with a LoRA on the
  [exo | ego] canvas.
- **Adaptive Rendering Consistency (ARC).** During the early denoising steps the generation is
  pulled toward the render in proportion to the confidence. ARC has no weights.

## Installation

```bash
git clone https://github.com/suhwan-cho/LEGO.git && cd LEGO
conda create -n lego python=3.10 -y && conda activate lego
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-deps vbench==0.1.5
```

The last line is only needed for evaluation (VBench pins outdated packages, so it is installed
without its dependencies; what it needs is already in `requirements.txt`).

**GPU: >= 80 GB VRAM** for generation.

## Weights

Nothing has to be downloaded by hand: the first run fetches what is missing into `checkpoints/`.

| Weights | Source | Size |
|---|---|---|
| View synthesizer, `synthesizer.pt` | [suhwan-cho/lego](https://huggingface.co/suhwan-cho/lego) | 0.7 GB |
| Generator LoRA, `dit_lora.safetensors` | [suhwan-cho/lego](https://huggingface.co/suhwan-cho/lego) | 3.4 GB |
| Base video model, Wan2.1-I2V-14B-480P | [Wan-AI](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) | 85 GB |

To download everything up front, or to see where the files go:

```bash
python -m core.weights
```

```
./checkpoints/
├── lego/
│   ├── synthesizer.pt
│   └── dit_lora.safetensors
└── pretrained_model/
    └── Wan2.1-I2V-14B-480P-Diffusers/
```

Weights kept elsewhere can be passed with `--model_path`, `--lora_path` (`infer.py`) and `--f_ckpt`,
`--vae_path` (`tools/precompute.py`); a path given explicitly is never downloaded to.

## Quick start

Two Ego-Exo4D clips are bundled in `example/egoexo4d/` with their conditions:

```bash
python infer.py --meta_data_file example/egoexo4d/meta_infer.json \
    --conditions example/egoexo4d/conditions --out results/example
```

The first run downloads the weights (about 90 GB in total). Outputs are the full 1232x448 canvas
`[input exo | generated ego]` at 30 fps. The defaults are the paper settings (50 steps, guidance
5.0, seed 42, ARC on), which take about 14 minutes per clip on an H200 GPU;
`python infer.py -h` lists the options.

The bundled conditions were produced by the view synthesizer. To run that step yourself on the
same two clips and generate from the result:

```bash
python tools/precompute.py --split unseen --split_dir example/egoexo4d --out results/example_conditions
python infer.py --meta_data_file example/egoexo4d/meta_infer.json \
    --conditions results/example_conditions --out results/example_rebuilt
```

What the conditions are is described in [docs/CONDITION.md](docs/CONDITION.md).

## Data

The benchmark videos cannot be redistributed. The repository ships the recipe of every evaluation
set (`dataset/*/meta_with_uid.json`: clip windows, cameras and prompts), and
`tools/build_dataset.py` downloads the referenced Ego-Exo4D takes (it needs Ego-Exo4D access and
`ffmpeg`) and cuts the seen and unseen clips:

```bash
python tools/build_dataset.py download --split unseen --out-root dataset/val
python tools/build_dataset.py assemble --split unseen --out-root dataset/val
```

The EgoHumans, EgoBody and Nymeria recipes list the source sequence, camera and frame window of
every clip; those clips have to be cut from the original datasets, for which no script is
provided. See [docs/DATA.md](docs/DATA.md).

## Evaluation

One command per dataset builds the missing conditions, generates the missing clips (nothing is
regenerated), scores them and writes the table:

```bash
bash scripts/eval.sh --dataset egoexo4d                  # seen (388 clips) + unseen (100 clips)
bash scripts/eval.sh --dataset egohumans                 # also: egobody, nymeria
bash scripts/eval.sh --sets unseen --metrics image,video
```

The scripts in `scripts/` use every GPU of the machine; restrict them with `export GPUS=0,1,2,3`.
Generating the 488 Ego-Exo4D clips is the expensive part (about 110 GPU-hours on H200).
Results go to `results/lego/`: `<split>/*.mp4`, `results_<split>.txt` and `results_table.txt`,
where the paper's LEGO row is printed next to the re-run. A directory of existing videos is scored
with `python eval.py eval --set unseen --gen_dir <dir>`.

Numbers of the paper (Table 1; every criterion on the generated egocentric view):

| Set | PSNR↑ | SSIM↑ | LPIPS↓ | CLIP-I↑ | FVD↓ | TF↑ | MS↑ | DD↑ |
|---|---|---|---|---|---|---|---|---|
| Ego-Exo4D, seen (388) | 20.28 | 0.689 | 0.310 | 0.925 | 155.56 | 0.976 | 0.989 | 0.992 |
| Ego-Exo4D, unseen (100) | 15.91 | 0.505 | 0.504 | 0.897 | 404.77 | 0.977 | 0.991 | 1.000 |
| EgoHumans (200) | 15.52 | 0.530 | 0.545 | 0.819 | 332.41 | 0.968 | 0.985 | 1.000 |
| Nymeria (200) | 15.23 | 0.534 | 0.561 | 0.821 | 210.27 | 0.977 | 0.992 | 1.000 |

The table file also holds the object criteria (Location Error / IoU / Contour) and the VBench
scores on the full canvas, which the paper reports in its appendix. The object criteria need the
gated DINOv3 weights (`huggingface-cli login` after accepting the licence). Scoring a fixed set of
videos is deterministic; regenerating the videos moves PSNR by about ±0.2 dB (hardware and
library versions). The protocol is specified in [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md);
[reproducing_egox.md](reproducing_egox.md) documents how it was calibrated on the released EgoX
weights.

## Your own videos

LEGO is lifting-free, not pose-free: besides the exocentric video it needs the exocentric
intrinsics, the per-frame egocentric camera pose relative to the exocentric camera, and the
egocentric camera model. [docs/DATA.md](docs/DATA.md) (section *Your own videos*) describes the
meta file; captions are written locally with Qwen2.5-VL (`tools/caption.py`).

## Training

Under company policy we cannot release the training code. [docs/TRAINING.md](docs/TRAINING.md)
specifies how the released weights were trained so that the training can be reproduced: the
training clips (`dataset/train/clips.json`), the fine-tuning of the view synthesizer from the
public LVSM checkpoint, and the two changes that turn the public
[EgoX](https://github.com/DAVIAN-Robotics/EgoX) trainer into the LEGO generator training.

## Acknowledgements

This codebase builds on the great work of
[EgoX](https://github.com/DAVIAN-Robotics/EgoX),
[LVSM](https://github.com/haian-jin/LVSM),
[Wan2.1](https://github.com/Wan-Video/Wan2.1),
[SAM2](https://github.com/facebookresearch/sam2),
[DINOv3](https://github.com/facebookresearch/dinov3),
[VBench](https://github.com/Vchitect/VBench) and
[cd-fvd](https://github.com/songweig/content-debiased-fvd).
We thank the authors for releasing their code and models.

## Citation

```bibtex
@article{cho2027lego,
  title   = {LEGO: A Lifting-Free Approach for Exocentric-to-Egocentric Video Generation},
  author  = {Cho, Suhwan and Choi, Yonwoo and Kim, Soongjin and Park, Jicheol and Lim, Taegyu},
  journal = {International Conference on Learning Representations},
  year    = {2027}
}
```

## License

The code is released under the MIT License (see `LICENSE`).

**Patent.** Application **No. 10-2026-0182052**, filed on 22 September 2026 by [GenGenAI](https://gengen.ai/).
For commercial use, please contact GenGenAI.

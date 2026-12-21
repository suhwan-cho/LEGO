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

## Installation

```bash
git clone https://github.com/suhwan-cho/LEGO.git && cd LEGO
conda create -n lego python=3.10 -y && conda activate lego
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-deps vbench==0.1.5    # evaluation only
```

Generation needs a GPU with at least 80 GB of VRAM.

## Weights

The weights are downloaded to `checkpoints/` on the first run. `python -m core.weights` fetches
them in advance.

| Weights | Source | Size |
|---|---|---|
| View synthesizer and generator LoRA | [suhwan-cho/lego](https://huggingface.co/suhwan-cho/lego) | 4 GB |
| Wan2.1-I2V-14B-480P | [Wan-AI](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) | 85 GB |

If you already have Wan2.1, pass its directory with `--model_path`.

## Inference

```bash
python infer.py --meta_data_file example/egoexo4d/meta_infer.json \
    --conditions example/egoexo4d/conditions --out results/example
```

This generates the two bundled Ego-Exo4D clips with the paper settings, in about 14 minutes per
clip on an H200. Each output is the 1232x448 canvas `[input exo | generated ego]`.

To run LEGO on your own videos, see [docs/DATA.md](docs/DATA.md#your-own-videos).

## Evaluation

The benchmark videos cannot be redistributed. Build them first by following
[docs/DATA.md](docs/DATA.md), then run:

```bash
bash scripts/eval.sh --dataset egoexo4d     # seen (388 clips) + unseen (100 clips)
bash scripts/eval.sh --dataset egohumans    # also: egobody, nymeria
```

This generates the clips, scores them and writes `results/lego/results_table.txt`, which shows
the paper's numbers next to the re-run:

| Set | PSNR↑ | SSIM↑ | LPIPS↓ | CLIP-I↑ | FVD↓ | TF↑ | MS↑ | DD↑ |
|---|---|---|---|---|---|---|---|---|
| Ego-Exo4D, seen | 20.28 | 0.689 | 0.310 | 0.925 | 155.56 | 0.976 | 0.989 | 0.992 |
| Ego-Exo4D, unseen | 15.91 | 0.505 | 0.504 | 0.897 | 404.77 | 0.977 | 0.991 | 1.000 |
| EgoHumans | 15.52 | 0.530 | 0.545 | 0.819 | 332.41 | 0.968 | 0.985 | 1.000 |
| Nymeria | 15.23 | 0.534 | 0.561 | 0.821 | 210.27 | 0.977 | 0.992 | 1.000 |

Options, cost and the exact protocol are in [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md).

## Training

Under company policy we cannot release the training code.
[docs/TRAINING.md](docs/TRAINING.md) describes how to reproduce the training with public code.

## Acknowledgements

This code builds on [EgoX](https://github.com/DAVIAN-Robotics/EgoX),
[LVSM](https://github.com/haian-jin/LVSM), [Wan2.1](https://github.com/Wan-Video/Wan2.1),
[SAM2](https://github.com/facebookresearch/sam2), [DINOv3](https://github.com/facebookresearch/dinov3),
[VBench](https://github.com/Vchitect/VBench) and [cd-fvd](https://github.com/songweig/content-debiased-fvd).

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

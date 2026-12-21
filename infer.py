"""LEGO inference: exocentric video -> egocentric video with the released model.

The frozen synthesizer's confidence-gated render fills the egocentric half of the conditioning
latent (core/inference/pipeline.py) and ARC pulls the early denoising steps toward the unmasked
render in proportion to the confidence (core/inference/arc.py). No depth or point cloud is used.

    python infer.py --meta_data_file dataset/val/unseen/meta_infer.json --out results/lego/unseen
    python infer.py --meta_data_file example/egoexo4d/meta_infer.json --conditions example/egoexo4d/conditions \
        --out results/example

Conditions are read from --conditions/{grayconf,render,conf}/<split>/ (tools/precompute.py); the meta
file is written by `python eval.py infer-meta --set <split>`. Run `python infer.py -h` for the
generation and ARC options (defaults = paper settings: 50 steps, guidance 5.0, seed 42).
"""
from core.inference.pipeline import main, parse_args

if __name__ == "__main__":
    main(parse_args())

"""Generation with the synthesizer condition and ARC (paper Sec. 3.3 and 3.4).

The generator is Wan2.1-I2V-14B on the EgoX width-concatenated canvas [exo 784 | ego 448]
(`core.models.wan_pipeline.WanWidthConcatImageToVideoPipeline`) with the LEGO LoRA.
The only change to the pipeline is what fills the conditioning latent: `LegoPipeline.prepare_latents`
overwrites its egocentric half with the precomputed synthesizer latent (<conditions>/grayconf).
No depth, point cloud or attention bias is used; the transformer runs its plain attention path.

`main(args)` loops over a meta file in the EgoX `test_datasets` format (eval.py infer-meta writes
it) and skips clips whose output already exists.
"""
import argparse
import json
import os

import numpy as np
import torch

from core import weights
from core.datasets import ROOT, SPLITS
from core.inference import arc as _arc
from core.inference.wan import generate_video
from core.models.wan_pipeline import WanWidthConcatImageToVideoPipeline
from core.models.wan_transformer import WanTransformer3DModel_GGA

EXO_W, EGO_W, H = 784, 448, 448


def find_condition(cond_root, kind, clip, split=None):
    """<cond_root>/<kind>/<split>/<clip>.<ext>; without a split, every known split is searched."""
    ext = "conf.npy" if kind == "conf" else "fpix.npy"
    for s in ([split] if split else list(SPLITS)):
        p = os.path.join(cond_root, kind, s, f"{clip}.{ext}")
        if os.path.exists(p):
            return p, s
    raise FileNotFoundError(f"{clip}.{ext} not found under {cond_root}/{kind}/ - "
                            f"run tools/precompute.py --split <split>")


class LegoPipeline(WanWidthConcatImageToVideoPipeline):
    """Conditioning latent = [exo clean latent | synthesizer latent]. Set `synth_latent` per clip."""

    synth_latent = None   # [1,16,13,56,56] float32, Wan-VAE normalised space

    def prepare_latents(self, *a, **kw):
        latents, cond_pack, widths = super().prepare_latents(*a, **kw)
        fl = self.synth_latent.to(cond_pack.device, cond_pack.dtype)
        # cond_pack = [mask 4ch | cond 16ch]; replace the last 16 channels' ego columns (56 of 154)
        cond_pack[:, -fl.shape[1]:, :, :, -fl.shape[-1]:] = fl
        return latents, cond_pack, widths


def load_pipeline(model_path, lora_path, device="cuda"):
    from transformers import CLIPVisionModel
    model_path = weights.ensure_wan(model_path)        # downloaded on first use if the default is empty
    lora = os.path.abspath(weights.ensure_lora(lora_path))
    dtype = torch.bfloat16
    transformer = WanTransformer3DModel_GGA.from_pretrained(os.path.join(model_path, "transformer"), torch_dtype=dtype)
    image_encoder = CLIPVisionModel.from_pretrained(model_path, subfolder="image_encoder", torch_dtype=torch.float32)
    pipe = LegoPipeline.from_pretrained(model_path, image_encoder=image_encoder, transformer=transformer, torch_dtype=dtype)
    print(f"[lego] loading LoRA from {lora}", flush=True)
    pipe.load_lora_weights(os.path.dirname(lora), weight_name=os.path.basename(lora))
    pipe.fuse_lora(components=["transformer"], lora_scale=1.0)
    return pipe.to(device)


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with open(args.meta_data_file, encoding="utf-8") as fh:
        meta = json.load(fh)["test_datasets"]
    pipe = load_pipeline(args.model_path, args.lora_path)
    cfg = None if args.no_arc else _arc.ArcConfig(w=args.arc_w, pow=args.arc_pow, tau=args.arc_tau,
                                                  s1=args.arc_s1, mode=args.arc_mode)
    proxy = _arc.install(pipe, cfg) if cfg else None
    print(f"[lego] conditions from {args.conditions}" + (f" (split {args.split})" if args.split else "")
          + f"  ARC {'off' if cfg is None else 'on'}", flush=True)

    idx_list = {int(x) for x in args.idx_list.split(",") if x} if args.idx_list else None
    os.makedirs(args.out, exist_ok=True)
    for i, entry in enumerate(meta):
        if args.idx != -1 and i != args.idx:
            continue
        if idx_list is not None and i not in idx_list:
            continue
        if i < args.start_idx or i >= args.end_idx:
            continue
        clip = entry["exo_path"].split("/")[-2]
        output_path = os.path.join(args.out, f"{clip}.mp4")
        if os.path.exists(output_path) and not args.overwrite:
            print(f"[skip existing] {clip}", flush=True)
            continue

        lat_path, split = find_condition(args.conditions, "grayconf", clip, args.split or None)
        pipe.synth_latent = torch.from_numpy(np.ascontiguousarray(np.load(lat_path).astype(np.float32)))[None]
        if proxy is not None:
            proxy.arm(clip, *_arc.load_signals(args.conditions, split, clip))

        print(f"\n[{i}] {clip}", flush=True)
        generate_video(
            prompt=entry["prompt"],
            exo_video_path=str(entry["exo_path"]),
            output_path=output_path,
            num_frames=args.num_frames,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
            fps=30,
            pipe=pipe,
        )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LEGO inference: exocentric video -> egocentric video.")
    p.add_argument("--model_path", default=str(weights.WAN_DIR),
                   help="Wan2.1-I2V-14B-480P-Diffusers directory (downloaded if the default is empty)")
    p.add_argument("--lora_path", default=str(weights.LORA),
                   help="generator LoRA .safetensors (downloaded if the default is missing)")
    p.add_argument("--meta_data_file", default=f"{ROOT}/dataset/val/unseen/meta_infer.json",
                   help="EgoX-format test_datasets json (eval.py infer-meta --set <split>)")
    p.add_argument("--conditions", default=f"{ROOT}/data/conditions", help="tools/precompute.py output root")
    p.add_argument("--split", default="", choices=[""] + list(SPLITS),
                   help="split the clips belong to (default: search all splits under --conditions)")
    p.add_argument("--out", required=True)
    p.add_argument("--idx", type=int, default=-1, help="only this entry")
    p.add_argument("--idx_list", type=str, default="", help="comma-separated entry indices")
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=10**9)
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    g = p.add_argument_group("ARC (paper setting by default)")
    g.add_argument("--no_arc", action="store_true", help="conditioning only, no ARC")
    g.add_argument("--arc_w", type=float, default=1.0)
    g.add_argument("--arc_pow", type=float, default=2.0)
    g.add_argument("--arc_tau", type=float, default=0.0)
    g.add_argument("--arc_s1", type=float, default=0.8)
    g.add_argument("--arc_mode", default="x0", choices=["x0", "eps"])
    return p.parse_args(argv)

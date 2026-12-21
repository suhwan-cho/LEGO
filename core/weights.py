"""Where the weights live, and fetching the missing ones from the Hugging Face Hub.

    checkpoints/lego/synthesizer.pt                               view synthesizer F       suhwan-cho/lego
    checkpoints/lego/dit_lora.safetensors                         generator LoRA           suhwan-cho/lego
    checkpoints/pretrained_model/Wan2.1-I2V-14B-480P-Diffusers/   base video model, 85 GB  Wan-AI/...

infer.py, tools/precompute.py and eval.py resolve their weights through the `ensure_*` functions:
a path that exists is used as it is; if a default location is empty the weights are downloaded
there (resumable). A path given on the command line is never downloaded to: if it does not
exist the run stops with an error. `python -m core.weights` fetches everything up front.
"""
import argparse
import re
from pathlib import Path

from core.datasets import ROOT

LEGO_REPO = "suhwan-cho/lego"
WAN_REPO = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"

SYNTHESIZER = ROOT / "checkpoints" / "lego" / "synthesizer.pt"
LORA = ROOT / "checkpoints" / "lego" / "dit_lora.safetensors"
WAN_DIR = ROOT / "checkpoints" / "pretrained_model" / "Wan2.1-I2V-14B-480P-Diffusers"
# the folders of the diffusers pipeline; the ones marked True hold safetensors weights
WAN_PARTS = {"transformer": True, "text_encoder": True, "image_encoder": True, "vae": True,
             "tokenizer": False, "image_processor": False, "scheduler": False}


def _log(msg):
    print(f"[weights] {msg}", flush=True)


def _is_default(path, default):
    return Path(path).expanduser().resolve() == Path(default).resolve()


def _missing(path, default, what):
    return FileNotFoundError(
        f"{what} not found at {path}. Leave the option at its default to have it downloaded to {default}, "
        f"or run `python -m core.weights`.")


def _lego_file(path, default, filename, what):
    """One file of LEGO_REPO: `path` if it exists, else downloaded to the default location."""
    path = Path(path).expanduser()
    if path.is_file():
        return str(path)
    if not _is_default(path, default):
        raise _missing(path, default, what)
    from huggingface_hub import hf_hub_download
    _log(f"{what} not found at {path}: downloading {LEGO_REPO}/{filename}")
    got = hf_hub_download(LEGO_REPO, filename, local_dir=str(ROOT / "checkpoints" / "lego"))
    assert Path(got).resolve() == Path(default).resolve(), (got, default)
    return str(default)


def ensure_synthesizer(path=SYNTHESIZER):
    """Path of the view synthesizer checkpoint."""
    return _lego_file(path, SYNTHESIZER, "synthesizer.pt", "view synthesizer")


def ensure_lora(path=LORA):
    """Path of the generator LoRA (.safetensors). A directory is accepted as well: the file is
    looked up inside it (dit_lora.safetensors, or diffusers' pytorch_lora_weights.safetensors)."""
    path = Path(path).expanduser()
    if path.is_dir():
        for name in (LORA.name, "pytorch_lora_weights.safetensors"):
            if (path / name).is_file():
                return str(path / name)
        path = path / LORA.name
    return _lego_file(path, LORA, LORA.name, "generator LoRA")


def _part_complete(d, has_weights):
    """A pipeline folder counts as complete if it has files, its weights, and every shard of a sharded set."""
    names = [p.name for p in d.iterdir() if p.is_file()] if d.is_dir() else []
    if not names or (has_weights and not any(n.endswith(".safetensors") for n in names)):
        return False
    for n in names:
        m = re.search(r"-(\d{5})-of-(\d{5})\.safetensors$", n)
        if m and any(n.replace(m.group(0), f"-{i:05d}-of-{m.group(2)}.safetensors") not in names
                     for i in range(1, int(m.group(2)) + 1)):
            return False
    return True


def ensure_wan(path=WAN_DIR, parts=None):
    """Directory of the Wan2.1-I2V-14B-480P diffusers model. `parts` limits the check and the
    download to some folders (tools/precompute.py only needs the VAE)."""
    path = Path(path).expanduser()
    parts = list(parts or WAN_PARTS)
    interrupted = any((path / ".cache" / "huggingface" / "download").rglob("*.incomplete"))
    need = [p for p in parts if interrupted or not _part_complete(path / p, WAN_PARTS[p])]
    if not (path / "model_index.json").is_file():
        need = need or parts[:1]
    if not need:
        return str(path)
    if not _is_default(path, WAN_DIR):
        raise _missing(path, WAN_DIR, f"Wan2.1-I2V-14B-480P ({', '.join(need)})")
    from huggingface_hub import snapshot_download
    size = "85 GB" if len(need) == len(WAN_PARTS) else ", ".join(need)
    _log(f"base video model not complete at {path}: downloading {WAN_REPO} ({size})")
    snapshot_download(WAN_REPO, local_dir=str(path),
                      allow_patterns=["model_index.json"] + [f"{p}/*" for p in need])
    bad = [p for p in need if not _part_complete(path / p, WAN_PARTS[p])]
    if bad:
        raise RuntimeError(f"download of {WAN_REPO} incomplete ({', '.join(bad)}); run the command again to resume")
    return str(path)


def main():
    ap = argparse.ArgumentParser(description="Download the missing weights to checkpoints/ (see the module docstring).")
    ap.add_argument("what", nargs="*", default=["synthesizer", "lora", "wan"],
                    help="any of: synthesizer, lora, wan, vae (the Wan VAE only); default: synthesizer lora wan")
    for w in ap.parse_args().what:
        if w not in ("synthesizer", "lora", "wan", "vae"):
            ap.error(f"unknown item {w!r}")
        got = {"synthesizer": ensure_synthesizer, "lora": ensure_lora, "wan": ensure_wan,
               "vae": lambda: ensure_wan(parts=["vae"])}[w]()
        _log(f"{w}: {got}")


if __name__ == "__main__":
    main()

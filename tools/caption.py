"""Captions for the text prompt of the generator, with Qwen2.5-VL (open weights, runs locally).

The prompts shipped with the Ego-Exo4D recipes (`dataset/val/{seen,unseen}/meta_with_uid.json`) are the
GPT-4o captions released by EgoX and are reused as they are. Every clip we captioned ourselves
(EgoHumans, EgoBody, Nymeria, in-the-wild videos) uses this script: the same system prompt and the
same two-block `[Exo view] / [Ego view]` output format, with 8 evenly spaced exo frames as input
and the length matched to the Ego-Exo4D prompt distribution (target 2,600-3,600 characters).

    python tools/caption.py --split egohumans                          # fills `prompt` in the split's meta
    for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python tools/caption.py --split egohumans \
        --shard $i --num_shards 4 & done; wait; python tools/caption.py --split egohumans --merge

Each caption is first written to <split>/captions/<clip>.txt (resumable); --merge writes them into
meta_with_uid.json. A different meta file can be given with --meta (e.g. one produced for your own
videos, see docs/DATA.md).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root, for `core`

import argparse
import json
import os
import re

import cv2
import numpy as np
import torch

from core.datasets import SPLITS, load_meta, localize, split_dir

cv2.setNumThreads(1)
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
N_SAMPLE = 8
TGT_LO, TGT_HI = 2600, 3600

# The system prompt of the EgoX captioning pipeline (GPT-4o), reused verbatim for Qwen.
SYSTEM_PROMPT = (
    "You are a hyper-realistic scene reconstruction AI. Your task is to analyze a sequence of video frames "
    "provided in chronological order and produce a comprehensive, two-part analysis: a static scene overview "
    "followed by a dynamic, frame-by-frame action breakdown. Your guiding principle is **strict objectivity**."
    "\n\n"
    "--- MISSION PROTOCOL ---"
    "\n\n"
    "**Phase 1: Scene Establishment**\n"
    "First, analyze all provided frames to establish a detailed, static description of the physical environment. "
    "Detail the surfaces (walls, floors), furniture, and all unmoving background items. This is your 'establishing shot'."
    "\n\n"
    "**Phase 2: Action Transition Analysis**\n"
    "After establishing the scene, provide a detailed description of the action progression and transitions observed across the sequence. "
    "Focus on how actions evolve, change, and flow from one moment to the next, maintaining awareness of the overall context established in Phase 1."
    "\n\n"
    "--- CRITICAL DIRECTIVES ---"
    "\n\n"
    "**1. Exhaustive Object Inventory: THIS IS YOUR MOST IMPORTANT TASK.**\n"
    "You must meticulously identify and catalog EVERY visible item.\n"
    "- **NO GENERIC TERMS**: Do not use vague words like 'tool', 'box', 'utensil', or 'device'.\n"
    "- **BE SPECIFIC**: Use precise names (e.g., 'smartphone', 'coffee mug', 'wooden spoon', 'cutting board', 'refrigerator', "
    "'laptop computer', 'ceramic bowl', 'stainless steel knife').\n"
    "- **DESCRIBE PROPERTIES**: Include colors, materials, textures, and positions (e.g., 'a blue ceramic mug on a granite countertop')."
    "\n\n"
    "**2. Focus on Hand-Object Interaction: THE ACTION'S CORE.**\n"
    "**- For the `[Exo view]`, your primary narrative focus MUST be the person's hands.** Describe their precise posture, movement, and interaction with objects (e.g., 'the person's right hand grasps the knife handle,' 'the left hand's fingertips stabilize the tomato').\n"
    "- Every action description should revolve around what the hands are doing."
    "\n\n"
    "**3. Strict Objectivity: DESCRIBE, DO NOT INTERPRET.**\n"
    "- **AVOID JUDGMENT**: Do not use subjective or abstract adjectives (e.g., AVOID 'modern', 'beautiful', 'cluttered', 'well-lit'). "
    "Describe only physical, measurable attributes."
    "\n\n"
    "**3. Transition-Focused Analysis**\n"
    "- Analyze the sequence as a continuous flow of actions\n"
    "- Describe how movements and interactions transition and evolve\n"
    "- Focus on the progression and changes rather than individual frame descriptions\n"
    "- Maintain narrative continuity throughout the sequence"
    "\n\n"
    "--- OUTPUT STRUCTURE ---"
    "\n\n"
    "You MUST follow this exact two-block format:"
    "\n\n"
    "[Exo view]\n"
    "**Scene Overview:**\n"
    "<Detailed description of the static background environment from the third-person perspective. List all background objects.>\n"
    "\n"
    "**Action Analysis:**\n"
    "<Describe the progression of actions and transitions observed throughout the sequence. Focus on how movements evolve, "
    "interactions change, and the flow of activities from beginning to end. Describe the continuous narrative of what is happening.>\n"
    "\n\n"
    "[Ego view]\n"
    "**Scene Overview:**\n"
    "<<Detailed description of the environment as it would appear from the subject’s first-person perspective. Anchor every observation in the exocentric evidence.>\n"
    "\n"
    "**Action Analysis:**\n"
    "<Describe the progression of actions and transitions observed throughout the sequence (or the current action for a single image) from the inferred subject’s viewpoint. Focus on how the subject's hands, any held objects, and the surrounding scene would appear, and how the scene evolves from moment to moment.>"
)

USER_PROMPT = ("Analyze these {n} frames, given in chronological order, from a third-person (exocentric) camera. "
               "A person in the scene wears a head-mounted camera; infer their first-person view. "
               "Follow the OUTPUT STRUCTURE exactly: the two blocks [Exo view] and [Ego view], each with "
               "**Scene Overview:** and **Action Analysis:**. Write about 450-550 words in total.")


def sample_frames(path, n=N_SAMPLE):
    """n evenly spaced RGB frames of a video."""
    cap = cv2.VideoCapture(path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 49
    idx = set(np.linspace(0, tot - 1, n).round().astype(int).tolist())
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in idx:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return out


def trim(txt):
    """Cut at a sentence boundary below the length ceiling (the two-block structure is kept)."""
    if len(txt) <= TGT_HI:
        return txt
    cut = txt[:TGT_HI]
    m = max(cut.rfind(". "), cut.rfind(".\n"))
    return (cut[:m + 1] if m > TGT_LO else cut).rstrip()


def caption_one(proc, model, imgs, device="cuda"):
    from PIL import Image
    pil = [Image.fromarray(im) for im in imgs]
    msg = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
           {"role": "user", "content": [{"type": "image", "image": im} for im in pil]
            + [{"type": "text", "text": USER_PROMPT.format(n=len(pil))}]}]
    text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=1100, do_sample=False, temperature=None, top_p=None, top_k=None)
    out = proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    if len(out) < TGT_LO:                                   # too short: one continuation turn
        msg2 = msg + [{"role": "assistant", "content": [{"type": "text", "text": out}]},
                      {"role": "user", "content": [{"type": "text", "text":
                       "Continue the [Ego view] block with more specific object and hand detail. "
                       "Do not repeat what you already wrote."}]}]
        t2 = proc.apply_chat_template(msg2, tokenize=False, add_generation_prompt=True)
        i2 = proc(text=[t2], images=pil, return_tensors="pt").to(device)
        with torch.no_grad():
            g2 = model.generate(**i2, max_new_tokens=500, do_sample=False, temperature=None, top_p=None, top_k=None)
        out += " " + proc.batch_decode(g2[:, i2.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    return trim(re.sub(r"\n{3,}", "\n\n", out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(SPLITS), help="caption the clips of this split")
    ap.add_argument("--meta", default="", help="a meta_with_uid.json to caption instead of a split")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--only", default="", help="comma-separated clip names")
    ap.add_argument("--overwrite", action="store_true", help="re-caption clips that already have a prompt")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="only write captions/<clip>.txt into the meta")
    a = ap.parse_args()
    if not a.split and not a.meta:
        ap.error("give --split or --meta")

    meta_path = a.meta or str(split_dir(a.split) / "meta_with_uid.json")
    base = os.path.dirname(os.path.abspath(meta_path))
    capd = os.path.join(base, "captions")
    os.makedirs(capd, exist_ok=True)
    meta = load_meta(a.split) if a.split else json.load(open(meta_path))

    if a.merge:
        n, L = 0, []
        for k in meta:
            p = os.path.join(capd, f"{k}.txt")
            if os.path.exists(p):
                meta[k]["prompt"] = open(p).read()
                L.append(len(meta[k]["prompt"]))
                n += 1
        json.dump(meta, open(meta_path, "w"), indent=1)
        L = np.array(L) if L else np.array([0])
        print(f"merged {n}/{len(meta)} captions into {meta_path} | length median {int(np.median(L))} "
              f"range {L.min()}-{L.max()} (Ego-Exo4D unseen median: 2978)")
        return

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    dev = "cuda"
    proc = AutoProcessor.from_pretrained(a.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map=dev).eval()
    keys = sorted(meta)
    if a.only:
        keys = [k for k in keys if k in set(a.only.split(","))]
    todo = [k for i, k in enumerate(keys) if i % a.num_shards == a.shard]
    print(f"[caption shard {a.shard}/{a.num_shards}] {len(todo)} clips | {a.model}", flush=True)

    ok = skip = fail = 0
    for clip in todo:
        dst = os.path.join(capd, f"{clip}.txt")
        have = os.path.exists(dst) and len(open(dst).read()) >= TGT_LO
        if not a.overwrite and (have or len(meta[clip].get("prompt", "")) >= TGT_LO):
            skip += 1
            continue
        try:
            e = meta[clip]
            exo = localize(e, a.split, clip)["exo_video_path"] if a.split else e.get("exo_video_path") or e["exo_path"]
            if not os.path.isabs(exo):
                exo = os.path.join(base, exo)
            out = caption_one(proc, model, sample_frames(exo), dev)
            open(dst + ".tmp", "w").write(out)
            os.replace(dst + ".tmp", dst)
            ok += 1
        except Exception as ex:
            fail += 1
            print(f"FAIL {clip}: {type(ex).__name__}: {ex}", flush=True)
        if (ok + skip) % 10 == 0:
            print(f"  ok {ok} skip {skip} fail {fail}", flush=True)
    print(f"DONE ok {ok} skip {skip} fail {fail} -> {capd} (run --merge to write the meta)", flush=True)


if __name__ == "__main__":
    main()

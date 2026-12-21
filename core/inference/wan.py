"""One generation call on the width-concatenated [exo | ego] canvas."""
import numpy as np
import torch
from diffusers.utils import load_video
from PIL import Image

EXO_W, EGO_W, H = 784, 448, 448


def generate_video(prompt, exo_video_path, output_path, pipe, num_frames=49, num_inference_steps=50,
                   guidance_scale=5.0, seed=42, fps=30):
    """Generate the egocentric video for one exocentric clip and save the full canvas as mp4.

    The pipeline's ego conditioning slot is filled by `LegoPipeline.prepare_latents` (the
    synthesizer latent), so the ego-side input image only fixes the canvas size: a neutral
    gray placeholder is passed."""
    exo_video = [img.resize((EXO_W, H)) for img in load_video(video=exo_video_path)]
    ego_placeholder = [Image.new("RGB", (EGO_W, H), (128, 128, 128))] * num_frames

    frames = pipe(
        height=H,
        width=EXO_W + EGO_W,
        prompt=prompt,
        exo_video=exo_video,
        ego_prior_video=ego_placeholder,
        num_videos_per_prompt=1,
        num_inference_steps=num_inference_steps,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        generator=torch.Generator().manual_seed(seed),
    ).frames[0]

    import imageio
    imageio.mimsave(output_path, np.clip(frames * 255, 0, 255).astype(np.uint8), fps=fps)
    print(f"Video saved to: {output_path}", flush=True)
    return frames

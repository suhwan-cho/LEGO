"""Pluecker ray maps for the view synthesizer.

No 3D scene operations happen here. Rays are a *camera* property (a direction and a moment per
pixel), the same conditioning format as LVSM (arXiv:2410.17242); the geometry between the two
views is learned by the transformer.

Camera models
  * exo: pinhole. The meta's `camera_intrinsics` is given at the native sensor resolution with a
    centred principal point and is rescaled to the 784x448 video by `exo_pinhole_K`.
  * ego: a fisheye whose model depends on the dataset (`ego_rays` dispatches on the meta keys):
      - Ego-Exo4D: Aria FisheyeRadTanThinPrism read from the take's `online_calibration.jsonl`
        (per-take), inverted with a Newton iteration on the Kannala-Brandt polynomial. The
        renderer convention of the benchmark rotates the optical frame by 90 degrees; that
        rotation is undone here so the ray field matches the per-frame `ego_extrinsics`.
      - EgoHumans, Nymeria: the pack's `fisheye624` parameters on the upright 448 grid.
      - EgoBody: an equidistant fisheye with the meta's `fisheye_fx`, `fisheye_fy`.

Pluecker embedding per pixel: [d, o x d] (6 channels) with o the camera centre and d the unit ray
direction, expressed in the CANONICAL frame, i.e. the clip's exo camera frame (`relative_w2c`).
Exo moments are therefore identically zero and ego moments carry the metric exo->ego offset,
divided by MOMENT_SCALE (median exo->ego distance ~2.3 m) so they sit at O(1). Metric scale is
kept on purpose: the data is consistently metric, so LVSM's per-scene rescale would lose signal.
"""
import json
import os
from collections import OrderedDict

import numpy as np
import torch

IMG_EGO = 448
EXO_W, EXO_H = 784, 448
ARIA_ORIG = (2880, 2880)
MOMENT_SCALE = 2.5   # metres

# Aria camera-rgb distortion used when a take has no online calibration file.
DEFAULT_RADIAL = np.array([
    -0.02340373583137989, 0.09388021379709244, -0.06088035926222801,
    0.0053304750472307205, 0.003342868760228157, -0.0006356257363222539])
DEFAULT_TANGENTIAL = np.array([0.0005087381578050554, -0.0004747129278257489])
DEFAULT_THINPRISM = np.array([
    -0.0011330085108056664, -0.00025734835071489215,
    0.00009328465239377692, 0.00009424977179151028])


# --------------------------------------------------------------------------- #
# Aria (Ego-Exo4D)                                                            #
# --------------------------------------------------------------------------- #
def load_aria_calib(online_calibration_path, ego_intrinsics=None):
    """camera-rgb calibration -> (f, cx, cy, k[6], p[2], s[4]) at the 448 resolution.

    Falls back to the meta's `ego_intrinsics` with the default distortion when the calibration
    file is missing (the rays then differ slightly from the ones used in the paper)."""
    f = cx = cy = None
    k, p, s = DEFAULT_RADIAL, DEFAULT_TANGENTIAL, DEFAULT_THINPRISM
    if online_calibration_path and os.path.exists(online_calibration_path):
        with open(online_calibration_path) as fh:
            line = fh.readline()
        cal = json.loads(line)
        for cam in cal.get("CameraCalibrations", []):
            if cam.get("Label") == "camera-rgb":
                proj = cam.get("Projection", {})
                if proj.get("Name") == "FisheyeRadTanThinPrism":
                    q = proj["Params"]
                    f, cx, cy = q[0], q[1], q[2]
                    k = np.array(q[3:9]); p = np.array(q[9:11]); s = np.array(q[11:15])
                break
    if f is not None:
        sc = IMG_EGO / ARIA_ORIG[0]
        return f * sc, cx * sc, cy * sc, k, p, s
    if ego_intrinsics is None:
        raise ValueError("no Aria calibration file and no ego_intrinsics fallback")
    K = np.asarray(ego_intrinsics, dtype=np.float64)
    return K[0, 0], K[0, 2], K[1, 2], k, p, s


def _radial_forward(theta, k):
    th2 = theta * theta
    return theta * (1 + th2 * (k[0] + th2 * (k[1] + th2 * (k[2] + th2 * (k[3] + th2 * (k[4] + th2 * k[5]))))))


def _radial_inverse(theta_d, k, iters=8):
    """Newton inversion of theta_d = theta * (1 + k1 theta^2 + ...)."""
    theta = theta_d.copy()
    for _ in range(iters):
        th2 = theta * theta
        f = _radial_forward(theta, k) - theta_d
        df = 1 + th2 * (3 * k[0] + th2 * (5 * k[1] + th2 * (7 * k[2] + th2 * (9 * k[3] + th2 * (11 * k[4] + th2 * 13 * k[5])))))
        theta = theta - f / np.clip(df, 1e-6, None)
    return theta


def ego_camera_rays(calib, grid=IMG_EGO):
    """Per-pixel unit ray directions in the Aria ego CAMERA frame, [grid, grid, 3].

    Inverts the benchmark renderer's projection chain: pixel -> (a, b) -> remove thin-prism and
    tangential terms (two fixed-point steps, sub-0.1 px effects) -> theta by Newton -> undo the
    90-degree optical-axis rotation ((x, y)_proj = (-y, x))."""
    f, cx, cy, k, p, s = calib
    step = IMG_EGO / grid
    us = (np.arange(grid) + 0.5) * step
    vv, uu = np.meshgrid(us, us, indexing="ij")
    a = (uu - cx) / f
    b = (vv - cy) / f
    for _ in range(2):
        r2 = a * a + b * b
        ta = 2 * p[0] * a * b + p[1] * (r2 + 2 * a * a)
        tb = p[0] * (r2 + 2 * b * b) + 2 * p[1] * a * b
        sa = s[0] * r2 + s[1] * r2 * r2
        sb = s[2] * r2 + s[3] * r2 * r2
        a = (uu - cx) / f - ta - sa
        b = (vv - cy) / f - tb - sb
    theta_d = np.hypot(a, b)
    theta = _radial_inverse(theta_d.ravel(), k).reshape(theta_d.shape)
    scale = np.where(theta_d > 1e-9, np.sin(theta) / np.maximum(theta_d, 1e-9), 1.0)
    xp = a * scale
    yp = b * scale
    z = np.cos(theta)
    x = yp            # undo the renderer rotation: (x, y) = (y', -x')
    y = -xp
    d = np.stack([x, y, z], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


# --------------------------------------------------------------------------- #
# other ego cameras (transfer sets)                                           #
# --------------------------------------------------------------------------- #
def fisheye624_upright_rays(fish, grid=IMG_EGO):
    """EgoHumans / Nymeria: `fisheye624` = (f, cx, cy, k0..k5, ...) given for the upright 448
    frame that was padded to 784 wide when the pack was built (hence cx -= 168). Same radial
    model as Aria without the 90-degree rotation, on a grid flipped by 180 degrees: the pack
    builder assumed the opposite rotation direction, and the flip is what makes the predicted
    image motion agree with the ground truth."""
    f, cx, cy = float(fish[0]), float(fish[1]) - (EXO_W - IMG_EGO) // 2, float(fish[2])
    k = np.asarray(fish[3:9], dtype=np.float64)
    us = (grid - 0.5) - np.arange(grid)
    vv, uu = np.meshgrid(us, us, indexing="ij")
    a = (uu - cx) / f
    b = (vv - cy) / f
    theta_d = np.hypot(a, b)
    theta = _radial_inverse(theta_d.ravel(), k).reshape(theta_d.shape)
    sc = np.where(theta_d > 1e-9, np.sin(theta) / np.maximum(theta_d, 1e-9), 1.0)
    d = np.stack([a * sc, b * sc, np.cos(theta)], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def equidistant_rays(fx, fy, grid=IMG_EGO):
    """EgoBody: the clips were re-projected to an equidistant fisheye centred on the 448 canvas
    (`ego_model == "aria_fisheye"`); fx, fy are the meta's `fisheye_fx`, `fisheye_fy`."""
    c = grid / 2.0
    u = np.arange(grid) + 0.5
    vv, uu = np.meshgrid(u, u, indexing="ij")
    x = (uu - c) / fx
    y = (vv - c) / fy
    th = np.hypot(x, y)
    sc = np.where(th > 1e-9, np.sin(th) / np.maximum(th, 1e-9), 1.0)
    d = np.stack([x * sc, y * sc, np.cos(th)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


_ray_cache = OrderedDict()


def ego_rays(entry, clip_dir=None, data_dir=None):
    """Unit ego ray directions [448, 448, 3] for one clip, cached per camera.

    Dispatch on the meta entry:
      * `ego_model == "aria_fisheye"`      -> equidistant_rays (EgoBody)
      * `fisheye624` present               -> fisheye624_upright_rays (EgoHumans, Nymeria)
      * otherwise                          -> Aria calibration (Ego-Exo4D), looked up in
        <clip_dir>/online_calibration.jsonl (copied by tools/build_dataset.py), then in the raw
        download <data_dir>/takes/<take>/trajectory/, else the intrinsics fallback."""
    if entry.get("ego_model") == "aria_fisheye":
        key = ("equidistant", float(entry["fisheye_fx"]), float(entry["fisheye_fy"]))
        make = lambda: equidistant_rays(entry["fisheye_fx"], entry["fisheye_fy"])  # noqa: E731
    elif "fisheye624" in entry:
        key = ("fisheye624",) + tuple(round(float(x), 5) for x in entry["fisheye624"][:9])
        make = lambda: fisheye624_upright_rays(entry["fisheye624"])  # noqa: E731
    else:
        take = entry["take_name"].rsplit("_", 2)[0]
        cands = [os.path.join(clip_dir, "online_calibration.jsonl") if clip_dir else "",
                 os.path.join(data_dir, "takes", take, "trajectory", "online_calibration.jsonl") if data_dir else ""]
        calib_p = next((c for c in cands if c and os.path.exists(c)), "")
        key = ("aria", take, calib_p)
        make = lambda: ego_camera_rays(load_aria_calib(calib_p, entry.get("ego_intrinsics")))  # noqa: E731
    if key not in _ray_cache:
        _ray_cache[key] = make().astype(np.float32)
        if len(_ray_cache) > 64:
            _ray_cache.popitem(last=False)
    return _ray_cache[key]


# --------------------------------------------------------------------------- #
# exo pinhole and Pluecker embedding                                          #
# --------------------------------------------------------------------------- #
def exo_pinhole_K(native_K, w=EXO_W, h=EXO_H):
    """Meta `camera_intrinsics` (native resolution, centred principal point) -> K at video res."""
    K = np.asarray(native_K, dtype=np.float64)
    nat_w, nat_h = 2 * K[0, 2], 2 * K[1, 2]
    sc = h / nat_h
    dx, dy = (nat_w * sc - w) / 2.0, (nat_h * sc - h) / 2.0
    return np.array([[K[0, 0] * sc, 0, K[0, 2] * sc - dx],
                     [0, K[1, 1] * sc, K[1, 2] * sc - dy],
                     [0, 0, 1.0]])


def exo_camera_rays(K_video, w=EXO_W, h=EXO_H, grid_w=None, grid_h=None):
    """Per-pixel unit rays in the exo CAMERA frame, [gh, gw, 3]."""
    gw, gh = grid_w or w, grid_h or h
    us = (np.arange(gw) + 0.5) * (w / gw)
    vs = (np.arange(gh) + 0.5) * (h / gh)
    vv, uu = np.meshgrid(vs, us, indexing="ij")
    x = (uu - K_video[0, 2]) / K_video[0, 0]
    y = (vv - K_video[1, 2]) / K_video[1, 1]
    d = np.stack([x, y, np.ones_like(x)], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _pad44(E):
    """3x4 or 4x4 -> 4x4 homogeneous."""
    E = np.asarray(E, dtype=np.float64)
    if E.shape == (4, 4):
        return E
    out = np.eye(4)
    out[:3, :4] = E[:3, :4]
    return out


def relative_w2c(E, E_ref):
    """Re-express a world->camera extrinsic in the canonical frame of E_ref (also world->camera):
    E' = E @ inv(E_ref), so relative_w2c(E_ref, E_ref) = I (the reference camera is the origin)."""
    return _pad44(E) @ np.linalg.inv(_pad44(E_ref))


def pluecker(rays_cam, w2c):
    """Camera-frame rays + world->camera extrinsic -> [H, W, 6] Pluecker map (float32 torch):
    [direction, centre x direction / MOMENT_SCALE]. Pass the extrinsic through relative_w2c()
    first so that the frame is canonical."""
    E = _pad44(w2c)
    R, t = E[:3, :3], E[:3, 3]
    C = -R.T @ t
    d_world = rays_cam @ R
    m = np.cross(np.broadcast_to(C, d_world.shape), d_world) / MOMENT_SCALE
    return torch.from_numpy(np.concatenate([d_world, m], axis=-1).astype(np.float32))


def resize_pluecker(pl_chw, size):
    """[6, H, W] (d, m) -> bilinear resize and re-normalisation (d to unit length, m by the same
    factor), the convention used whenever RGB and rays are resized together."""
    pl = torch.nn.functional.interpolate(pl_chw[None], size=size, mode="bilinear", align_corners=False)[0]
    d, m = pl[:3], pl[3:]
    n = d.norm(dim=0, keepdim=True).clamp(1e-8)
    return torch.cat([d / n, m / n], dim=0)


def exo_pluecker_for(entry, h, w):
    """Exo Pluecker map [EXO_H, EXO_W, 6] in the canonical (exo) frame for a video of size h x w."""
    pl = pluecker(exo_camera_rays(exo_pinhole_K(entry["camera_intrinsics"], w=w, h=h), w=w, h=h)
                  .astype(np.float32), np.eye(4))
    if (h, w) != (EXO_H, EXO_W):
        pl = resize_pluecker(pl.permute(2, 0, 1), (EXO_H, EXO_W)).permute(1, 2, 0)
    return pl

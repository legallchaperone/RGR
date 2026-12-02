"""Numerical equivalence: the trainer's quadmask->VAE path vs VOID's train path."""
import os
CFV_DATA = os.environ.get("CFV_DATA", "data")
import sys

import numpy as np
import torch

VIDEOX_ROOT = f"{CFV_DATA}/void-model"
GEN_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VIDEOX_ROOT)
sys.path.insert(0, os.path.join(GEN_PKG, "training"))

MODEL_DIR = f"{CFV_DATA}/void-assets/CogVideoX-Fun-V1.5-5b-InP"
UNIT = (f"{CFV_DATA}/e2w-data/kubric_cf_v2/e2w_synth/train/"
        "kubric_cf_v2_00011_rm_collision_ball")
N_FRAMES = 9  # 4n+1 -> 3 latent frames


def disk_gray_from_quadmask(quad):
    """(F,4,H,W) uint8 {0,255} -> single-channel disk-convention gray."""
    ch0, ch1, ch2 = (quad[:, i] > 127 for i in range(3))
    gray = np.full(ch0.shape, 255, dtype=np.float32)
    gray[ch2] = 127.0
    gray[ch1] = 63.0
    gray[ch0] = 0.0
    return gray  # (F,H,W)


def void_train_path_mask(gray_disk):
    """Replicate VOID's train-path mask processing."""
    m = 255.0 - gray_disk
    q = np.empty_like(m)
    q[m <= 31] = 0
    q[(m > 31) & (m <= 95)] = 63
    q[(m > 95) & (m <= 191)] = 127
    q[m > 191] = 255
    mask = torch.from_numpy(q).float() / 255.0
    mask = 1.0 - mask
    return mask[:, None]                                 # (F,1,H,W) in [0,1]


def test_mask_vae_equivalence():
    from train_2a_real import load_unit

    quad = np.load(f"{UNIT}/masks/quadmask.npy")[:N_FRAMES]
    ch0, ch1, ch2 = (quad[:, i] > 127 for i in range(3))
    keep = ~(ch0 | ch1 | ch2)
    assert ch0.any() and ch1.any() and ch2.any() and keep.any(), \
        "test unit must contain all four regions"

    gray_void = void_train_path_mask(disk_gray_from_quadmask(quad))

    row = {"unit_dir": UNIT, "name": os.path.basename(UNIT)}
    c = load_unit(row)
    assert c is not None, "test unit lost its h_edit.npy"
    gray_ours = c["gray"][:N_FRAMES]

    for name, region, want in (
            ("primary", ch0, 0.0), ("overlap", ch1, 0.0),
            ("affected", ch2, 128.0 / 255.0), ("keep", keep, 1.0)):
        for tag, g in (("void", gray_void), ("ours", gray_ours)):
            vals = torch.unique(g[:, 0][torch.from_numpy(region)])
            assert len(vals) == 1 and abs(float(vals[0]) - want) < 1e-6, \
                f"{tag} {name}: got {vals.tolist()}, want {want}"
    # 1-ulp fp32 gap allowed
    pmax = float((gray_void - gray_ours).abs().max())
    assert pmax < 1e-6, f"pixel-space masks differ: max|a-b|={pmax}"
    print("pixel-space table OK: primary=0.0 overlap=0.0 "
          f"affected={128/255:.6f} keep=1.0")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    from videox_fun.models import AutoencoderKLCogVideoX
    vae = AutoencoderKLCogVideoX.from_pretrained(
        MODEL_DIR, subfolder="vae").to(device, torch.float32)
    vae.requires_grad_(False)
    sf = vae.config.scaling_factor

    def encode(g):  # (F,1,H,W) -> latents
        with torch.no_grad():
            x = g.repeat(1, 3, 1, 1)[None].permute(0, 2, 1, 3, 4).to(device)
            return vae.encode(x)[0].mode() * sf

    la = encode(gray_void)
    lb = encode(gray_ours)
    diff = float((la - lb).abs().max())
    assert diff < 1e-5, f"mask VAE latents differ: max|a-b|={diff}"
    print(f"latent equivalence OK: max|a-b|={diff:.3e} shape={tuple(la.shape)}")


if __name__ == "__main__":
    test_mask_vae_equivalence()
    print("PASS")

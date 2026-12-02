"""Stage II: train the zero-init edit attn2 with a frozen reasoner (cached h_edit) and oracle quadmasks."""
import argparse
import hashlib
import json
import os
CFV_DATA = os.environ.get("CFV_DATA", "data")
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

VIDEOX_ROOT = f"{CFV_DATA}/void-model"
GEN_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VIDEOX_ROOT)
sys.path.insert(0, GEN_PKG)

from patches.cogvideox_edit_attn import patch_transformer  # noqa: E402

MODEL_DIR = f"{CFV_DATA}/void-assets/CogVideoX-Fun-V1.5-5b-InP"
VOID_PASS1 = f"{CFV_DATA}/void-assets/void_pass1.safetensors"
MANIFEST = f"{CFV_DATA}/e2w-data/kubric_cf_v2/e2w_synth/manifest.jsonl"
HEDIT_ROOT = f"{CFV_DATA}/e2w-data/kubric_cf_v2/hedit"
OUT_DIR = f"{CFV_DATA}/e2w-data/kubric_cf_v2/stage2a_real/run2"
STAGE1_CFG = os.environ.get("STAGE1_CFG", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "localization", "e2w_localization",
    "training", "configs", "sa2va_qwen7b_stage1_dualfork_v5_fixedmevis.py"))
STAGE1_DIR = f"{CFV_DATA}/e2w-data/sa2va_stage1_runs/dualfork_v5"
STAGE1_PTH = os.environ.get("STAGE1_PTH") or (
    open(f"{STAGE1_DIR}/last_checkpoint").read().strip()
    if os.path.exists(f"{STAGE1_DIR}/last_checkpoint") else f"{STAGE1_DIR}/last_checkpoint")

HEDIT_DIM = 3584
EDIT_COND_DIM = 4096
CH2_WEIGHT = 20.0
ATTN_HEADS = 16
ATTN_DIM_HEAD = 64
LORA_RANK = 32
LORA_ALPHA = 32.0

SMOKE_SCENES = ("kubric_cf_v2_00000", "kubric_cf_v2_00001", "kubric_cf_v2_00002")

TINY_CH2_SCENES = (
    "kubric_cf_v2_00026",
    "kubric_cf_v2_00052",
    "kubric_cf_v2_00065",
)
FORCED_HEDIT_SCENES = (
    "kubric_cf_v2_00035",
)
EXCLUDE_SCENES = SMOKE_SCENES + TINY_CH2_SCENES + FORCED_HEDIT_SCENES


def file_sha(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_commit():
    return subprocess.run(
        ["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip()


def git_dirty():
    return bool(subprocess.run(
        ["git", "-C", os.path.dirname(os.path.abspath(__file__)), "status",
         "--porcelain"], capture_output=True, text=True).stdout.strip())


def unit_shas(row, hedit_root=HEDIT_ROOT, n=16):
    """Per-unit content hashes of every training input."""
    u, name = row["unit_dir"], row["name"]
    return {
        "input": file_sha(f"{u}/input_video.mp4")[:n],
        "target": file_sha(f"{u}/target_video.mp4")[:n],
        "quadmask": file_sha(f"{u}/masks/quadmask.npy")[:n],
        "prompt": file_sha(f"{u}/prompt.txt")[:n],
        "h_edit": file_sha(f"{hedit_root}/{name}/h_edit.npy")[:n],
    }


def read_video(path):
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    v = torch.from_numpy(np.stack(frames)).float() / 127.5 - 1.0  # (F,H,W,C)
    return v.permute(0, 3, 1, 2)  # (F,C,H,W)


def load_manifest(path, split=None, exclude=(), exclude_scenes=(), only=()):
    """Rows from manifest.jsonl; unit name = basename(unit_dir)."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    out = []
    for r in rows:
        r["name"] = os.path.basename(r["unit_dir"])
        if split is not None and r.get("split") != split:
            continue
        if r["sample_id"] in exclude_scenes:
            continue
        if r["name"] in exclude:
            continue
        if only and r["name"] not in only:
            continue
        out.append(r)
    return out


def load_unit(row, hedit_root=HEDIT_ROOT):
    """Pixel-space tensors for one manifest row; gray: keep=1, affected=128/255, remove=0."""
    u, name = row["unit_dir"], row["name"]
    hpath = f"{hedit_root}/{name}/h_edit.npy"
    if not os.path.exists(hpath):
        raise FileNotFoundError(
            f"{name}: missing {hpath}; run precompute_hedit_v2.py first")
    target = read_video(f"{u}/target_video.mp4")
    source = read_video(f"{u}/input_video.mp4")
    qm = np.load(f"{u}/masks/quadmask.npy")  # (F,4,H,W) uint8 {0,255}
    ch0, ch1, ch2 = (qm[:, i] > 127 for i in range(3))
    gray = np.ones(ch0.shape, dtype=np.float32)
    gray[ch2] = 128.0 / 255.0
    gray[ch0 | ch1] = 0.0
    gray = torch.from_numpy(gray)[:, None]  # (F,1,H,W) in [0,1]
    ch2w = torch.from_numpy(ch2.astype(np.float32))[:, None]
    ch01 = torch.from_numpy((ch0 | ch1).astype(np.float32))[:, None]
    prompt = open(f"{u}/prompt.txt").read().strip()
    h_edit = torch.from_numpy(np.load(hpath)).float()  # (K, 3584) RAW
    T = min(target.shape[0], source.shape[0], gray.shape[0])
    return {"name": name, "row": row, "target": target[:T], "source": source[:T],
            "gray": gray[:T], "ch2": ch2w[:T], "ch01": ch01[:T],
            "prompt": prompt, "h_edit": h_edit}


def clip_unit_for_patch_t(c, p_t, vae_t=4):
    """Drop trailing frames so latent frames ((T-1)//4+1) divide patch_size_t."""
    if not p_t:
        return c
    T = c["target"].shape[0]
    extra = (((T - 1) // vae_t) + 1) % p_t
    if extra:
        T -= extra * vae_t
        for k in ("target", "source", "gray", "ch2", "ch01"):
            c[k] = c[k][:T]
    return c


def compute_hedit_mean(units):
    return torch.cat([u["h_edit"] for u in units], dim=0).mean(dim=0)  # (3584,)


def build_edit_fcs():
    # must stay non-zero init: attn2.to_out is already zero-init
    return torch.nn.Sequential(
        torch.nn.Linear(HEDIT_DIM, HEDIT_DIM), torch.nn.ReLU(inplace=True),
        torch.nn.Linear(HEDIT_DIM, EDIT_COND_DIM))


class RotaryCache:
    """Per-resolution 3D rotary embeds."""

    def __init__(self, cfgm, device):
        self.cfgm, self.device, self.cache = cfgm, device, {}

    def get(self, h_px, w_px, f_lat):
        key = (h_px, w_px, f_lat)
        if key not in self.cache:
            from videox_fun.pipeline.pipeline_cogvideox_fun_inpaint import (
                get_3d_rotary_pos_embed)
            p, p_t = self.cfgm.patch_size, self.cfgm.patch_size_t
            freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
                embed_dim=self.cfgm.attention_head_dim, crops_coords=None,
                grid_size=(h_px // (8 * p), w_px // (8 * p)),
                temporal_size=(f_lat + p_t - 1) // p_t, grid_type="slice",
                max_size=(self.cfgm.sample_height // p, self.cfgm.sample_width // p))
            self.cache[key] = (freqs_cos.to(self.device), freqs_sin.to(self.device))
        return self.cache[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--hedit-root", default=HEDIT_ROOT)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--split", default="train")
    ap.add_argument("--exclude", default="",
                    help="comma unit names to hold out (validation pseudo-heldout)")
    ap.add_argument("--only", default="", help="comma unit names to restrict to")
    ap.add_argument("--no-default-exclude", action="store_true",
                    help="keep smoke/tiny-ch2 units (debug only)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if os.path.exists(args.out_dir) and os.listdir(args.out_dir):
        sys.exit(f"output dir exists and non-empty: {args.out_dir} — refusing to "
                 "overwrite/append; move it or pass a new --out-dir")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda:0"
    dtype = torch.bfloat16

    from videox_fun.models import (AutoencoderKLCogVideoX,
                                   CogVideoXTransformer3DModel, T5EncoderModel,
                                   T5Tokenizer)
    from diffusers import DDPMScheduler
    from safetensors.torch import load_file

    exclude = set(x for x in args.exclude.split(",") if x)
    only = set(x for x in args.only.split(",") if x)
    exclude_scenes = set(EXCLUDE_SCENES) if not args.no_default_exclude and not only else set()
    rows = load_manifest(args.manifest, split=args.split, exclude=exclude,
                        exclude_scenes=exclude_scenes, only=only)
    if not rows:
        sys.exit(f"no manifest rows for split={args.split}")

    print("loading transformer...", flush=True)
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        MODEL_DIR, subfolder="transformer", low_cpu_mem_usage=True,
        torch_dtype=dtype, use_vae_mask=True, stack_mask=False).to(dtype)
    sd = load_file(VOID_PASS1)
    sd = sd.get("state_dict", sd)
    m, u = transformer.load_state_dict(sd, strict=False)
    print(f"void_pass1 loaded: missing={len(m)} unexpected={len(u)}", flush=True)

    holder, new_params = patch_transformer(
        transformer, EDIT_COND_DIM, heads=ATTN_HEADS, dim_head=ATTN_DIM_HEAD)
    edit_fcs = build_edit_fcs()
    trainable = new_params + list(edit_fcs.parameters())
    for p in transformer.parameters():
        p.requires_grad_(False)
    for p in trainable:
        p.requires_grad_(True)
    for blk in transformer.transformer_blocks:
        blk.edit_attn2.float()
        blk.edit_norm.float()
    from videox_fun.utils.lora_utils import create_network
    lora_net = create_network(1.0, LORA_RANK, LORA_ALPHA, None, transformer,
                              skip_name="edit_")
    lora_net.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    lora_net.float().to(device)
    lora_net.requires_grad_(True)
    lora_params = list(lora_net.parameters())
    trainable = trainable + lora_params
    print(f"lora modules={len(lora_net.unet_loras)} "
          f"params={sum(p.numel() for p in lora_params)/1e6:.1f}M "
          f"(r={LORA_RANK} alpha={LORA_ALPHA})", flush=True)
    edit_fcs.float().to(device)
    transformer.to(device)
    # vendored model has old-style _set_gradient_checkpointing; set flag directly
    transformer.gradient_checkpointing = True
    transformer.train()
    print(f"trainable params: {sum(p.numel() for p in trainable)/1e6:.1f}M", flush=True)

    vae = AutoencoderKLCogVideoX.from_pretrained(MODEL_DIR, subfolder="vae").to(device, dtype)
    vae.requires_grad_(False)
    scheduler = DDPMScheduler.from_pretrained(MODEL_DIR, subfolder="scheduler")

    tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(MODEL_DIR, subfolder="text_encoder").to(device, dtype)
    sf = vae.config.scaling_factor

    def vae_encode(v, mode=False):  # (F,C,H,W) -> (1,C,f,h,w)
        with torch.no_grad():
            x = v[None].permute(0, 2, 1, 3, 4).to(device, dtype)
            dist = vae.encode(x)[0]
            return (dist.mode() if mode else dist.sample()) * sf

    units = []
    for r in rows:
        c = load_unit(r, args.hedit_root)
        units.append(clip_unit_for_patch_t(c, transformer.config.patch_size_t))
    if not units:
        sys.exit("no units with h_edit")
    h_mean = compute_hedit_mean(units)
    print(f"train units={len(units)} h_edit_mean_norm={float(h_mean.norm()):.3f}", flush=True)

    clips = []
    for c in units:
        latents = vae_encode(c["target"])
        mask_latents = vae_encode(c["source"], mode=True)
        mask_lat = vae_encode(c["gray"].repeat(1, 3, 1, 1), mode=True)
        inpaint = torch.cat([mask_lat, mask_latents], dim=1)
        with torch.no_grad():
            ids = tokenizer(c["prompt"], max_length=226, padding="max_length",
                            truncation=True, add_special_tokens=True, return_tensors="pt")
            pe = text_encoder(ids.input_ids.to(device), return_dict=False)[0]
        ch2_lat = F.interpolate(c["ch2"][None].permute(0, 2, 1, 3, 4),
                                size=latents.shape[2:], mode="trilinear")
        clips.append({
            "name": c["name"],
            "latents": latents.permute(0, 2, 1, 3, 4).float().cpu(),   # (1,f,C,h,w)
            "inpaint": inpaint.permute(0, 2, 1, 3, 4).float().cpu(),
            "prompt_embeds": pe.float().cpu(),
            "ch2_lat": ch2_lat.permute(0, 2, 1, 3, 4).float().cpu(),   # (1,f,1,h,w)
            "h_edit_c": (c["h_edit"] - h_mean[None]),
            "hw": (c["target"].shape[2], c["target"].shape[3]),
        })
        print(f"[prep] {c['name']} latents={tuple(clips[-1]['latents'].shape)} "
              f"ch2_lat_area={float(ch2_lat.mean()):.4f}", flush=True)
    del text_encoder, tokenizer
    torch.cuda.empty_cache()

    rotary = RotaryCache(transformer.config, device)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    log = open(f"{args.out_dir}/train_log.jsonl", "a")

    print("hashing provenance (stage1 weights + per-unit inputs)...", flush=True)
    provenance = {
        "manifest": args.manifest, "manifest_sha": file_sha(args.manifest),
        "commit": git_commit(), "dirty": git_dirty(), "split": args.split,
        "exclude": sorted(exclude), "only": sorted(only),
        "units": [c["name"] for c in clips],
        "unit_shas": {r["name"]: unit_shas(r, args.hedit_root) for r in rows},
        "stage1_cfg": STAGE1_CFG, "stage1_cfg_sha": file_sha(STAGE1_CFG),
        "stage1_pth": STAGE1_PTH, "stage1_pth_sha": file_sha(STAGE1_PTH),
        "attn_heads": ATTN_HEADS, "attn_dim_head": ATTN_DIM_HEAD,
        "hedit_dim": HEDIT_DIM, "edit_cond_dim": EDIT_COND_DIM,
        "ch2_weight": CH2_WEIGHT,
        "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
    }

    def save_ckpt(step):
        state = {"edit_fcs": edit_fcs.state_dict(),
                 "attn2": {f"block{i}": {"attn2": b.edit_attn2.state_dict(),
                                         "norm": b.edit_norm.state_dict()}
                           for i, b in enumerate(transformer.transformer_blocks)},
                 "lora": lora_net.state_dict(),
                 "h_edit_mean": h_mean.clone(),
                 "step": step, "args": vars(args), "provenance": provenance}
        torch.save(state, f"{args.out_dir}/edit_path_step{step+1}.pt")
        print(f"saved ckpt @ {step+1}", flush=True)

    py_rng = random.Random(args.seed)
    order, step, epoch, t0 = [], 0, -1, time.time()
    while step < args.steps:
        if not order:
            epoch += 1
            order = list(range(len(clips)))
            py_rng.shuffle(order)
        c = clips[order.pop()]
        latents = c["latents"].to(device, dtype)
        inpaint = c["inpaint"].to(device, dtype)
        pe = c["prompt_embeds"].to(device, dtype)
        ch2 = c["ch2_lat"].to(device)

        holder["edit_tokens"] = edit_fcs(c["h_edit_c"].to(device))[None]  # (1,K,4096)
        rot = rotary.get(c["hw"][0], c["hw"][1], latents.shape[1])

        noise = torch.randn(latents.shape, generator=rng).to(device, dtype)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=rng).to(device)
        noisy = scheduler.add_noise(latents, noise, t)
        target = scheduler.get_velocity(latents, noise, t)

        pred = transformer(hidden_states=noisy, encoder_hidden_states=pe,
                           timestep=t, image_rotary_emb=rot,
                           return_dict=False, inpaint_latents=inpaint)[0]

        err = (pred.float() - target.float()) ** 2                       # (1,f,C,h,w)
        w = 1.0 + CH2_WEIGHT * ch2                                       # (1,f,1,h,w)
        loss = (err * w).sum() / (w.expand_as(err)).sum()
        loss_ch2 = (err * ch2).sum() / ch2.expand_as(err).sum().clamp(min=1)
        loss_not_ch2 = (err * (1 - ch2)).sum() / (1 - ch2).expand_as(err).sum()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        row = {"step": step, "epoch": epoch, "clip": c["name"], "t": int(t),
               "loss": float(loss), "loss_ch2": float(loss_ch2),
               "loss_not_ch2": float(loss_not_ch2)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        if step % args.log_every == 0:
            print(f"[{step}] ep{epoch} loss={loss:.4f} ch2={loss_ch2:.4f} "
                  f"not_ch2={loss_not_ch2:.4f} t={int(t)} {c['name'][-25:]} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
            save_ckpt(step)
        step += 1


if __name__ == "__main__":
    main()

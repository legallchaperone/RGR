"""Stage III end-to-end edit inference."""
import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TRAIN_DIR)

from train_2b_e2e import Sa2VAOnline, frames_pil, STAGE1_CFG, STAGE1_PTH  # noqa: E402
from train_2a_real import (  # noqa: E402
    read_video, RotaryCache, build_edit_fcs,
    MODEL_DIR, VOID_PASS1, ATTN_HEADS, ATTN_DIM_HEAD,
    EDIT_COND_DIM, LORA_RANK, LORA_ALPHA,
)
from patches.cogvideox_edit_attn import patch_transformer  # noqa: E402
from e2w_generation.soft_quadmask import soft_quadmask_trainer  # noqa: E402


@contextlib.contextmanager
def _stage(sink, key, device):
    """Wall-clock a pipeline stage (CUDA-synced); accumulates seconds into sink[key]."""
    if device is not None and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    yield
    if device is not None and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    sink[key] = sink.get(key, 0.0) + (time.perf_counter() - t0)


def paste_back_weights(gray_hw, thr=0.98, erode=4, sigma=2.0):
    """Source-pixel weight: keep region (gray >= thr), eroded and feathered. (T,H,W) -> (T,H,W)."""
    import math
    keep = (gray_hw.float() >= thr).float()[:, None]                     # (T,1,H,W)
    if erode > 0:
        keep = 1 - F.max_pool2d(1 - keep, 2 * erode + 1, stride=1, padding=erode)
    if sigma > 0:
        r = int(math.ceil(3 * sigma))
        x = torch.arange(-r, r + 1, dtype=keep.dtype, device=keep.device)
        k = torch.exp(-x ** 2 / (2 * sigma ** 2))
        k = k / k.sum()
        keep = F.conv2d(F.pad(keep, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        keep = F.conv2d(F.pad(keep, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return keep[:, 0].clamp(0, 1)


def _trim_to_patch_t(source, frames, p_t, vae_t=4):
    """Drop trailing frames so latent frames ((T-1)//4+1) divide patch_size_t."""
    if not p_t:
        return source, frames
    T = source.shape[0]
    extra = (((T - 1) // vae_t) + 1) % p_t
    if extra:
        T -= extra * vae_t
    return source[:T], frames[:T]


class Predictor2B:
    def __init__(self, ckpt_path, device="cuda:0", dtype=torch.bfloat16, steps=50,
                 offload_vlm=False):
        """offload_vlm: park Sa2VA on the CPU while the DiT denoises."""
        self.device, self.dtype, self.steps = device, dtype, steps
        self.offload_vlm = offload_vlm
        _t_load = time.perf_counter()
        from videox_fun.models import (AutoencoderKLCogVideoX,
                                       CogVideoXTransformer3DModel, T5EncoderModel,
                                       T5Tokenizer)
        from diffusers import CogVideoXDDIMScheduler
        from safetensors.torch import load_file
        from videox_fun.utils.lora_utils import create_network

        ck = torch.load(ckpt_path, map_location="cpu")
        assert "h_edit_mean" in ck and "lora" in ck, "not a 2b/2a gen-side ckpt"
        prov = ck.get("provenance", {})
        lora_rank = prov.get("lora_rank", LORA_RANK)
        lora_alpha = prov.get("lora_alpha", LORA_ALPHA)

        tr = CogVideoXTransformer3DModel.from_pretrained(
            MODEL_DIR, subfolder="transformer", low_cpu_mem_usage=False,
            torch_dtype=dtype, use_vae_mask=True, stack_mask=False).to(dtype)
        sd = load_file(VOID_PASS1)
        tr.load_state_dict(sd.get("state_dict", sd), strict=False)
        self.holder, _ = patch_transformer(tr, EDIT_COND_DIM,
                                            heads=ATTN_HEADS, dim_head=ATTN_DIM_HEAD)
        for i, b in enumerate(tr.transformer_blocks):
            b.edit_attn2.load_state_dict(ck["attn2"][f"block{i}"]["attn2"])
            b.edit_norm.load_state_dict(ck["attn2"][f"block{i}"]["norm"])
            b.edit_attn2.float()
            b.edit_norm.float()
        lora_net = create_network(1.0, lora_rank, lora_alpha, None, tr, skip_name="edit_")
        lora_net.apply_to(None, tr, apply_text_encoder=False, apply_unet=True)
        lora_net.load_state_dict(ck["lora"], strict=True)
        lora_net.float().to(device).eval()
        self.edit_fcs = build_edit_fcs()
        self.edit_fcs.load_state_dict(ck["edit_fcs"])
        self.edit_fcs.float().to(device).eval()
        tr.to(device).eval()
        self.tr = tr
        self.h_mean = ck["h_edit_mean"].float().to(device)      # (3584,)

        self.sa2va = Sa2VAOnline(STAGE1_CFG, STAGE1_PTH, device=device, dtype=dtype)
        n, tot = self.sa2va.load_vlm_lora(ck)
        print(f"[predict_2b] loaded 2b VLM lora: {n}/{tot} tensors "
              f"({'MISSING — using stage-1 VLM (ckpt has no vlm_lora!)' if tot == 0 else 'ok'})",
              flush=True)

        self.vae = AutoencoderKLCogVideoX.from_pretrained(MODEL_DIR, subfolder="vae").to(device, dtype)
        self.scheduler = CogVideoXDDIMScheduler.from_pretrained(MODEL_DIR, subfolder="scheduler")
        self.tok = T5Tokenizer.from_pretrained(MODEL_DIR, subfolder="tokenizer")
        self.te = T5EncoderModel.from_pretrained(MODEL_DIR, subfolder="text_encoder").to(device, dtype)
        self.sf = self.vae.config.scaling_factor
        self.rotary = RotaryCache(tr.config, device)
        if offload_vlm:
            self.sa2va.m.to("cpu")
            torch.cuda.empty_cache()
        self.load_sec = time.perf_counter() - _t_load
        print(f"[predict_2b] model load: {self.load_sec:.1f}s"
              f"{' (VLM parked on CPU: stage-swapped)' if offload_vlm else ''}", flush=True)

    def _vae_encode(self, v, mode=True):
        with torch.no_grad():
            x = v[None].permute(0, 2, 1, 3, 4).to(self.device, self.dtype)
            d = self.vae.encode(x)[0]
            return (d.mode() if mode else d.sample()) * self.sf

    @torch.no_grad()
    def edit(self, video_path, instruction, seed=42, t5_prompt=None,
             mask_mode="soft", tau=0.5, ma_override=None, zero_edit_tokens=False,
             paste_back=False, paste_thr=0.98, paste_erode=4, paste_sigma=2.0,
             mo_dilate=0, mo_hull=0, mo_override=None):
        """Return (edited (F,H,W,3) uint8, mask video, aux dict).

        t5_prompt: text fed to T5; defaults to `instruction`.
        mask_mode: "soft" | "target_only" (m_ind zeroed) | "hard_union" (binary union, no partition) | "hard_quad" (binarized fields).
        tau: threshold for "hard_union" / "hard_quad".
        ma_override: (T,H,W) in [0,1], replaces the predicted m_ind.
        zero_edit_tokens: zero the attn2 edit tokens, keeping the path attached.
        paste_back: put source pixels back where gray >= paste_thr; "both" also returns the pasted copy in aux.
        paste_thr / paste_erode / paste_sigma: keep threshold, erosion (px), feather sigma (px).
        mo_dilate / mo_hull: grow m_dir by a spatial (px) / temporal (frames) max; 0 = off.
        mo_override: (T,H,W) in [0,1], replaces the predicted m_dir.
        """
        prompt_source = "instruction" if t5_prompt is None else "explicit"
        t5_prompt = instruction if t5_prompt is None else t5_prompt
        tm, dev = {}, self.device
        t_wall0 = time.perf_counter()
        with _stage(tm, "decode_in", dev):
            frames = frames_pil(video_path)
            source = read_video(video_path)                   # (F,C,H,W) [-1,1]
            source, frames = _trim_to_patch_t(source, frames, self.tr.config.patch_size_t)

        if self.offload_vlm:
            with _stage(tm, "swap", dev):
                self.tr.to("cpu")
                self.sa2va.m.to(self.device)
                torch.cuda.empty_cache()
        with _stage(tm, "reason_ground", dev):
            soft_mo, soft_ma, h_edit, cot, mode = self.sa2va.infer_masks_hedit(frames, instruction)
        if self.offload_vlm:
            with _stage(tm, "swap", dev):
                self.sa2va.m.to("cpu")
                self.tr.to(self.device)
                torch.cuda.empty_cache()
        T = source.shape[0]
        soft_mo, soft_ma = soft_mo[:T], soft_ma[:T]           # (T,H,W)
        if mo_override is not None:
            mo_override = mo_override.to(soft_mo.device, soft_mo.dtype)[:T]
            assert mo_override.shape == soft_mo.shape, (
                f"mo_override {tuple(mo_override.shape)} != m_dir {tuple(soft_mo.shape)}")
            soft_mo = mo_override
        mo_pred = soft_mo                                     # aux.mo_area stays the model's own field
        if mo_dilate:
            r = int(mo_dilate)
            soft_mo = torch.nn.functional.max_pool2d(soft_mo[:, None], 2 * r + 1, stride=1, padding=r)[:, 0]
        if mo_hull:
            k = int(mo_hull)
            soft_mo = torch.nn.functional.max_pool3d(soft_mo[None, None], (2 * k + 1, 1, 1), stride=1,
                                                     padding=(k, 0, 0))[0, 0]

        ma_used = soft_ma
        if ma_override is not None:
            ma_override = ma_override.to(soft_ma.device, soft_ma.dtype)[:T]
            assert ma_override.shape == soft_ma.shape, (
                f"ma_override {tuple(ma_override.shape)} != m_ind {tuple(soft_ma.shape)}")
            ma_used = ma_override

        with _stage(tm, "quadmask", dev):
            if mask_mode == "soft":
                gray_hw = soft_quadmask_trainer(soft_mo, ma_used)      # (T,H,W) in [0,1]
            elif mask_mode == "target_only":
                gray_hw = soft_quadmask_trainer(soft_mo, torch.zeros_like(soft_mo))
            elif mask_mode == "hard_union":
                u = ((soft_mo > tau) | (ma_used > tau)).to(soft_mo.dtype)
                gray_hw = 1.0 - u
            elif mask_mode == "hard_quad":
                gray_hw = soft_quadmask_trainer((soft_mo > tau).to(soft_mo.dtype),
                                                (ma_used > tau).to(soft_mo.dtype))
            else:
                raise ValueError(f"unknown mask_mode {mask_mode!r}")
        mask_vid = (gray_hw.clamp(0, 1) * 255).byte().cpu().numpy()  # (T,H,W)
        mask_vid = np.repeat(mask_vid[..., None], 3, axis=-1)        # (T,H,W,3)
        gray = gray_hw[:, None].to(self.device, self.dtype)         # (T,1,H,W)
        with _stage(tm, "vae_encode", dev):
            mask_lat = self._vae_encode(gray.repeat(1, 3, 1, 1), mode=True)
            mask_latents = self._vae_encode(source, mode=True)
            inpaint = torch.cat([mask_lat, mask_latents], dim=1).permute(0, 2, 1, 3, 4)

        with _stage(tm, "text_encode", dev):
            ids = self.tok(t5_prompt, max_length=226, padding="max_length",
                           truncation=True, add_special_tokens=True, return_tensors="pt")
            pe = self.te(ids.input_ids.to(self.device), return_dict=False)[0].to(self.dtype)
            et = self.edit_fcs((h_edit.float() - self.h_mean[None]).to(self.device))[None]
            if zero_edit_tokens:
                et = torch.zeros_like(et)

        self.holder["edit_tokens"] = et
        f_lat = mask_latents.shape[2]
        H, W = source.shape[2], source.shape[3]
        lat_shape = (1, f_lat, 16, mask_latents.shape[3], mask_latents.shape[4])
        rot = self.rotary.get(H, W, f_lat)
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(lat_shape, generator=g).to(self.device, self.dtype)
        self.scheduler.set_timesteps(self.steps, device=self.device)
        x = x * self.scheduler.init_noise_sigma
        with _stage(tm, "dit", dev):
            for t in self.scheduler.timesteps:
                pred = self.tr(hidden_states=x, encoder_hidden_states=pe, timestep=t[None],
                               image_rotary_emb=rot, return_dict=False, inpaint_latents=inpaint)[0]
                x = self.scheduler.step(pred, t, x, return_dict=False)[0]
        with _stage(tm, "vae_decode", dev):
            vid = self.vae.decode(x.permute(0, 2, 1, 3, 4) / self.sf).sample
            vid = ((vid / 2 + 0.5).clamp(0, 1) * 255).float().cpu()[0].permute(1, 2, 3, 0)
        paste_frac, pasted = None, None
        if paste_back:
            n = min(vid.shape[0], gray_hw.shape[0])
            w = paste_back_weights(gray_hw[:n], paste_thr, paste_erode, paste_sigma).cpu()[..., None]
            src = ((source[:n].float() / 2 + 0.5).clamp(0, 1) * 255).permute(0, 2, 3, 1).cpu()
            pasted = torch.cat([w * src + (1 - w) * vid[:n], vid[n:]])
            paste_frac = float(w.mean())
            if paste_back != "both":
                vid, pasted = pasted, None
        tm["total"] = time.perf_counter() - t_wall0
        tm["steps"] = self.steps
        aux = {"cot": cot, "hedit_mode": mode, "frames": int(T),
               "prompt_source": prompt_source,
               "mo_area": float(mo_pred.mean()), "ma_area": float(soft_ma.mean()),
               "mo_used_area": float(soft_mo.mean()), "mo_dilate": mo_dilate, "mo_hull": mo_hull,
               "mo_source": "override" if mo_override is not None else "predicted",
               "mask_mode": mask_mode, "tau": (tau if mask_mode in ("hard_union", "hard_quad") else None),
               "ma_source": ("override" if ma_override is not None else "predicted"),
               "ma_used_area": float(ma_used.mean()),
               "gray_mean": float(gray_hw.mean()),
               "zero_edit_tokens": bool(zero_edit_tokens),
               "paste_back": ({"thr": paste_thr, "erode": paste_erode, "sigma": paste_sigma,
                               "frac": paste_frac} if paste_back else None),
               "_paste_back_video": (pasted.numpy().astype(np.uint8) if pasted is not None else None),
               "t5_prompt": t5_prompt,
               "timings": {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in tm.items()}}
        return vid.numpy().astype(np.uint8), mask_vid, aux


def save_mp4(frames_uint8, path, fps=12):
    import cv2
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    H, W = frames_uint8.shape[1:3]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames_uint8:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--in-manifest", required=True,
                    help="jsonl: {video, instruction, out} per line")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--offload-vlm", action="store_true",
                    help="keep Sa2VA on CPU during denoising (lower GPU memory)")
    args = ap.parse_args()

    jobs = [json.loads(l) for l in open(args.in_manifest) if l.strip()]
    if not jobs:
        sys.exit(f"no jobs in {args.in_manifest}")
    os.makedirs(args.out_dir, exist_ok=True)
    p = Predictor2B(args.ckpt, steps=args.steps, offload_vlm=args.offload_vlm)
    manifest_out = open(f"{args.out_dir}/predict_log.jsonl", "a")
    for i, j in enumerate(jobs):
        out_path = os.path.join(args.out_dir, j["out"])
        vid, mask_vid, aux = p.edit(j["video"], j["instruction"], seed=args.seed)
        save_mp4(vid, out_path, fps=args.fps)
        save_mp4(mask_vid, os.path.splitext(out_path)[0] + "_mask.mp4", fps=args.fps)
        rec = {"i": i, "out": j["out"], "video": j["video"],
               "instruction": j["instruction"], **aux}
        manifest_out.write(json.dumps(rec) + "\n")
        manifest_out.flush()
        tm = aux["timings"]
        print(f"[{i+1}/{len(jobs)}] {j['out']} frames={aux['frames']} "
              f"hedit={aux['hedit_mode']} mo={aux['mo_area']:.3f} ma={aux['ma_area']:.3f} "
              f"| t_total={tm['total']:.1f}s reason_ground={tm['reason_ground']:.1f}s "
              f"dit={tm['dit']:.1f}s({tm['steps']}st) vae={tm['vae_encode']+tm['vae_decode']:.1f}s"
              + (f" swap={tm.get('swap',0):.1f}s" if p.offload_vlm else ""),
              flush=True)


if __name__ == "__main__":
    main()

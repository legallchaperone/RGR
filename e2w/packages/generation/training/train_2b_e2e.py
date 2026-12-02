"""Stage III end-to-end training: online Sa2VA forward + DiT, one process."""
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
import torch.nn as nn
import torch.nn.functional as F

VIDEOX_ROOT = f"{CFV_DATA}/void-model"
TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
GEN_PKG = os.path.dirname(TRAIN_DIR)
LOC_PKG = os.path.join(os.path.dirname(GEN_PKG), "localization")
SA2VA_TP = os.path.join(LOC_PKG, "third_party", "sa2va")
for p in (VIDEOX_ROOT, TRAIN_DIR, GEN_PKG, LOC_PKG, SA2VA_TP):
    if p not in sys.path:
        sys.path.insert(0, p)

from patches.cogvideox_edit_attn import patch_transformer  # noqa: E402
from e2w_generation.soft_quadmask import soft_quadmask_trainer  # noqa: E402

from train_2a_real import (  # noqa: E402
    read_video, load_manifest, RotaryCache,
    build_edit_fcs, file_sha, git_commit, git_dirty,
    MODEL_DIR, VOID_PASS1, MANIFEST, EXCLUDE_SCENES,
    HEDIT_DIM, EDIT_COND_DIM, CH2_WEIGHT, ATTN_HEADS, ATTN_DIM_HEAD,
    LORA_RANK, LORA_ALPHA,
)

STAGE1_CFG = os.environ.get("STAGE1_CFG", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "localization", "e2w_localization",
    "training", "configs", "sa2va_qwen7b_stage1_dualfork_v5_fixedmevis.py"))
STAGE1_DIR = f"{CFV_DATA}/e2w-data/sa2va_stage1_runs/dualfork_v5"
STAGE1_PTH = os.environ.get("STAGE1_PTH") or (
    open(f"{STAGE1_DIR}/last_checkpoint").read().strip()
    if os.path.exists(f"{STAGE1_DIR}/last_checkpoint") else f"{STAGE1_DIR}/last_checkpoint")
WARMSTART_2A = f"{CFV_DATA}/e2w-data/kubric_cf_v2/stage2a_real/run2/edit_path_step2400.pt"
OUT_DIR = f"{CFV_DATA}/e2w-data/kubric_cf_v2/stage2b_e2e/run1"

MANIFEST_2B = MANIFEST


class Sa2VAOnline:
    def __init__(self, cfg_path, ckpt, device="cuda:0", dtype=torch.bfloat16):
        from e2w_localization.model.inference import TrainedDualForkPredictor
        self.pred = TrainedDualForkPredictor(cfg_path, ckpt, device=device, dtype=dtype)
        self.m = self.pred.model
        self.device, self.dtype = device, dtype
        self.m.eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.trainable = []
        for name, p in self.m.mllm.named_parameters():
            if ("lora_" in name) or ("trainable_tokens" in name):
                p.requires_grad_(True)
                self.trainable.append(p)
        n = sum(p.numel() for p in self.trainable)
        print(f"[sa2va] VLM trainable params (lora + [EDIT] row): {n/1e6:.1f}M "
              f"across {len(self.trainable)} tensors", flush=True)
        if not self.trainable:
            raise RuntimeError("no VLM lora/trainable_tokens params found — Stage III "
                               "requires an unfrozen VLM; check the stage-1 ckpt")

    def _mllm_frames(self, frames):
        """Uniform linspace subsample to mllm_frames for the LLM input."""
        idx = _uniform_idx(len(frames), self.pred.mllm_frames)
        return [frames[i] for i in idx]

    @torch.no_grad()
    def cache_answer(self, frames, instruction):
        """One no-grad generate; return the answer text to teacher-force (canonical tail on fallback)."""
        from e2w_localization.model.tokens import SEG_DIR, SEG_IND, EDIT
        mm = self.pred._mm_inputs(self._mllm_frames(frames), instruction, None)
        out = self.m.mllm.model.generate(
            **mm, max_new_tokens=1024, do_sample=False,
            output_hidden_states=False, return_dict_in_generate=True)
        gen_ids = out.sequences[0][mm["input_ids"].shape[1]:]
        text = self.pred.processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
        n_edit = int((gen_ids == self.m.edit_token_idx).sum())
        n_dir = int((gen_ids == self.m.seg_dir_idx).sum())
        n_ind = int((gen_ids == self.m.seg_ind_idx).sum())
        if not (n_edit == self.pred.edit_slots and n_dir >= 1 and n_ind >= 1):
            text = f"{SEG_DIR}{SEG_IND} " + (EDIT * self.pred.edit_slots)
            return text, "forced"
        return text, "generated"

    @torch.no_grad()
    def hedit_teacher(self, frames, instruction, answer):
        """Raw hidden at the [EDIT] positions of the teacher-forced answer (no grad)."""
        mm = self.pred._mm_inputs(self._mllm_frames(frames), instruction, answer)
        out = self.m.mllm.model(**mm, output_hidden_states=True)
        hidden = out.hidden_states[-1][0]
        ids = mm["input_ids"][0]
        epos = (ids == self.m.edit_token_idx).nonzero(as_tuple=True)[0]
        return hidden[epos].float().cpu()                     # (K, 3584)

    def forward(self, frames, instruction, answer, gt_mo, gt_ma, mask_frames):
        """Grad forward; returns dict(h_edit=(K,3584), l_mask, l_ntp, soft_mo, soft_ma)."""
        mm = self.pred._mm_inputs(self._mllm_frames(frames), instruction, answer)
        out = self.m.mllm.model(**mm, output_hidden_states=True)       # GRAD
        hidden = out.hidden_states[-1][0]                              # (L, D)
        ids = mm["input_ids"][0]

        epos = (ids == self.m.edit_token_idx).nonzero(as_tuple=True)[0]
        if len(epos) != self.pred.edit_slots:
            raise RuntimeError(f"teacher-forced answer has {len(epos)} [EDIT] tokens, "
                               f"expected {self.pred.edit_slots}")
        h_edit = hidden[epos]                                          # (K, D) grad

        ans_ids = self.pred.processor.tokenizer(
            answer, add_special_tokens=False, return_tensors="pt").input_ids[0]
        a = ans_ids.shape[0]
        labels = torch.full_like(ids, -100)
        labels[-a:] = ids[-a:]              # answer is pure text appended last
        logits = out.logits[0]             # (L, V)
        l_ntp = F.cross_entropy(logits[:-1].float(), labels[1:], ignore_index=-100)

        sub = _uniform_idx(len(frames), mask_frames)
        fsub = [frames[i] for i in sub]
        g = self.pred._g_pixel_values(fsub)                           # (Fm,3,1024,1024)
        H, W = gt_mo.shape[-2:]
        sd_pos = (ids == self.m.seg_dir_idx).nonzero(as_tuple=True)[0]
        si_pos = (ids == self.m.seg_ind_idx).nonzero(as_tuple=True)[0]
        soft_mo = self.pred._decode(hidden[sd_pos[0]], self.m.fcs_dir,
                                    self.m.decoder_dir, g, (H, W))     # (Fm,H,W) grad
        soft_ma = self.pred._decode(hidden[si_pos[0]], self.m.fcs_ind,
                                    self.m.decoder_ind, g, (H, W))
        l_mask = (_bce_dice(soft_mo, gt_mo, guard_empty=False)
                  + 0.5 * _bce_dice(soft_ma, gt_ma, guard_empty=True))
        return {"h_edit": h_edit, "l_mask": l_mask, "l_ntp": l_ntp,
                "soft_mo": soft_mo.detach(), "soft_ma": soft_ma.detach()}

    def load_vlm_lora(self, ck):
        vlm_lora = ck.get("vlm_lora", {})
        own = dict(self.m.mllm.named_parameters())
        n, missing = 0, []
        for k, v in vlm_lora.items():
            if k in own:
                own[k].data.copy_(v.to(own[k].device, own[k].dtype))
                n += 1
            else:
                missing.append(k)
        if missing:
            print(f"[sa2va] WARN load_vlm_lora: {len(missing)}/{len(vlm_lora)} ckpt "
                  f"keys not in model (partial 2b LoRA — mixing stage-1!) "
                  f"e.g. {missing[:3]}", flush=True)
        return n, len(vlm_lora)

    @torch.no_grad()
    def infer_masks_hedit(self, frames, instruction, sam2_max_frames=21):
        """No-grad generate mode; returns soft Mo/Ma for all frames, raw h_edit, text, mode."""
        from e2w_localization.model.tokens import EDIT, SEG_DIR, SEG_IND
        mm = self.pred._mm_inputs(self._mllm_frames(frames), instruction, None)
        hidden, ids, full_ids = self.pred._hidden_from_generate(mm)
        text = self.pred.processor.tokenizer.decode(full_ids, skip_special_tokens=False)
        epos = (ids == self.m.edit_token_idx).nonzero(as_tuple=True)[0]
        sd_pos = (ids == self.m.seg_dir_idx).nonzero(as_tuple=True)[0]
        si_pos = (ids == self.m.seg_ind_idx).nonzero(as_tuple=True)[0]
        mode = "generated"
        if len(epos) != self.pred.edit_slots or len(sd_pos) == 0 or len(si_pos) == 0:
            ans = f"{SEG_DIR}{SEG_IND} " + (EDIT * self.pred.edit_slots)
            mm = self.pred._mm_inputs(self._mllm_frames(frames), instruction, ans)
            hidden, ids, _ = self.pred._hidden_from_forward(mm)
            epos = (ids == self.m.edit_token_idx).nonzero(as_tuple=True)[0]
            sd_pos = (ids == self.m.seg_dir_idx).nonzero(as_tuple=True)[0]
            si_pos = (ids == self.m.seg_ind_idx).nonzero(as_tuple=True)[0]
            text = ans
            mode = "forced"
        h_edit = hidden[epos]                             # (edit_slots, 3584) raw
        W, H = frames[0].size
        F_all = len(frames)
        s_idx = _uniform_idx(F_all, min(F_all, sam2_max_frames))
        g = self.pred._g_pixel_values([frames[i] for i in s_idx])    # (Fc,3,1024,1024)
        soft_mo = self.pred._decode(hidden[sd_pos[0]], self.m.fcs_dir,
                                    self.m.decoder_dir, g, (H, W))    # (Fc,H,W)
        soft_ma = self.pred._decode(hidden[si_pos[0]], self.m.fcs_ind,
                                    self.m.decoder_ind, g, (H, W))
        if len(s_idx) != F_all:                           # interp time -> full length
            soft_mo = F.interpolate(soft_mo[None, None], size=(F_all, H, W),
                                    mode="trilinear", align_corners=False)[0, 0]
            soft_ma = F.interpolate(soft_ma[None, None], size=(F_all, H, W),
                                    mode="trilinear", align_corners=False)[0, 0]
        return soft_mo, soft_ma, h_edit, text, mode


def _uniform_idx(n, k):
    if k >= n:
        return list(range(n))
    return [int(round(x)) for x in np.linspace(0, n - 1, k)]


def _bce_dice(soft, gt, *, guard_empty, eps=1e-6):
    """BCE always; Dice skipped on empty GT when guard_empty."""
    soft = soft.clamp(eps, 1 - eps)
    bce = F.binary_cross_entropy(soft, gt)
    if guard_empty and gt.flatten(1).any(1).sum() == 0:
        return bce
    p = soft.flatten(1)
    t = gt.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)
    return bce + dice.mean()


def frames_pil(path):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def load_unit_2b(row):
    u, name = row["unit_dir"], row["name"]
    target = read_video(f"{u}/target_video.mp4")
    source = read_video(f"{u}/input_video.mp4")
    frames = frames_pil(f"{u}/input_video.mp4")      # Sa2VA reads the FACTUAL video
    qm = np.load(f"{u}/masks/quadmask.npy")          # (F,4,H,W) uint8 {0,255}
    ch0, ch1, ch2 = (qm[:, i] > 127 for i in range(3))
    gray = np.ones(ch0.shape, dtype=np.float32)
    gray[ch2] = 128.0 / 255.0
    gray[ch0 | ch1] = 0.0
    gray = torch.from_numpy(gray)[:, None]
    ch2w = torch.from_numpy(ch2.astype(np.float32))[:, None]
    gt_mo = torch.from_numpy((ch0 | ch1).astype(np.float32))          # (F,H,W)
    gt_ma = torch.from_numpy(ch2.astype(np.float32))
    instruction = json.load(open(f"{u}/plan.json")).get("instruction") \
        if os.path.exists(f"{u}/plan.json") else open(f"{u}/prompt.txt").read().strip()
    prompt = open(f"{u}/prompt.txt").read().strip()
    T = min(target.shape[0], source.shape[0], gray.shape[0], len(frames))
    return {"name": name, "row": row, "target": target[:T], "source": source[:T],
            "gray": gray[:T], "ch2": ch2w[:T], "gt_mo": gt_mo[:T], "gt_ma": gt_ma[:T],
            "frames": frames[:T], "instruction": instruction, "prompt": prompt}


def clip_unit_2b(c, p_t, vae_t=4):
    """Drop trailing frames so latent frames divide patch_size_t (2b field set)."""
    if not p_t:
        return c
    T = c["target"].shape[0]
    extra = (((T - 1) // vae_t) + 1) % p_t
    if extra:
        T -= extra * vae_t
        for k in ("target", "source", "gray", "ch2", "gt_mo", "gt_ma"):
            c[k] = c[k][:T]
        c["frames"] = c["frames"][:T]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST_2B)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--warmstart", default=WARMSTART_2A,
                    help="2a ckpt to warm-start edit_fcs/attn2/DiT-LoRA/h_mean from")
    ap.add_argument("--resume", default="",
                    help="checkpoint to resume from (overrides --warmstart)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--no-default-exclude", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr-gen", type=float, default=1e-4, help="LR for gen-side (edit_fcs/attn2/DiT-LoRA)")
    ap.add_argument("--lr-vlm", type=float, default=2e-5, help="LR for VLM LoRA + [EDIT] row (smaller)")
    ap.add_argument("--lambda-mask", type=float, default=1.0)
    ap.add_argument("--lambda-ntp", type=float, default=1.0)
    ap.add_argument("--mask-frames", type=int, default=8, help="frames for L_mask decode (memory)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--soft-cond-prob", type=float, default=0.0,
                    help="max probability of conditioning on predicted instead of GT fields")
    ap.add_argument("--soft-cond-warmup", type=int, default=1000,
                    help="steps over which that probability ramps up from 0")
    args = ap.parse_args()

    if os.path.exists(args.out_dir) and os.listdir(args.out_dir) and not args.resume:
        sys.exit(f"output dir exists and non-empty: {args.out_dir} — refusing overwrite "
                 "(pass --resume <ckpt> to continue in place)")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device, dtype = "cuda:0", torch.bfloat16
    try:
        _claim = torch.empty(int(30 * 1024**3 // 2), dtype=torch.float16, device=device)
    except RuntimeError as e:
        sys.exit(f"GPU unavailable at startup (contended card) — fail-fast: {e}")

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
        MODEL_DIR, subfolder="transformer", low_cpu_mem_usage=False,
        torch_dtype=dtype, use_vae_mask=True, stack_mask=False).to(dtype)
    sd = load_file(VOID_PASS1)
    sd = sd.get("state_dict", sd)
    m, u = transformer.load_state_dict(sd, strict=False)
    print(f"void_pass1: missing={len(m)} unexpected={len(u)}", flush=True)

    holder, new_params = patch_transformer(
        transformer, EDIT_COND_DIM, heads=ATTN_HEADS, dim_head=ATTN_DIM_HEAD)
    edit_fcs = build_edit_fcs()
    for p in transformer.parameters():
        p.requires_grad_(False)
    gen_trainable = new_params + list(edit_fcs.parameters())
    for p in gen_trainable:
        p.requires_grad_(True)
    for blk in transformer.transformer_blocks:
        blk.edit_attn2.float()
        blk.edit_norm.float()
    from videox_fun.utils.lora_utils import create_network
    lora_net = create_network(1.0, LORA_RANK, LORA_ALPHA, None, transformer, skip_name="edit_")
    lora_net.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    del _claim
    lora_net.float().to(device)
    lora_net.requires_grad_(True)
    gen_trainable = gen_trainable + list(lora_net.parameters())
    edit_fcs.float().to(device)
    transformer.to(device)
    transformer.gradient_checkpointing = True
    transformer.train()

    h_mean, resume_step, resume_ck = None, 0, None
    gen_src = args.resume if (args.resume and os.path.exists(args.resume)) else args.warmstart
    if gen_src and os.path.exists(gen_src):
        ck = torch.load(gen_src, map_location="cpu")
        edit_fcs.load_state_dict(ck["edit_fcs"])
        for i, b in enumerate(transformer.transformer_blocks):
            b.edit_attn2.load_state_dict(ck["attn2"][f"block{i}"]["attn2"])
            b.edit_norm.load_state_dict(ck["attn2"][f"block{i}"]["norm"])
        lora_net.load_state_dict(ck["lora"])
        h_mean = ck["h_edit_mean"].float().to(device)
        if args.resume and gen_src == args.resume:
            resume_ck = ck
            resume_step = int(ck.get("step", -1)) + 1
            print(f"RESUME from {gen_src} @ step {resume_step} "
                  f"(vlm_lora {'present' if 'vlm_lora' in ck else 'MISSING'})", flush=True)
        else:
            print(f"warm-started gen side from {gen_src} (step {ck.get('step')}); "
                  f"h_mean_norm={float(h_mean.norm()):.3f}", flush=True)
    else:
        print("WARNING no warmstart/resume — edit_fcs/attn2 start from scratch", flush=True)

    sa2va = Sa2VAOnline(STAGE1_CFG, STAGE1_PTH, device=device, dtype=dtype)
    compute_h_mean = h_mean is None
    if resume_ck is not None and "vlm_lora" in resume_ck:
        own = dict(sa2va.m.mllm.named_parameters())
        loaded = 0
        for k, v in resume_ck["vlm_lora"].items():
            if k in own:
                own[k].data.copy_(v.to(own[k].device, own[k].dtype))
                loaded += 1
        print(f"resumed VLM lora: {loaded}/{len(resume_ck['vlm_lora'])} tensors", flush=True)

    vae = AutoencoderKLCogVideoX.from_pretrained(MODEL_DIR, subfolder="vae").to(device, dtype)
    vae.requires_grad_(False)
    scheduler = DDPMScheduler.from_pretrained(MODEL_DIR, subfolder="scheduler")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(MODEL_DIR, subfolder="text_encoder").to(device, dtype)
    sf = vae.config.scaling_factor

    def vae_encode(v, mode=False):
        with torch.no_grad():
            x = v[None].permute(0, 2, 1, 3, 4).to(device, dtype)
            dist = vae.encode(x)[0]
            return (dist.mode() if mode else dist.sample()) * sf

    print(f"loading {len(rows)} units...", flush=True)
    clips = []
    for r in rows:
        c = clip_unit_2b(load_unit_2b(r), transformer.config.patch_size_t)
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
        answer, amode = sa2va.cache_answer(c["frames"], c["instruction"])
        clips.append({
            "name": c["name"], "instruction": c["instruction"],
            "frames": c["frames"], "answer": answer, "answer_mode": amode,
            "gt_mo": c["gt_mo"].bool(), "gt_ma": c["gt_ma"].bool(),
            "latents": latents.permute(0, 2, 1, 3, 4).float().cpu(),
            "inpaint": inpaint.permute(0, 2, 1, 3, 4).float().cpu(),
            "prompt_embeds": pe.float().cpu(),
            "ch2_lat": ch2_lat.permute(0, 2, 1, 3, 4).float().cpu(),
            "hw": (c["target"].shape[2], c["target"].shape[3]),
        })
        print(f"[prep] {c['name']} lat={tuple(clips[-1]['latents'].shape)} "
              f"answer={amode} ({len(answer)}ch)", flush=True)
    del text_encoder, tokenizer
    torch.cuda.empty_cache()

    if compute_h_mean:
        print(f"computing h_edit_mean on {len(clips)} units (fresh start)...", flush=True)
        hs = [sa2va.hedit_teacher(c["frames"], c["instruction"], c["answer"]) for c in clips]
        h_mean = torch.cat(hs, dim=0).mean(dim=0).to(device)      # (3584,)
        print(f"h_edit_mean_norm={float(h_mean.norm()):.3f} (computed on data)", flush=True)

    rotary = RotaryCache(transformer.config, device)
    opt = torch.optim.AdamW([
        {"params": gen_trainable, "lr": args.lr_gen},
        {"params": sa2va.trainable, "lr": args.lr_vlm},
    ], weight_decay=1e-4)
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    log = open(f"{args.out_dir}/train_log.jsonl", "a")

    provenance = {
        "manifest": args.manifest,
        "manifest_sha": file_sha(args.manifest), "commit": git_commit(),
        "dirty": git_dirty(), "split": args.split,
        "units": [c["name"] for c in clips],
        "answer_modes": {c["name"]: c["answer_mode"] for c in clips},
        "warmstart": args.warmstart,
        "warmstart_sha": file_sha(args.warmstart) if os.path.exists(args.warmstart) else None,
        "stage1_cfg": STAGE1_CFG, "stage1_cfg_sha": file_sha(STAGE1_CFG),
        "stage1_pth": STAGE1_PTH, "stage1_pth_sha": file_sha(STAGE1_PTH),
        "lr_gen": args.lr_gen, "lr_vlm": args.lr_vlm,
        "lambda_mask": args.lambda_mask, "lambda_ntp": args.lambda_ntp,
        "mask_frames": args.mask_frames, "ch2_weight": CH2_WEIGHT,
        "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
        "quadmask_source": ("GT (alpha=0)" if not args.soft_cond_prob else
                            f"GT / own soft Mo,Ma (alpha up to {args.soft_cond_prob} "
                            f"over {args.soft_cond_warmup} steps)"),
        "prompt_source": "GT (fixed)",
    }

    def save_ckpt(step):
        vlm_lora = {n: p.detach().cpu() for n, p in sa2va.m.mllm.named_parameters()
                    if ("lora_" in n) or ("trainable_tokens" in n)}
        state = {
            "edit_fcs": edit_fcs.state_dict(),
            "attn2": {f"block{i}": {"attn2": b.edit_attn2.state_dict(),
                                    "norm": b.edit_norm.state_dict()}
                      for i, b in enumerate(transformer.transformer_blocks)},
            "lora": lora_net.state_dict(),
            "vlm_lora": vlm_lora,
            "h_edit_mean": h_mean.detach().cpu(),
            "step": step, "args": vars(args), "provenance": provenance}
        torch.save(state, f"{args.out_dir}/edit_path_step{step+1}.pt")
        print(f"saved ckpt @ {step+1}", flush=True)

    print(f"training: {len(clips)} units, {args.steps} steps", flush=True)
    py_rng = random.Random(args.seed)
    soft_rng = random.Random(args.seed + 1)   # own stream: clip order matches runs without the anneal
    order, step, epoch, t0 = [], resume_step, -1, time.time()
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

        mf = _uniform_idx(len(c["frames"]), args.mask_frames)
        gt_mo = c["gt_mo"][mf].to(device).float()
        gt_ma = c["gt_ma"][mf].to(device).float()
        so = sa2va.forward(c["frames"], c["instruction"], c["answer"],
                           gt_mo, gt_ma, args.mask_frames)
        h_edit = so["h_edit"].float()                       # (K,3584) grad
        holder["edit_tokens"] = edit_fcs(h_edit - h_mean[None])[None]   # (1,K,4096)

        alpha = args.soft_cond_prob * min(1.0, step / max(1, args.soft_cond_warmup))
        soft_cond = alpha > 0 and soft_rng.random() < alpha
        if soft_cond:
            T_all, (H, W) = c["gt_mo"].shape[0], c["gt_mo"].shape[-2:]
            mo, ma = so["soft_mo"].float(), so["soft_ma"].float()
            if mo.shape[0] != T_all:
                mo = F.interpolate(mo[None, None], size=(T_all, H, W), mode="trilinear",
                                   align_corners=False)[0, 0]
                ma = F.interpolate(ma[None, None], size=(T_all, H, W), mode="trilinear",
                                   align_corners=False)[0, 0]
            gray = soft_quadmask_trainer(mo.clamp(0, 1), ma.clamp(0, 1))[:, None]     # (T,1,H,W)
            mask_lat = vae_encode(gray.repeat(1, 3, 1, 1), mode=True)                # (1,C,t,h,w)
            inpaint = inpaint.clone()
            inpaint[:, :, :mask_lat.shape[1]] = mask_lat.permute(0, 2, 1, 3, 4).to(dtype)

        rot = rotary.get(c["hw"][0], c["hw"][1], latents.shape[1])
        noise = torch.randn(latents.shape, generator=rng).to(device, dtype)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=rng).to(device)
        noisy = scheduler.add_noise(latents, noise, t)
        target = scheduler.get_velocity(latents, noise, t)
        pred = transformer(hidden_states=noisy, encoder_hidden_states=pe, timestep=t,
                           image_rotary_emb=rot, return_dict=False, inpaint_latents=inpaint)[0]
        err = (pred.float() - target.float()) ** 2
        w = 1.0 + CH2_WEIGHT * ch2
        l_dit = (err * w).sum() / (w.expand_as(err)).sum()
        l_dit_ch2 = (err * ch2).sum() / ch2.expand_as(err).sum().clamp(min=1)

        loss = l_dit + args.lambda_mask * so["l_mask"] + args.lambda_ntp * so["l_ntp"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen_trainable + sa2va.trainable, 1.0)
        opt.step()

        rec = {"step": step, "epoch": epoch, "clip": c["name"], "t": int(t),
               "loss": float(loss), "l_dit": float(l_dit), "l_dit_ch2": float(l_dit_ch2),
               "l_mask": float(so["l_mask"]), "l_ntp": float(so["l_ntp"])}
        if args.soft_cond_prob:
            rec.update(alpha=round(alpha, 4), soft_cond=soft_cond)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % args.log_every == 0:
            print(f"[{step}] ep{epoch} loss={loss:.4f} dit={l_dit:.4f} "
                  f"ch2={l_dit_ch2:.4f} mask={so['l_mask']:.4f} ntp={so['l_ntp']:.4f} "
                  f"t={int(t)} {c['name'][-24:]} ({time.time()-t0:.0f}s)", flush=True)
        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
            save_ckpt(step)
        step += 1


if __name__ == "__main__":
    main()

"""Precompute raw [EDIT]-token hidden states from the frozen Stage I model."""
import argparse
import json
import os
CFV_DATA = os.environ.get("CFV_DATA", "data")
import sys

import numpy as np
import torch
from PIL import Image

from e2w_localization.model.inference import TrainedDualForkPredictor

CFG = os.environ.get("STAGE1_CFG", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "localization", "e2w_localization",
    "training", "configs", "sa2va_qwen7b_stage1_dualfork_v5_fixedmevis.py"))
STAGE1_DIR = f"{CFV_DATA}/e2w-data/sa2va_stage1_runs/dualfork_v5"
PTH = os.environ.get("STAGE1_PTH") or (
    open(f"{STAGE1_DIR}/last_checkpoint").read().strip()
    if os.path.exists(f"{STAGE1_DIR}/last_checkpoint") else f"{STAGE1_DIR}/last_checkpoint")
MANIFEST = f"{CFV_DATA}/e2w-data/kubric_cf_v2/e2w_synth/manifest.jsonl"
OUT = f"{CFV_DATA}/e2w-data/kubric_cf_v2/hedit"


def read_frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.manifest) if l.strip()]
    os.makedirs(args.out, exist_ok=True)
    todo = [r for r in rows if not os.path.exists(
        f"{args.out}/{os.path.basename(r['unit_dir'])}/h_edit.npy")]
    print(f"units={len(rows)} todo={len(todo)}", flush=True)
    if not todo:
        audit(rows, args.out)
        sys.exit(0)

    pred = TrainedDualForkPredictor(CFG, PTH, device="cuda:0")
    n_mm = pred.mllm_frames
    K, D = pred.edit_slots, 3584

    for r in todo:
        u = r["unit_dir"]
        name = os.path.basename(u)
        instr = open(f"{u}/prompt.txt").read().strip()
        frames = read_frames(f"{u}/input_video.mp4")
        idx = np.linspace(0, len(frames) - 1, min(n_mm, len(frames))).round().astype(int)
        frames = [frames[i] for i in idx]
        with torch.no_grad():
            mm = pred._mm_inputs(frames, instr, None)
            hidden, ids, full_ids = pred._hidden_from_generate(mm)
        epos = (ids == pred.model.edit_token_idx).nonzero(as_tuple=True)[0]
        mode = "generate"
        if len(epos) == 0:
            # fallback: teacher-force the canonical token tail
            from e2w_localization.model.tokens import EDIT, SEG_DIR, SEG_IND
            answer = f"{SEG_DIR}{SEG_IND} " + (EDIT * pred.edit_slots)
            with torch.no_grad():
                mm = pred._mm_inputs(frames, instr, answer)
                hidden, ids, full_ids = pred._hidden_from_forward(mm)
            epos = (ids == pred.model.edit_token_idx).nonzero(as_tuple=True)[0]
            mode = "forced"
            print(f"[{name}] generate emitted no [EDIT] -> forced fallback", flush=True)
        h = hidden[epos].float().cpu().numpy()
        if h.shape != (K, D) or not np.isfinite(h).all():
            raise RuntimeError(
                f"{name}: h_edit invalid (mode={mode} shape={h.shape} "
                f"finite={np.isfinite(h).all()}) — want ({K},{D}) finite")
        text = pred.processor.tokenizer.decode(full_ids, skip_special_tokens=False)
        os.makedirs(f"{args.out}/{name}", exist_ok=True)
        np.save(f"{args.out}/{name}/h_edit.npy", h)
        json.dump({"instruction": instr, "n_edit": int(len(epos)), "mode": mode,
                   "frame_indices": idx.tolist(), "unit_dir": u,
                   "split": r.get("split"), "prediction": text},
                  open(f"{args.out}/{name}/meta.json", "w"), indent=2)
        print(f"[{name}] mode={mode} n_edit={len(epos)} h_dim={h.shape[-1]}", flush=True)

    audit(rows, args.out, K, D)


def audit(rows, out, K=8, D=3584):
    """Every row must have a finite (K,D) h_edit.npy on disk; raises otherwise."""
    bad = []
    for r in rows:
        p = f"{out}/{os.path.basename(r['unit_dir'])}/h_edit.npy"
        if not os.path.exists(p):
            bad.append(f"{p}: missing")
            continue
        a = np.load(p)
        if a.shape != (K, D) or not np.isfinite(a).all():
            bad.append(f"{p}: shape={a.shape} finite={np.isfinite(a).all()}")
    if bad:
        raise RuntimeError(f"h_edit audit FAILED ({len(bad)}/{len(rows)} bad):\n"
                           + "\n".join(bad[:20]))
    print(f"h_edit audit OK: {len(rows)}/{len(rows)} complete, all ({K},{D}) finite",
          flush=True)


if __name__ == "__main__":
    main()

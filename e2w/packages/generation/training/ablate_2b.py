"""Inference-time ablation matrix for Stage III, both CF-VEdit Bench tracks."""
import argparse
import json
import os
CFV_DATA = os.environ.get("CFV_DATA", "data")
CFV_REPO = os.environ.get("CFV_REPO", os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../../..")))
import random
import subprocess
import sys
import tempfile

import numpy as np
import torch

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TRAIN_DIR)

BENCH_ROOT = f"{CFV_REPO}/cf_vedit_bench"
KUBRIC_DATA = os.environ.get("KADATA", f"{BENCH_ROOT}/kubric_bench/assets")
TARGET_W, TARGET_H, TARGET_F, TARGET_FPS = 832, 480, 21, 12

MASK_CONSEQUENCE_LEVEL = 127
MASK_TOLERANCE = 8          # h264 is lossy

DERANGE_SEED = 20260727

VARIANTS = {
    "a00":   dict(mask_mode="soft",        desc="full method (baseline)"),
    "a01":   dict(mask_mode="target_only", desc="target field only"),
    "a02":   dict(mask_mode="hard_union",  desc="hard union, no partition"),
    "a03":   dict(mask_mode="soft",        zero_edit_tokens=True, desc="- z_int"),
    "a04":   dict(mask_mode="soft",        prompt="empty",    desc="description removed"),
    "a05":   dict(mask_mode="soft",        prompt="shuffled", desc="description shuffled"),
    "a06":   dict(mask_mode="hard_quad",   desc="hard quadmask, roles kept"),
    "exact": dict(mask_mode="soft",        ma="gt",           desc="exact consequence (sim only)"),
    "a00pb": dict(mask_mode="soft",        paste_back=True,   desc="full method + pixel paste-back"),
}


def conform(in_mp4, out_mp4):
    """Force the benchmark contract: 832x480, exactly 21 frames, 12 fps, h264."""
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", in_mp4,
         "-vf", f"scale={TARGET_W}:{TARGET_H}:flags=bicubic,fps={TARGET_FPS}",
         "-frames:v", str(TARGET_F), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4],
        check=True,
    )


def write_h264(frames_uint8, out_mp4):
    """conform()'s contract in one encode straight from the frames."""
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    H, W = frames_uint8.shape[1:3]
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(TARGET_FPS), "-i", "-",
         "-vf", f"scale={TARGET_W}:{TARGET_H}:flags=bicubic,fps={TARGET_FPS}",
         "-frames:v", str(TARGET_F), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4],
        input=np.ascontiguousarray(frames_uint8, dtype=np.uint8).tobytes(), check=True,
    )


def derangement(ids, seed=DERANGE_SEED):
    """Deterministic fixed-point-free permutation. ids -> mapped id, never itself."""
    ids = list(ids)
    if len(ids) < 2:
        raise ValueError("cannot derange fewer than 2 items")
    rng = random.Random(seed)
    order = sorted(ids)
    for _ in range(10000):
        shuf = order[:]
        rng.shuffle(shuf)
        if all(a != b for a, b in zip(order, shuf)):
            return dict(zip(order, shuf))
    raise RuntimeError("derangement did not converge")


def load_gt_consequence(mask_mp4, n_frames):
    """(T,H,W) float32 in {0,1}: the Kubric GT consequence field (level 127 band)."""
    import cv2
    cap = cv2.VideoCapture(mask_mp4)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.int16)
        out.append((np.abs(g - MASK_CONSEQUENCE_LEVEL) <= MASK_TOLERANCE).astype(np.float32))
    cap.release()
    if not out:
        raise RuntimeError(f"no frames decoded from {mask_mp4}")
    arr = np.stack(out)                                    # (T,H,W)
    if arr.shape[0] < n_frames:
        arr = np.concatenate([arr, np.repeat(arr[-1:], n_frames - arr.shape[0], 0)])
    return torch.from_numpy(arr[:n_frames])


def load_jobs(track, sim_manifest=None, sim_data_root=None, real_root=None):
    """[(sample_id, source_path, instruction, gt_mask_path_or_None)] for a track."""
    if track == "real":
        root = real_root or BENCH_ROOT
        rows = [json.loads(l) for l in
                open(os.path.join(root, "manifest.jsonl")) if l.strip()]
        return [(r["sample_id"], os.path.join(root, r["source_video"]),
                 r["instruction"], None)
                for r in rows if r["operation"] == "remove"]
    man = json.load(open(sim_manifest or os.path.join(BENCH_ROOT, "kubric_bench", "manifest.json")))
    root = sim_data_root or KUBRIC_DATA
    return [(s["sample_id"], os.path.join(root, s["assets"]["source"]["path"]),
             s["instruction"], os.path.join(root, s["assets"]["mask"]["path"]))
            for s in man["samples"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--track", required=True, choices=["real", "sim"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="smoke only: first N samples")
    ap.add_argument("--only", default="", help="smoke only: comma-separated sample_ids")
    ap.add_argument("--save-mask", action="store_true", help="also write the _mask.mp4")
    ap.add_argument("--mo-dilate", type=int, default=0, help="grow the target field by N px")
    ap.add_argument("--mo-hull", type=int, default=0, help="temporal max of the target field over +-N frames")
    ap.add_argument("--mask-from", default="", help="dir of <sid>.pt {mo,ma} fields produced outside this script")
    ap.add_argument("--mask-use", default="both", choices=["mo", "ma", "both"],
                    help="which --mask-from fields replace the predicted ones")
    ap.add_argument("--sim-manifest", default="", help="other Kubric task manifest (default: benchmark)")
    ap.add_argument("--sim-data-root", default="", help="renders dir for --sim-manifest")
    ap.add_argument("--real-root", default="", help="other real-track bench dir (manifest.jsonl + videos)")
    ap.add_argument("--codec", default="conform", choices=["conform", "h264"],
                    help="output encoding")
    ap.add_argument("--paste-back-dir", default="",
                    help="also write the pixel-paste-back copy of every render here (same render)")
    args = ap.parse_args()

    spec = VARIANTS[args.variant]
    if args.variant == "exact" and args.track != "sim":
        sys.exit("variant `exact` is Kubric/sim-only (needs GT consequence field)")

    real_out = os.path.realpath(args.out_dir)
    if real_out.startswith(os.path.realpath(BENCH_ROOT) + os.sep):
        sys.exit(f"--out-dir must be OUTSIDE the benchmark tree: {real_out}")
    os.makedirs(real_out, exist_ok=True)
    pb_out = os.path.realpath(args.paste_back_dir) if args.paste_back_dir else ""
    if pb_out:
        os.makedirs(pb_out, exist_ok=True)

    def outputs_exist(sid):
        return os.path.exists(os.path.join(real_out, f"{sid}.mp4")) and \
            (not pb_out or os.path.exists(os.path.join(pb_out, f"{sid}.mp4")))

    jobs = load_jobs(args.track, args.sim_manifest or None, args.sim_data_root or None, args.real_root or None)
    if all(outputs_exist(sid) for sid, *_ in jobs) and not (args.limit or args.only):
        print(f"[ablate] all {len(jobs)} outputs exist in {real_out}; nothing to do", flush=True)
        return
    prompt_map = None
    if spec.get("prompt") == "shuffled":
        instr = {sid: ins for sid, _s, ins, _m in jobs}
        perm = derangement(list(instr))
        prompt_map = {sid: instr[perm[sid]] for sid in instr}
        with open(os.path.join(real_out, "derangement.json"), "w") as fh:
            json.dump({"seed": DERANGE_SEED, "track": args.track,
                       "permutation": perm,
                       "prompt_map": prompt_map}, fh, indent=1, ensure_ascii=False)

    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j[0] in keep]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[ablate] variant={args.variant} ({spec['desc']}) track={args.track} "
          f"n={len(jobs)} seed={args.seed}", flush=True)

    try:
        _claim = torch.empty(int(28 * 1024**3 // 2), dtype=torch.float16, device="cuda:0")
    except RuntimeError:
        try:
            _claim = torch.empty(int(4 * 1024**3 // 2), dtype=torch.float16, device="cuda:0")
        except RuntimeError as exc:
            sys.exit(f"GPU unavailable at startup (contended card) — fail-fast: {exc}")

    from predict_2b import Predictor2B, save_mp4
    del _claim
    predictor = Predictor2B(args.ckpt, steps=args.steps)

    log = open(os.path.join(real_out, "generate_log.jsonl"), "a")
    n_ok = n_fail = 0
    for i, (sid, src, instruction, gt_mask) in enumerate(jobs):
        out = os.path.join(real_out, f"{sid}.mp4")
        if outputs_exist(sid):
            print(f"[{i+1}/{len(jobs)}] {sid} skip (exists)", flush=True)
            continue
        kw = dict(seed=args.seed, mask_mode=spec["mask_mode"], tau=args.tau,
                  zero_edit_tokens=bool(spec.get("zero_edit_tokens")),
                  paste_back="both" if pb_out else bool(spec.get("paste_back")),
                  mo_dilate=args.mo_dilate, mo_hull=args.mo_hull)
        if args.mask_from:
            ext = torch.load(os.path.join(args.mask_from, f"{sid}.pt"), map_location="cpu")
            if args.mask_use in ("mo", "both"):
                kw["mo_override"] = ext["mo"].float()
            if args.mask_use in ("ma", "both"):
                kw["ma_override"] = ext["ma"].float()
        if spec.get("prompt") == "empty":
            kw["t5_prompt"] = ""
        elif spec.get("prompt") == "shuffled":
            kw["t5_prompt"] = prompt_map[sid]
        try:
            if spec.get("ma") == "gt":
                if not gt_mask or not os.path.exists(gt_mask):
                    raise FileNotFoundError(f"GT mask missing: {gt_mask}")
                kw["ma_override"] = load_gt_consequence(gt_mask, TARGET_F)
            video, mask_vid, aux = predictor.edit(src, instruction, **kw)
        except torch.OutOfMemoryError as exc:
            log.write(json.dumps({"i": i, "sample_id": sid, "status": "aborted_oom",
                                  "error": str(exc)[:800]}, ensure_ascii=False) + "\n")
            log.flush()
            sys.exit(f"FATAL: CUDA OOM on {sid} — aborting so the run can be retried "
                     f"on another card (rendered {n_ok} before dying): {exc}")
        except Exception as exc:                      # noqa: BLE001
            n_fail += 1
            rec = {"i": i, "sample_id": sid, "status": "failed",
                   "error": f"{type(exc).__name__}: {exc}"[:2000]}
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[{i+1}/{len(jobs)}] {sid} FAILED: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        pasted = aux.pop("_paste_back_video", None)
        if args.codec == "h264":
            write_h264(video, out)
            if pb_out:
                write_h264(pasted, os.path.join(pb_out, f"{sid}.mp4"))
            if args.save_mask:
                write_h264(mask_vid, os.path.join(real_out, f"{sid}_mask.mp4"))
        else:
            with tempfile.TemporaryDirectory() as td:
                raw = os.path.join(td, "raw.mp4")
                save_mp4(video, raw, fps=TARGET_FPS)
                conform(raw, out)
                if pb_out:
                    save_mp4(pasted, raw, fps=TARGET_FPS)
                    conform(raw, os.path.join(pb_out, f"{sid}.mp4"))
                if args.save_mask:
                    rawm = os.path.join(td, "rawm.mp4")
                    save_mp4(mask_vid, rawm, fps=TARGET_FPS)
                    conform(rawm, os.path.join(real_out, f"{sid}_mask.mp4"))
        n_ok += 1
        rec = {"i": i, "sample_id": sid, "status": "ok", "run_id": args.variant,
               "track": args.track, "instruction": instruction, "seed": args.seed, **aux}
        rec.pop("cot", None)
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
        print(f"[{i+1}/{len(jobs)}] {sid} mo={aux['mo_area']:.4f} "
              f"ma={aux['ma_area']:.4f} ma_used={aux['ma_used_area']:.4f} "
              f"gray={aux['gray_mean']:.4f}", flush=True)
    print(f"[ablate] done -> {real_out}  ok={n_ok} failed={n_fail}", flush=True)
    if jobs and n_ok == 0:
        sys.exit(f"FATAL: 0/{len(jobs)} clips produced in {real_out}")


if __name__ == "__main__":
    main()

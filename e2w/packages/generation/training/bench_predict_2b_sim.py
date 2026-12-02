"""Stage III inference on the CF-VEdit Bench simulation track."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TRAIN_DIR)

TARGET_W, TARGET_H, TARGET_F, TARGET_FPS = 832, 480, 21, 12


def conform(in_mp4, out_mp4):
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", in_mp4,
         "-vf", f"scale={TARGET_W}:{TARGET_H}:flags=bicubic,fps={TARGET_FPS}",
         "-frames:v", str(TARGET_F), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    samples = manifest["samples"]
    os.makedirs(args.scratch, exist_ok=True)
    print(f"[sim] {len(samples)} simulation tasks", flush=True)

    import torch
    try:
        _claim = torch.empty(int(28 * 1024**3 // 2), dtype=torch.float16, device="cuda:0")
    except RuntimeError as exc:
        sys.exit(f"GPU unavailable at startup (contended card) — fail-fast: {exc}")

    from predict_2b import Predictor2B, save_mp4
    del _claim
    predictor = Predictor2B(args.ckpt, steps=args.steps)
    log = open(os.path.join(args.scratch, "generate_log.jsonl"), "a")
    for index, sample in enumerate(samples):
        sid = sample["sample_id"]
        out = os.path.join(args.scratch, f"{sid}.mp4")
        if os.path.exists(out):
            print(f"[{index+1}/{len(samples)}] {sid} skip", flush=True)
            continue
        src = os.path.join(args.data_root, sample["assets"]["source"]["path"])
        video, _mask, aux = predictor.edit(src, sample["instruction"], seed=args.seed)
        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "raw.mp4")
            save_mp4(video, raw, fps=TARGET_FPS)
            conform(raw, out)
        log.write(json.dumps({"i": index, "sample_id": sid, **aux}) + "\n")
        log.flush()
        print(f"[{index+1}/{len(samples)}] {sid} mo={aux['mo_area']:.3f} ma={aux['ma_area']:.3f}", flush=True)
    print(f"[sim] done -> {args.scratch}", flush=True)


if __name__ == "__main__":
    main()

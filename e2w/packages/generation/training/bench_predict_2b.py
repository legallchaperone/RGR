"""Stage III inference on the CF-VEdit Bench real track."""
import argparse
import json
import os
CFV_REPO = os.environ.get("CFV_REPO", os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../../..")))
import subprocess
import sys
import tempfile

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TRAIN_DIR)

BENCH_ROOT = f"{CFV_REPO}/cf_vedit_bench"
TARGET_W, TARGET_H, TARGET_F, TARGET_FPS = 832, 480, 21, 12


def conform(in_mp4, out_mp4):
    """Force the benchmark contract: 832×480, exactly 21 frames, 12 fps, h264."""
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", in_mp4,
           "-vf", f"scale={TARGET_W}:{TARGET_H}:flags=bicubic,fps={TARGET_FPS}",
           "-frames:v", str(TARGET_F), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench-root", default=BENCH_ROOT)
    ap.add_argument("--scratch", required=True,
                    help="scratch dir for edited clips (MUST be outside the bench tree)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    real_scratch = os.path.realpath(args.scratch)
    if real_scratch.startswith(os.path.realpath(args.bench_root) + os.sep):
        sys.exit(f"--scratch must be OUTSIDE the benchmark tree: {real_scratch}")
    os.makedirs(real_scratch, exist_ok=True)

    manifest = os.path.join(args.bench_root, "manifest.jsonl")
    rows = [json.loads(l) for l in open(manifest) if l.strip()]
    removes = [r for r in rows if r["operation"] == "remove"]
    print(f"[bench] {len(rows)} samples, {len(removes)} remove (the rest fail as "
          "unsupported ops)", flush=True)

    from predict_2b import Predictor2B, save_mp4
    p = Predictor2B(args.ckpt, steps=args.steps)
    log = open(os.path.join(real_scratch, "generate_log.jsonl"), "a")
    for i, r in enumerate(removes):
        sid = r["sample_id"]
        src = os.path.join(args.bench_root, r["source_video"])
        vid, mask_vid, aux = p.edit(src, r["instruction"], seed=args.seed)
        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "raw.mp4")
            save_mp4(vid, raw, fps=TARGET_FPS)
            conform(raw, os.path.join(real_scratch, f"{sid}.mp4"))
            rawm = os.path.join(td, "rawm.mp4")
            save_mp4(mask_vid, rawm, fps=TARGET_FPS)
            conform(rawm, os.path.join(real_scratch, f"{sid}_mask.mp4"))
        rec = {"i": i, "sample_id": sid, "instruction": r["instruction"], **aux}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{i+1}/{len(removes)}] {sid} frames={aux['frames']} "
              f"hedit={aux['hedit_mode']} mo={aux['mo_area']:.3f} ma={aux['ma_area']:.3f}",
              flush=True)
    print(f"[bench] done -> {real_scratch}", flush=True)


if __name__ == "__main__":
    main()

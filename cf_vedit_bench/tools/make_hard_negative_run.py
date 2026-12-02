#!/usr/bin/env python3
"""Build deterministic hard-negative runs for judge calibration."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rubric import MAX_LEVEL  # noqa: E402
from bench import (  # noqa: E402
    BENCHMARK_VERSION,
    asset_bundle_sha256,
    effect_ids,
    load_contract_for_manifest_row,
    load_manifest,
    manifest_sha256,
    prediction_bundle_sha256,
    preserve_ids,
    sha256_file,
    utc_now,
    validate_run_name,
    write_json,
    write_jsonl,
)


def transform(source, destination, row, variant):
    if variant == "copy":
        shutil.copy2(source, destination)
        return
    if shutil.which("ffmpeg") is None:
        raise SystemExit(f"{variant} hard negatives require ffmpeg on PATH")
    if variant == "reverse":
        filters = "reverse"
    else:
        frame_count = row["video_meta"]["num_frames"]
        fps = row["video_meta"]["fps"]
        filters = f"select=eq(n\\,0),loop=loop={frame_count - 1}:size=1:start=0,setpts=N/{fps}/TB"
    command = ["ffmpeg", "-y", "-v", "error", "-i", str(source), "-vf", filters]
    if variant == "freeze":
        command.extend(["-frames:v", str(row["video_meta"]["num_frames"]), "-r", str(row["video_meta"]["fps"])])
    command.extend(["-an", str(destination)])
    subprocess.run(command, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create CF-VEdit hard-negative calibration run")
    parser.add_argument("--variant", choices=["copy", "freeze", "reverse"], required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run_name = args.run_name or f"hardneg_{args.variant}"
    validate_run_name(run_name)

    rows = load_manifest(validate=True)
    run_dir = ROOT / "predictions" / run_name
    results_dir = ROOT / "results" / run_name
    if run_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"refusing to overwrite existing run: {run_dir}")
        shutil.rmtree(run_dir)
    if results_dir.exists() and args.overwrite:
        shutil.rmtree(results_dir)
    videos_dir = run_dir / "videos"
    videos_dir.mkdir(parents=True)

    predictions = []
    gold = []
    for row in rows:
        sample_id = row["sample_id"]
        source = ROOT / row["source_video"]
        destination = videos_dir / f"{sample_id}.mp4"
        transform(source, destination, row, args.variant)
        predictions.append({"sample_id": sample_id, "video": f"videos/{sample_id}.mp4", "status": "ok"})
        contract = load_contract_for_manifest_row(row)
        raw_gold = {
            "sample_id": sample_id,
            "edit_score": 0,
            "preserve_scores": {item: MAX_LEVEL for item in preserve_ids(contract)},
            "effect_scores": {item: 0 for item in effect_ids(contract)},
            "temporal_consistency": MAX_LEVEL,
            "artifact_freedom": MAX_LEVEL,
            "short_reason": (
                f"deterministic {args.variant} hard negative; requested edit absent"
            ),
        }
        gold.append(raw_gold)

    write_jsonl(run_dir / "predictions.jsonl", predictions)
    write_json(run_dir / "run_meta.json", {
        "run_name": run_name,
        "model_name": f"hard_negative_{args.variant}",
        "model_version": "v0.2",
        "benchmark_version": BENCHMARK_VERSION,
        "manifest_sha256": manifest_sha256(),
        "asset_bundle_sha256": asset_bundle_sha256(rows),
        "training_data_declaration": {
            "status": "declared_clean",
            "source_datasets": [],
            "scene_groups": [],
            "notes": "Deterministic transform of benchmark sources; no learned model.",
        },
        "command": " ".join(sys.argv),
        "created_at": utc_now(),
        "num_samples": len(rows),
        "calibration_variant": args.variant,
    })
    gold_path = results_dir / "calibration_gold.jsonl"
    write_jsonl(gold_path, gold)
    write_json(results_dir / "calibration_gold_meta.json", {
        "run_name": run_name,
        "variant": args.variant,
        "benchmark_version": BENCHMARK_VERSION,
        "asset_bundle_sha256": asset_bundle_sha256(rows),
        "prediction_bundle_sha256": prediction_bundle_sha256(run_dir, predictions),
        "calibration_gold_sha256": sha256_file(gold_path),
        "created_at": utc_now(),
    })
    print(f"wrote predictions/{run_name} and results/{run_name}/calibration_gold.jsonl")
    print("Synthetic gold is a hard-negative check only; collect three human raters for full calibration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Turn finished Kubric renders into the simulation-track asset manifest."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kubric_bench.core import SIM_BENCHMARK_VERSION  # noqa: E402

MIN_CONSEQUENCE_FRAC = 0.004
DEFAULT_EPSILON = 1e-6
DEFAULT_DILATE_RADIUS = 8


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_removals(scene_dir):
    meta = json.loads((scene_dir / "metadata.json").read_text())
    for removal in meta["removals"]:
        quality = removal.get("quality", {})
        frac = quality.get("secondary_frac") or 0.0
        reference = scene_dir / f"rgb_removed__{removal['name']}.mp4"
        mask = scene_dir / f"mask__{removal['name']}.mp4"
        if not reference.exists() or not mask.exists():
            continue
        yield {
            "scene": scene_dir.name,
            "template": meta["template"],
            "split": meta.get("split", "heldout"),
            "removal": removal["name"],
            "instruction": removal.get("instruction", ""),
            "label": removal.get("label", ""),
            "consequence_frac": frac,
            "consequence_pixels": int(quality.get("secondary_pixel_count", 0)),
            "reference": reference,
            "mask": mask,
            "source": scene_dir / "rgb_full.mp4",
        }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-root", required=True)
    parser.add_argument("--output", default=str(ROOT / "kubric_bench" / "manifest.json"))
    parser.add_argument("--target-tasks", type=int, default=30)
    parser.add_argument("--min-consequence-frac", type=float, default=MIN_CONSEQUENCE_FRAC)
    parser.add_argument("--asset-split", default="test")
    args = parser.parse_args(argv)

    render_root = Path(args.render_root)
    scenes = sorted(p for p in render_root.glob("kubric_cf_v2_*") if (p / "metadata.json").exists())
    if not scenes:
        raise SystemExit(f"no rendered scenes under {render_root}")

    chosen = []
    rejected = []
    for scene_dir in scenes:
        removals = [
            candidate for candidate in candidate_removals(scene_dir)
            if candidate["consequence_pixels"] > 0
            and candidate["consequence_frac"] >= args.min_consequence_frac
        ]
        if not removals:
            rejected.append({"scene": scene_dir.name, "reason": "no measurable consequence"})
            continue
        chosen.append(max(removals, key=lambda candidate: candidate["consequence_frac"]))

    if len(chosen) > args.target_tasks:
        chosen.sort(key=lambda candidate: candidate["consequence_frac"], reverse=True)
        dropped = chosen[args.target_tasks:]
        chosen = chosen[: args.target_tasks]
        for candidate in dropped:
            rejected.append({
                "scene": candidate["scene"],
                "reason": f"over target-tasks; consequence {candidate['consequence_frac']:.5f}",
            })
    chosen.sort(key=lambda candidate: candidate["scene"])

    samples = []
    for candidate in chosen:
        scene_index = candidate["scene"].rsplit("_", 1)[-1]
        samples.append({
            "sample_id": f"kubric_{candidate['template']}_{scene_index}",
            "scene_group": candidate["scene"],
            "template": candidate["template"],
            "asset_split": args.asset_split,
            "removal": candidate["removal"],
            "instruction": candidate["instruction"],
            "target_ref": candidate["label"],
            "consequence_frac": candidate["consequence_frac"],
            "consequence_pixels": candidate["consequence_pixels"],
            "assets": {
                key: {
                    "path": str(candidate[key].relative_to(render_root)),
                    "sha256": sha256_file(candidate[key]),
                    "size": candidate[key].stat().st_size,
                }
                for key in ("source", "reference", "mask")
            },
        })

    manifest = {
        "schema_version": "physedit.kubric_manifest.v1",
        "benchmark_version": SIM_BENCHMARK_VERSION,
        "protocol": {
            "fps": 12,
            "num_frames": 21,
            "width": 832,
            "height": 480,
            "dilate_radius": DEFAULT_DILATE_RADIUS,
            "epsilon": DEFAULT_EPSILON,
            "min_consequence_frac": args.min_consequence_frac,
        },
        "selection": {
            "one_task_per_scene": True,
            "rule": "largest measurable consequence per scene",
            "rejected": rejected,
            "n_scenes_seen": len(scenes),
            "n_tasks": len(samples),
        },
        "samples": samples,
    }
    Path(args.output).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"scenes seen: {len(scenes)}; tasks: {len(samples)}; rejected: {len(rejected)}")
    if samples:
        fracs = [s["consequence_frac"] for s in samples]
        print(
            f"consequence footprint: min {min(fracs) * 100:.3f}% "
            f"mean {sum(fracs) / len(fracs) * 100:.3f}% max {max(fracs) * 100:.3f}%"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

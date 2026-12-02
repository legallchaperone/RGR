#!/usr/bin/env python3
"""Score a run on the paired-simulation track."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from kubric_bench import core, gain as gain_mod  # noqa: E402

CFV_DATA = os.environ.get("CFV_DATA", "data")
DEFAULT_DATA_ROOT = os.environ.get("KADATA", str(ROOT / "kubric_bench" / "assets"))
_LOCAL_DINOV2 = Path(CFV_DATA) / "hf-home" / "local" / "dinov2-small"
DEFAULT_DINOV2 = os.environ.get("DINOV2_PATH") or (
    str(_LOCAL_DINOV2) if _LOCAL_DINOV2.is_dir() else None
)


def missing_sim_assets(manifest, data_root):
    root = Path(data_root)
    return [
        sample["assets"][key]["path"]
        for sample in manifest["samples"]
        for key in core.ASSET_KEYS
        if not (root / sample["assets"][key]["path"]).is_file()
    ]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--clips", required=True, help="dir of <sample_id>.mp4")
    parser.add_argument("--manifest", default=str(ROOT / "kubric_bench" / "manifest.json"))
    parser.add_argument(
        "--data-root", default=DEFAULT_DATA_ROOT, required=DEFAULT_DATA_ROOT is None,
        help="simulation asset root; manifest asset paths are relative to it (default: kubric_bench/assets)",
    )
    parser.add_argument("--space", choices=["dinov2", "rgb"], default="dinov2")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dinov2-path", default=DEFAULT_DINOV2,
        help="local copy of facebook/dinov2-small (default: $DINOV2_PATH, else "
        "$CFV_DATA/hf-home/local/dinov2-small if it exists, else the Hugging Face Hub)",
    )
    args = parser.parse_args(argv)

    manifest = core.load_sim_manifest(args.manifest)
    missing_assets = missing_sim_assets(manifest, args.data_root)
    if missing_assets:
        raise SystemExit(
            f"error: {len(missing_assets)} simulation assets not found under "
            f"--data-root {args.data_root}; first: {missing_assets[0]}"
        )
    clips = Path(args.clips)
    outputs = {}
    for sample in manifest["samples"]:
        path = clips / f"{sample['sample_id']}.mp4"
        if path.exists() and path.stat().st_size > 0:
            outputs[sample["sample_id"]] = path
    print(f"[sim-eval] {len(outputs)}/{len(manifest['samples'])} clips present")

    if args.space == "dinov2":
        space = gain_mod.Dinov2Space(device=args.device, local_path=args.dinov2_path)
        diagnostic = gain_mod.RgbSpace()
    else:
        space = gain_mod.RgbSpace()
        diagnostic = None
    space.prepare()
    if diagnostic is not None:
        diagnostic.prepare()

    result = core.evaluate_sim_run(
        manifest, args.data_root, outputs, space=space, diagnostic_space=diagnostic
    )

    out_dir = ROOT / "results" / args.run / core.RESULT_RELATIVE
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
        for row in result["per_sample"]:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = result["summary"]
    summary["run_name"] = args.run
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    axes = summary["axes"]
    print(f"[sim-eval] {args.run}: "
          f"target={axes['target']} consequence={axes['consequence']} "
          f"preservation={axes['preservation']}")
    print(f"[sim-eval] S_sim = {summary['s_sim']}  "
          f"(scored {summary['n_scored']}/{summary['n']}, "
          f"min n_eff={summary['n_effective_consequence_min']})")
    print(f"[sim-eval] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Manifest, validation and scoring for the paired-simulation track."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import gain as gain_mod

__all__ = [
    "SIM_BENCHMARK_VERSION",
    "SimSample",
    "evaluate_sim_run",
    "load_sim_manifest",
    "sim_asset_index_sha256",
    "sim_run_dir",
]

SIM_BENCHMARK_VERSION = "physedit.kubric_paired.v1"
RESULT_RELATIVE = Path("benchmarks") / "kubric_sim"
SAMPLE_ID_PATTERN = re.compile(r"^kubric_[a-z0-9_]+$")
ASSET_KEYS = ("source", "reference", "mask")
AXIS_WEIGHTS = {"target": 0.2, "consequence": 0.5, "preservation": 0.3}
# Radius in source pixels for the protected region around target+consequence.
DILATE_RADIUS = 8


class SimValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class SimSample:
    sample_id: str
    scene_group: str
    template: str
    asset_split: str
    source_video: Path
    reference_video: Path
    mask_video: Path
    output_video: Path


def _require(condition, message):
    if not condition:
        raise SimValidationError(message)


def load_sim_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(manifest, dict), "simulation manifest must be an object")
    for key in ("schema_version", "benchmark_version", "protocol", "samples"):
        _require(key in manifest, f"simulation manifest missing {key!r}")
    _require(
        manifest["benchmark_version"] == SIM_BENCHMARK_VERSION,
        f"simulation manifest version {manifest['benchmark_version']!r} != {SIM_BENCHMARK_VERSION!r}",
    )
    protocol = manifest["protocol"]
    for key in ("fps", "num_frames", "width", "height", "dilate_radius", "epsilon"):
        _require(key in protocol, f"simulation protocol missing {key!r}")

    seen = set()
    scene_groups = set()
    for sample in manifest["samples"]:
        sample_id = sample.get("sample_id")
        _require(
            isinstance(sample_id, str) and SAMPLE_ID_PATTERN.match(sample_id),
            f"bad simulation sample_id: {sample_id!r}",
        )
        _require(sample_id not in seen, f"duplicate simulation sample_id: {sample_id}")
        seen.add(sample_id)
        for key in ("scene_group", "template", "asset_split", "assets"):
            _require(key in sample, f"{sample_id}: missing {key!r}")
        _require(
            sample["scene_group"] not in scene_groups,
            f"{sample_id}: scene_group {sample['scene_group']!r} already used; "
            "the simulation track takes one task per scene",
        )
        scene_groups.add(sample["scene_group"])
        assets = sample["assets"]
        for key in ASSET_KEYS:
            _require(key in assets, f"{sample_id}: missing asset {key!r}")
            for field in ("path", "sha256", "size"):
                _require(field in assets[key], f"{sample_id}.{key}: missing {field!r}")
        _require(
            int(sample.get("consequence_pixels", 0)) > 0,
            f"{sample_id}: no consequence pixels; such tasks must not enter the manifest",
        )
    return manifest


def sim_asset_index_sha256(manifest):
    """Hash the asset index, not the media."""
    import hashlib

    payload = json.dumps(
        {
            "benchmark_version": manifest["benchmark_version"],
            "protocol": manifest["protocol"],
            "samples": [
                {
                    "sample_id": sample["sample_id"],
                    "assets": {
                        key: {
                            "path": sample["assets"][key]["path"],
                            "sha256": sample["assets"][key]["sha256"],
                            "size": sample["assets"][key]["size"],
                        }
                        for key in ASSET_KEYS
                    },
                }
                for sample in manifest["samples"]
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sim_run_dir(repo_root, run_name, kind="predictions"):
    return Path(repo_root) / kind / run_name / RESULT_RELATIVE


def _axis_scores(per_sample):
    """Macro-mean each axis over scene groups, then weight into S_sim."""
    by_group = {}
    for row in per_sample:
        by_group.setdefault(row["scene_group"], []).append(row)

    def axis_mean(key):
        group_means = []
        for rows in by_group.values():
            values = [r[key] for r in rows if r.get(key) is not None]
            if values:
                group_means.append(sum(values) / len(values))
        return sum(group_means) / len(group_means) if group_means else None

    target = axis_mean("gain_target_clamped")
    consequence = axis_mean("gain_consequence_clamped")
    preservation = axis_mean("preservation")
    axes = {"target": target, "consequence": consequence, "preservation": preservation}
    if any(value is None for value in axes.values()):
        return axes, None
    total = sum(AXIS_WEIGHTS[name] * axes[name] for name in AXIS_WEIGHTS)
    return axes, total


def evaluate_sim_run(
    manifest,
    data_root,
    outputs_by_sample,
    *,
    space,
    diagnostic_space=None,
):
    """Score one run. ``outputs_by_sample`` maps sample_id -> output video path."""
    protocol = manifest["protocol"]
    width = int(protocol["width"])
    height = int(protocol["height"])
    frames = int(protocol["num_frames"])
    epsilon = float(protocol["epsilon"])
    radius = int(protocol["dilate_radius"])
    root = Path(data_root)

    rows = []
    for sample in manifest["samples"]:
        sample_id = sample["sample_id"]
        output = outputs_by_sample.get(sample_id)
        row = {
            "sample_id": sample_id,
            "scene_group": sample["scene_group"],
            "template": sample["template"],
            "asset_split": sample["asset_split"],
        }
        if output is None:
            rows.append({
                **row,
                "status": "missing",
                "gain_target": None, "gain_consequence": None,
                "gain_target_clamped": 0.0, "gain_consequence_clamped": 0.0,
                "preservation": 0.0,
            })
            continue

        factual = gain_mod.decode_video(
            root / sample["assets"]["source"]["path"], width, height, frames
        )
        counterfactual = gain_mod.decode_video(
            root / sample["assets"]["reference"]["path"], width, height, frames
        )
        mask_frames = gain_mod.decode_video(
            root / sample["assets"]["mask"]["path"], width, height, frames, gray=True
        )
        prediction = gain_mod.decode_video(Path(output), width, height, frames)

        target_mask = gain_mod.mask_from_levels(mask_frames, gain_mod.MASK_TARGET_LEVELS)
        consequence_mask = gain_mod.mask_from_levels(
            mask_frames, gain_mod.MASK_CONSEQUENCE_LEVELS
        )
        protected = gain_mod.dilate(target_mask | consequence_mask, radius)

        target = gain_mod.masked_gain(
            space, factual, counterfactual, prediction, target_mask, epsilon=epsilon
        )
        consequence = gain_mod.masked_gain(
            space, factual, counterfactual, prediction, consequence_mask, epsilon=epsilon
        )
        preserved = gain_mod.preservation(space, factual, prediction, protected)
        row.update({
            "status": "ok",
            "gain_target": target["gain"],
            "gain_consequence": consequence["gain"],
            "gain_target_clamped": max(0.0, target["gain"]) if target["gain"] is not None else 0.0,
            "gain_consequence_clamped": (
                max(0.0, consequence["gain"]) if consequence["gain"] is not None else 0.0
            ),
            "preservation": preserved["preservation"],
            "n_effective_target": target["n_effective"],
            "n_effective_consequence": consequence["n_effective"],
        })
        if diagnostic_space is not None:
            diag = gain_mod.masked_gain(
                diagnostic_space, factual, counterfactual, prediction,
                consequence_mask, epsilon=epsilon,
            )
            row[f"gain_consequence_{diagnostic_space.name}"] = diag["gain"]
        rows.append(row)

    axes, s_sim = _axis_scores(rows)
    scored = [row for row in rows if row["status"] == "ok"]
    summary = {
        "benchmark_version": SIM_BENCHMARK_VERSION,
        "asset_index_sha256": sim_asset_index_sha256(manifest),
        "representation_space": space.name,
        "diagnostic_space": diagnostic_space.name if diagnostic_space else None,
        "axis_weights": dict(AXIS_WEIGHTS),
        "axes": axes,
        "s_sim": s_sim,
        "n": len(rows),
        "n_scored": len(scored),
        "n_missing": len(rows) - len(scored),
        "n_scene_groups": len({row["scene_group"] for row in rows}),
        "n_effective_consequence_min": min(
            (row.get("n_effective_consequence", 0.0) for row in scored), default=None
        ),
        "combined_score": None,
    }
    return {"per_sample": rows, "summary": summary}

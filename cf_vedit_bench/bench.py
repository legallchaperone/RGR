#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import rubric
from prompt_contract import build_prompt_rows

# Preserve one module
# identity when this file is executed as a script instead of imported.
sys.modules.setdefault("bench", sys.modules[__name__])


ROOT = Path(__file__).resolve().parent
BENCHMARK_VERSION = "1.0.0"
CONTRACT_VERSION = "cf_vedit.contract.v1.0"
PROMPT_VERSION = "physedit_v1"
RUN_META_REQUIRED = {
    "run_name",
    "model_name",
    "model_version",
    "benchmark_version",
    "manifest_sha256",
    "asset_bundle_sha256",
    "training_data_declaration",
    "command",
    "created_at",
    "num_samples",
}
# Scalar rubric fields and their "worst" default.
JUDGE_SCALARS = {
    "edit_score": 0,
    "temporal_consistency": 0,
    "artifact_freedom": 0,
}
# Per-item rubric maps: judge field -> contract ID accessor.
JUDGE_SCORE_MAPS = ("preserve_scores", "effect_scores")
TRAINING_DATA_STATUSES = {"declared_clean", "known_overlap", "unknown"}
DEFAULT_VLM_MODEL = "google/gemini-2.5-pro"
HUMAN_AGREEMENT_THRESHOLD = rubric.ORDINAL_AGREEMENT_THRESHOLD
VLM_ACCURACY_THRESHOLD = rubric.ORDINAL_AGREEMENT_THRESHOLD
HARD_NEGATIVE_VARIANTS = {"copy", "freeze", "reverse"}


class ValidationError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def read_jsonl(path):
    if not path.exists():
        try:
            display_path = path.relative_to(ROOT)
        except ValueError:
            display_path = path
        raise ValidationError(f"missing JSONL file: {display_path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValidationError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_repo_path(rel_path):
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ValidationError(f"path must be relative to repo root: {rel_path}")
    resolved = (ROOT / rel).resolve()
    root = ROOT.resolve()
    if resolved != root and not str(resolved).startswith(str(root) + os.sep):
        raise ValidationError(f"path escapes repo root: {rel_path}")
    return resolved


def _type_matches(value, expected):
    if isinstance(expected, list):
        return any(_type_matches(value, item) for item in expected)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (isinstance(value, int) or isinstance(value, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    return True


def validate_against_schema(obj, schema, where="$"):
    expected_type = schema.get("type")
    if expected_type is not None and not _type_matches(obj, expected_type):
        raise ValidationError(f"{where}: expected type {expected_type}, got {type(obj).__name__}")

    if "enum" in schema and obj not in schema["enum"]:
        raise ValidationError(f"{where}: expected one of {schema['enum']}, got {obj!r}")

    if isinstance(obj, str):
        if "minLength" in schema and len(obj) < schema["minLength"]:
            raise ValidationError(f"{where}: string shorter than {schema['minLength']}")
        if "pattern" in schema and not re.match(schema["pattern"], obj):
            raise ValidationError(f"{where}: string does not match {schema['pattern']}")

    if isinstance(obj, list):
        if "minItems" in schema and len(obj) < schema["minItems"]:
            raise ValidationError(f"{where}: array shorter than {schema['minItems']}")
        item_schema = schema.get("items")
        if item_schema:
            for index, item in enumerate(obj):
                validate_against_schema(item, item_schema, f"{where}[{index}]")

    if isinstance(obj, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in obj:
                raise ValidationError(f"{where}: missing required field {key!r}")
        if "minProperties" in schema and len(obj) < schema["minProperties"]:
            raise ValidationError(f"{where}: object has fewer than {schema['minProperties']} properties")
        for key, child_schema in properties.items():
            if key in obj:
                validate_against_schema(obj[key], child_schema, f"{where}.{key}")
        additional = schema.get("additionalProperties")
        if additional is not None and additional is not True:
            for key, value in obj.items():
                if key in properties:
                    continue
                if additional is False:
                    raise ValidationError(f"{where}.{key}: additional property not allowed")
                validate_against_schema(value, additional, f"{where}.{key}")


def _unique_ids(items, field, sample_id):
    ids = [item.get("id") for item in items]
    duplicates = sorted(item_id for item_id, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValidationError(f"contract[{sample_id}].{field}: duplicate ids: {duplicates}")
    return ids


def effect_ids(contract, kind=None):
    return [
        item["id"]
        for item in contract.get("effects", [])
        if kind is None or item["kind"] == kind
    ]


def preserve_ids(contract):
    return [item["id"] for item in contract.get("preserve_items", [])]


def load_contract_for_manifest_row(row, validate=False):
    contract_path = resolve_repo_path(row["contract"])
    if not contract_path.exists():
        raise ValidationError(f"missing contract for {row['sample_id']}: {row['contract']}")
    contract = read_json(contract_path)
    if validate:
        schema = read_json(ROOT / "schemas" / "contract.schema.json")
        validate_against_schema(contract, schema, f"contract[{row['sample_id']}]")
        _unique_ids(contract["effects"], "effects", row["sample_id"])
        _unique_ids(contract["preserve_items"], "preserve_items", row["sample_id"])
    if contract["schema_version"] != CONTRACT_VERSION:
        raise ValidationError(f"contract version mismatch for {row['sample_id']}")
    if contract["sample_id"] != row["sample_id"]:
        raise ValidationError(f"contract sample_id mismatch for {row['sample_id']}")
    if contract["operation"] != row["operation"]:
        raise ValidationError(f"contract operation mismatch for {row['sample_id']}")
    if contract["target_ref"] != row["target_ref"]:
        raise ValidationError(f"contract target_ref mismatch for {row['sample_id']}")
    return contract


def load_manifest(validate=False):
    manifest_path = ROOT / "manifest.jsonl"
    rows = read_jsonl(manifest_path)
    if not validate:
        return rows

    schema = read_json(ROOT / "schemas" / "manifest.schema.json")
    seen = set()
    for index, row in enumerate(rows, start=1):
        validate_against_schema(row, schema, f"manifest row {index}")
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise ValidationError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)

        if row["operation"] != "remove":
            raise ValidationError(
                f"the benchmark is removal-only; {sample_id} uses {row['operation']!r}"
            )

        source_path = resolve_repo_path(row["source_video"])
        if not source_path.exists():
            raise ValidationError(f"missing source video for {sample_id}: {row['source_video']}")
        if source_path.name != f"{sample_id}.mp4":
            raise ValidationError(f"source video must be named {sample_id}.mp4")
        if any(row["video_meta"][key] <= 0 for key in ("fps", "num_frames", "width", "height")):
            raise ValidationError(f"video_meta values must be positive for {sample_id}")
        if row["source_variant"]["take"] <= 0:
            raise ValidationError(f"source_variant.take must be positive for {sample_id}")

        annotations = row.get("annotations", {})
        for key in ("target_mask", "affected_mask", "preserve_mask"):
            mask_path = annotations.get(key)
            if mask_path is not None and not resolve_repo_path(mask_path).exists():
                raise ValidationError(f"missing {key} for {sample_id}: {mask_path}")

        load_contract_for_manifest_row(row, validate=True)

    provenance_rows = read_jsonl(ROOT / "annotations" / "provenance.jsonl")
    provenance_counts = Counter(row.get("sample_id") for row in provenance_rows)
    duplicate_provenance = sorted(
        sample_id for sample_id, count in provenance_counts.items() if count > 1
    )
    if duplicate_provenance:
        raise ValidationError(f"duplicate provenance rows: {duplicate_provenance}")
    provenance_by_id = {row["sample_id"]: row for row in provenance_rows}
    missing_provenance = seen - set(provenance_by_id)
    extra_provenance = set(provenance_by_id) - seen
    if missing_provenance or extra_provenance:
        raise ValidationError(
            f"provenance sample mismatch; missing={sorted(missing_provenance)}, "
            f"extra={sorted(extra_provenance)}"
        )
    for row in rows:
        provenance = provenance_by_id[row["sample_id"]]
        if provenance.get("source_dataset") != row["source_dataset"]:
            raise ValidationError(f"provenance source_dataset mismatch for {row['sample_id']}")
        if provenance.get("scene_group") != row["scene_group"]:
            raise ValidationError(f"provenance scene_group mismatch for {row['sample_id']}")

    prompt_rows = read_jsonl(ROOT / "judges" / "vlm_prompts.jsonl")
    prompt_counts = Counter(row.get("sample_id") for row in prompt_rows)
    if set(prompt_counts) != seen or any(count != 1 for count in prompt_counts.values()):
        raise ValidationError("VLM prompt IDs must match manifest exactly and be unique")
    expected_prompts = build_prompt_rows(
        rows, load_contract_for_manifest_row, PROMPT_VERSION
    )
    if prompt_rows != expected_prompts:
        raise ValidationError(
            "stale VLM prompt content; run tools/generate_vlm_prompts.py"
        )
    return rows


def manifest_sha256():
    return sha256_file(ROOT / "manifest.jsonl")


def asset_bundle_paths(rows=None):
    rows = rows or load_manifest(validate=False)
    paths = {
        ROOT / "manifest.jsonl",
        ROOT / "annotations" / "provenance.jsonl",
        ROOT / "judges" / "vlm_prompts.jsonl",
        ROOT / "schemas" / "manifest.schema.json",
        ROOT / "schemas" / "contract.schema.json",
    }
    for row in rows:
        paths.add(resolve_repo_path(row["source_video"]))
        paths.add(resolve_repo_path(row["contract"]))
        for mask_path in row.get("annotations", {}).values():
            if mask_path is not None:
                paths.add(resolve_repo_path(mask_path))
    return sorted(paths, key=lambda path: str(path.relative_to(ROOT)))


def asset_bundle_sha256(rows=None):
    digest = hashlib.sha256()
    for path in asset_bundle_paths(rows):
        if not path.exists():
            raise ValidationError(f"missing benchmark asset: {path.relative_to(ROOT)}")
        relative = path.relative_to(ROOT).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def prediction_bundle_sha256(run_dir, predictions):
    paths = [run_dir / "predictions.jsonl", run_dir / "run_meta.json"]
    paths.extend(
        run_dir / row["video"]
        for row in predictions
        if row.get("status") == "ok" and row.get("video")
    )
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(run_dir).as_posix()):
        if not path.exists():
            raise ValidationError(f"missing prediction artifact: {path}")
        relative = path.relative_to(run_dir).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def total_effect_count(contract):
    return len(effect_ids(contract))


def all_effect_labels(contract):
    return effect_ids(contract)


def validate_training_data_declaration(declaration, manifest_rows):
    if not isinstance(declaration, dict):
        raise ValidationError("training_data_declaration must be an object")
    expected = {"status", "source_datasets", "scene_groups", "notes"}
    if set(declaration) != expected:
        raise ValidationError(
            f"training_data_declaration fields must be exactly {sorted(expected)}"
        )
    status = declaration["status"]
    if status not in TRAINING_DATA_STATUSES:
        raise ValidationError(f"unsupported training data status: {status!r}")
    datasets = declaration["source_datasets"]
    scene_groups = declaration["scene_groups"]
    if not isinstance(datasets, list) or not all(isinstance(item, str) for item in datasets):
        raise ValidationError("training_data_declaration.source_datasets must be strings")
    if not isinstance(scene_groups, list) or not all(isinstance(item, str) for item in scene_groups):
        raise ValidationError("training_data_declaration.scene_groups must be strings")
    if len(datasets) != len(set(datasets)) or len(scene_groups) != len(set(scene_groups)):
        raise ValidationError("training data declaration contains duplicate entries")
    benchmark_datasets = {
        _normalized_source_name(row["source_dataset"]) for row in manifest_rows
    }
    declared_datasets = {_normalized_source_name(item) for item in datasets}
    benchmark_groups = {
        _normalized_scene_group(row["scene_group"]) for row in manifest_rows
    }
    declared_groups = {_normalized_scene_group(item) for item in scene_groups}
    overlap = bool(
        benchmark_datasets.intersection(declared_datasets)
        or benchmark_groups.intersection(declared_groups)
    )
    if status == "declared_clean" and overlap:
        raise ValidationError("training data declared clean but overlaps benchmark dataset/scene groups")
    if status == "known_overlap" and not overlap:
        raise ValidationError("known_overlap declaration does not name an overlapping dataset/scene group")
    return {"status": status, "overlap": overlap, "benchmark_eligible": status == "declared_clean"}


def cmd_validate_manifest(_args):
    rows = load_manifest(validate=True)
    print(f"valid manifest rows: {len(rows)}")
    print(f"valid contracts: {len(rows)}")
    print(f"scene groups: {len({row['scene_group'] for row in rows})}")
    print(f"manifest_sha256: {manifest_sha256()}")
    print(f"asset_bundle_sha256: {asset_bundle_sha256(rows)}")
    return 0


def cmd_list(_args):
    rows = load_manifest(validate=True)
    print(f"samples: {len(rows)}")
    print(f"independent scene groups: {len({row['scene_group'] for row in rows})}")
    for key in ("split", "operation", "category", "difficulty", "identifiability"):
        counts = Counter(row.get(key, "<missing>") for row in rows)
        formatted = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
        print(f"{key}: {formatted}")
    return 0


def _normalized_source_name(value):
    normalized = re.sub(r"[^a-z0-9]+", "", str(value).lower())
    aliases = {
        "physicsiqverified": "physicsiq",
        "physicsiqbenchmarkverified": "physicsiq",
    }
    return aliases.get(normalized, normalized)


def _normalized_scene_group(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def cmd_audit_leakage(args):
    benchmark_rows = load_manifest(validate=True)
    benchmark_groups = {
        (_normalized_source_name(row["source_dataset"]), _normalized_scene_group(row["scene_group"]))
        for row in benchmark_rows
    }
    training_rows = read_jsonl(Path(args.training_manifest))
    overlaps = defaultdict(list)
    unscoped = 0
    for index, row in enumerate(training_rows, start=1):
        metadata = row.get("metadata", {}) if isinstance(row.get("metadata", {}), dict) else {}
        dataset = row.get("source_dataset") or metadata.get("source_dataset") or metadata.get("source")
        scene_group = row.get("scene_group") or metadata.get("scenario_group") or metadata.get("scene_group")
        if not dataset or not scene_group:
            unscoped += 1
            continue
        key = (_normalized_source_name(dataset), _normalized_scene_group(scene_group))
        if key in benchmark_groups:
            overlaps[f"{key[0]}/{key[1]}"].append(row.get("sample_id") or row.get("id") or index)
    report = {
        "training_manifest": str(Path(args.training_manifest)),
        "training_rows": len(training_rows),
        "unscoped_rows": unscoped,
        "overlap_scene_groups": dict(sorted(overlaps.items())),
        "passed": not overlaps and unscoped == 0,
    }
    if args.output:
        write_json(Path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def validate_run_name(run_name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise ValidationError(f"invalid run name: {run_name!r}")
    return run_name


def _validate_mp4_container(path, sample_id, expected_meta=None):
    if path.stat().st_size < 12:
        raise ValidationError(f"{sample_id}: predicted video is empty or truncated")
    with path.open("rb") as handle:
        header = handle.read(12)
    if header[4:8] != b"ftyp":
        raise ValidationError(f"{sample_id}: predicted video is not an MP4 container")
    if expected_meta is None or shutil.which("ffprobe") is None:
        return
    try:
        completed = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=avg_frame_rate,nb_read_frames,width,height",
                "-of", "json", str(path),
            ],
            check=True, capture_output=True, text=True,
        )
        stream = json.loads(completed.stdout)["streams"][0]
        numerator, denominator = stream["avg_frame_rate"].split("/", 1)
        actual_fps = float(numerator) / float(denominator)
        actual_frames = int(stream["nb_read_frames"])
    except (subprocess.CalledProcessError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{sample_id}: ffprobe could not decode predicted video") from exc
    expected = {
        "fps": float(expected_meta["fps"]),
        "num_frames": int(expected_meta["num_frames"]),
        "width": int(expected_meta["width"]),
        "height": int(expected_meta["height"]),
    }
    actual = {
        "fps": actual_fps,
        "num_frames": actual_frames,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }
    if abs(actual["fps"] - expected["fps"]) > 0.01 or any(
        actual[key] != expected[key] for key in ("num_frames", "width", "height")
    ):
        raise ValidationError(
            f"{sample_id}: video metadata mismatch; expected={expected}, actual={actual}"
        )


def validate_predictions(run_name):
    validate_run_name(run_name)
    rows = load_manifest(validate=True)
    sample_ids = {row["sample_id"] for row in rows}
    manifest_by_id = {row["sample_id"]: row for row in rows}
    run_dir = ROOT / "predictions" / run_name
    if not run_dir.exists():
        raise ValidationError(f"missing predictions run: predictions/{run_name}")
    videos_dir = run_dir / "videos"
    if not videos_dir.exists():
        raise ValidationError(f"missing predictions video directory: predictions/{run_name}/videos")

    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        raise ValidationError(f"missing run_meta.json for {run_name}")
    run_meta = read_json(meta_path)
    missing_meta = RUN_META_REQUIRED - set(run_meta)
    if missing_meta:
        raise ValidationError(f"run_meta missing required fields: {sorted(missing_meta)}")
    if run_meta["run_name"] != run_name:
        raise ValidationError(f"run_meta run_name does not match directory: {run_meta['run_name']} != {run_name}")
    if run_meta["benchmark_version"] != BENCHMARK_VERSION:
        raise ValidationError(
            f"benchmark_version mismatch: {run_meta['benchmark_version']} != {BENCHMARK_VERSION}"
        )
    if run_meta["manifest_sha256"] != manifest_sha256():
        raise ValidationError("run_meta manifest_sha256 does not match current manifest.jsonl")
    if run_meta["asset_bundle_sha256"] != asset_bundle_sha256(rows):
        raise ValidationError("run_meta asset_bundle_sha256 does not match benchmark assets")
    if run_meta["num_samples"] != len(rows):
        raise ValidationError(f"run_meta num_samples should be {len(rows)}")
    run_meta["leakage_audit"] = validate_training_data_declaration(
        run_meta["training_data_declaration"], rows
    )

    predictions = read_jsonl(run_dir / "predictions.jsonl")
    pred_counts = Counter(row.get("sample_id") for row in predictions)
    duplicate_ids = sorted(sid for sid, count in pred_counts.items() if count > 1)
    if duplicate_ids:
        raise ValidationError(
            f"duplicate sample_id rows in predictions.jsonl: {duplicate_ids}"
        )
    prediction_ids = set(pred_counts)
    if prediction_ids != sample_ids:
        missing = sorted(sample_ids - prediction_ids)
        extra = sorted(prediction_ids - sample_ids)
        raise ValidationError(f"prediction sample mismatch; missing={missing}, extra={extra}")

    for pred in predictions:
        sample_id = pred["sample_id"]
        status = pred.get("status")
        if not status:
            raise ValidationError(f"prediction missing status: {sample_id}")
        video = pred.get("video")
        if status == "ok":
            expected = f"videos/{sample_id}.mp4"
            if video != expected:
                raise ValidationError(f"{sample_id}: video must be {expected}, got {video!r}")
            video_path = run_dir / video
            if not video_path.exists():
                raise ValidationError(f"{sample_id}: missing predicted video {video}")
            _validate_mp4_container(
                video_path, sample_id, manifest_by_id[sample_id]["video_meta"]
            )
        elif video is not None:
            raise ValidationError(f"{sample_id}: failed predictions must use video=null")
    return rows, predictions, run_meta, run_dir


def cmd_validate(args):
    _rows, predictions, _run_meta, _run_dir = validate_predictions(args.run)
    ok_count = sum(1 for row in predictions if row.get("status") == "ok")
    failed_count = len(predictions) - ok_count
    print(f"valid predictions: {len(predictions)}")
    print(f"ok: {ok_count}")
    print(f"failed: {failed_count}")
    return 0


def empty_score_row(sample_id, judge, status, reason, contract=None):
    contract = contract or {"effects": [], "preserve_items": []}
    row = {
        "sample_id": sample_id,
        "judge": judge,
        "status": status,
        "missing": status != "ok",
        "preserve_scores": {item: 0 for item in preserve_ids(contract)},
        "preserve_total": len(preserve_ids(contract)),
        "effect_scores": {item: 0 for item in effect_ids(contract)},
        "effect_total": total_effect_count(contract),
        "short_reason": reason,
    }
    row.update(JUDGE_SCALARS)
    return row


def _rubric_value(raw, field, default):
    try:
        return rubric.validate_level(raw.get(field, default), f"judge row {field}")
    except rubric.RubricError as exc:
        raise ValidationError(str(exc)) from exc


def _validated_scores(raw, field, allowed_ids):
    """Every contract ID must carry a level -- no subsets."""
    scores = raw.get(field)
    if not isinstance(scores, dict):
        raise ValidationError(f"judge row {field} must be an object of ID -> 0-4 score")
    unknown = sorted(set(scores) - set(allowed_ids))
    if unknown:
        raise ValidationError(f"judge row {field} contains unknown IDs: {unknown}")
    missing = sorted(set(allowed_ids) - set(scores))
    if missing:
        raise ValidationError(f"judge row {field} is missing scores for IDs: {missing}")
    try:
        return {
            item: rubric.validate_level(scores[item], f"judge row {field}[{item}]")
            for item in allowed_ids
        }
    except rubric.RubricError as exc:
        raise ValidationError(str(exc)) from exc


def normalize_score_row(raw, sample_id, judge, status, contract):
    allowed_fields = {
        "sample_id", "annotator_id", "missing", "edit_score", "preserve_scores",
        "effect_scores", "temporal_consistency", "artifact_freedom", "short_reason",
    }
    unknown_fields = sorted(set(raw) - allowed_fields)
    if unknown_fields:
        raise ValidationError(f"judge row for {sample_id} has unknown fields: {unknown_fields}")
    for field in ("edit_score", "preserve_scores", "effect_scores", "temporal_consistency", "artifact_freedom"):
        if field not in raw:
            raise ValidationError(f"judge row for {sample_id} missing required field {field!r}")
    reason = raw.get("short_reason", "")
    if not isinstance(reason, str):
        raise ValidationError("judge row short_reason must be a string")
    row = empty_score_row(sample_id, judge, status, reason[:500], contract)
    row["missing"] = status != "ok" or bool(raw.get("missing", False))
    for field, default in JUDGE_SCALARS.items():
        row[field] = _rubric_value(raw, field, default)
    row["preserve_scores"] = _validated_scores(raw, "preserve_scores", preserve_ids(contract))
    row["effect_scores"] = _validated_scores(raw, "effect_scores", effect_ids(contract))
    _check_edit_floor_gate(row, sample_id)
    return row


def _check_edit_floor_gate(row, sample_id):
    """Nothing removed => no downstream consequence can be credited."""
    if row["edit_score"] == 0:
        claimed = sorted(item for item, score in row["effect_scores"].items() if score > 0)
        if claimed:
            raise ValidationError(
                f"judge row for {sample_id}: effect scores {claimed} claim downstream "
                "consequences while edit_score=0 (nothing was removed)"
            )


def baseline_score_row(sample_id, judge, status, contract, baseline_type):
    if status != "ok":
        return empty_score_row(
            sample_id, judge, status, "prediction missing or failed", contract
        )
    if baseline_type != "copy_source":
        raise ValidationError(
            "free_regen and other real baselines require an actual VLM or human judge"
        )
    raw = {
        "edit_score": 0,
        "preserve_scores": {item: rubric.MAX_LEVEL for item in preserve_ids(contract)},
        "effect_scores": {item: 0 for item in effect_ids(contract)},
        "temporal_consistency": rubric.MAX_LEVEL,
        "artifact_freedom": rubric.MAX_LEVEL,
        "short_reason": "copy_source smoke anchor preserves source but performs no edit",
    }
    return normalize_score_row(raw, sample_id, judge, status, contract)


def import_judge_output(path, rows, predictions, judge):
    imported = read_jsonl(path)
    counts = Counter(row.get("sample_id") for row in imported)
    duplicates = sorted(sample_id for sample_id, count in counts.items() if count > 1)
    if duplicates:
        raise ValidationError(f"duplicate sample_id rows in judge output: {duplicates}")
    expected_ids = {row["sample_id"] for row in rows}
    imported_ids = set(counts)
    extra = sorted(imported_ids - expected_ids, key=str)
    if extra:
        raise ValidationError(f"judge output contains unknown sample IDs: {extra}")
    raw_rows = {row["sample_id"]: row for row in imported}
    pred_by_id = {row["sample_id"]: row for row in predictions}
    scored = []
    for manifest_row in rows:
        sample_id = manifest_row["sample_id"]
        contract = load_contract_for_manifest_row(manifest_row)
        status = pred_by_id[sample_id].get("status", "failed")
        if sample_id in raw_rows:
            scored.append(normalize_score_row(raw_rows[sample_id], sample_id, judge, status, contract))
        else:
            scored.append(
                empty_score_row(
                    sample_id, judge, "missing_judge", "missing judge output", contract
                )
            )
    return scored


def _unlink_if_exists(*paths):
    for path in paths:
        path.unlink(missing_ok=True)


def invalidate_vlm_derivatives(results_dir):
    _unlink_if_exists(
        results_dir / "agreement.json",
        results_dir / "vlm_calibration.json",
        results_dir / "hard_negative_check.json",
        results_dir / "summary.vlm.json",
        results_dir / "leaderboard.vlm.md",
    )


def invalidate_human_derivatives(results_dir):
    _unlink_if_exists(
        results_dir / "agreement.json",
        results_dir / "vlm_calibration.json",
        results_dir / "human_per_sample.jsonl",
        results_dir / "human_consensus_meta.json",
        results_dir / "summary.human.json",
        results_dir / "leaderboard.human.md",
    )


def write_judge_meta(
    run_name,
    judge,
    run_meta,
    predictions,
    run_dir,
    baseline_type=None,
    judge_model=None,
    extra=None,
):
    prompt_path = ROOT / "judges" / "vlm_prompts.jsonl"
    prompt_hash = sha256_file(prompt_path) if prompt_path.exists() else None
    if judge_model is None:
        judge_model = "deterministic_baseline_anchor" if baseline_type else "external"
    results_dir = ROOT / "results" / run_name
    normalized_path = results_dir / per_sample_filename(judge)
    meta = {
        "run_name": run_name,
        "judge": judge,
        "created_at": utc_now(),
        "baseline_type": baseline_type,
        "backend": "deterministic_baseline_anchor" if baseline_type else "external",
        "judge_model": judge_model,
        "judge_version": BENCHMARK_VERSION,
        "temperature": 0,
        "prompt_sha256": prompt_hash,
        "asset_bundle_sha256": run_meta["asset_bundle_sha256"],
        "prediction_bundle_sha256": prediction_bundle_sha256(run_dir, predictions),
        "normalized_judge_sha256": sha256_file(normalized_path),
        "source_run_model": run_meta.get("model_name"),
        "source_run_version": run_meta.get("model_version"),
    }
    if extra:
        meta.update(extra)
    write_json(results_dir / f"{judge}_judge_meta.json", meta)


def run_openrouter_judge(rows, predictions, run_dir, raw_path, args):
    api_key = getattr(args, "api_key", None) or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValidationError(
            "VLM judge needs an OpenRouter API key: set OPENROUTER_API_KEY (or pass "
            f"--api-key). The only built-in VLM backend is OpenRouter (default model "
            f"{DEFAULT_VLM_MODEL}; override with --judge-model)."
        )
    sys.path.insert(0, str(ROOT))
    try:
        from judges import vlm_judge
    except ImportError as exc:
        raise ValidationError(f"could not import judges/vlm_judge.py: {exc}") from exc

    pred_by_id = {row["sample_id"]: row for row in predictions}
    try:
        results = vlm_judge.judge_predictions(
            ROOT, rows, pred_by_id, run_dir, api_key,
            model=args.judge_model, num_frames=args.frames,
            log=lambda message: print(message, file=sys.stderr),
        )
    except vlm_judge.JudgeError as exc:
        raise ValidationError(str(exc)) from exc
    vlm_judge.write_raw(raw_path, results)
    return results


def _validate_annotator_id(annotator_id):
    if not annotator_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", annotator_id):
        raise ValidationError("human judging requires a safe --annotator-id")
    return annotator_id


def cmd_score(args):
    rows, predictions, run_meta, run_dir = validate_predictions(args.run)
    results_dir = ROOT / "results" / args.run
    results_dir.mkdir(parents=True, exist_ok=True)

    annotator_id = None
    if args.judge == "human":
        annotator_id = _validate_annotator_id(args.annotator_id)
        if not args.judge_output:
            return launch_human_ui(args.run, annotator_id=annotator_id)

    judge_model = None
    judge_extra = None
    external_bytes = None
    if args.judge_output:
        external_path = Path(args.judge_output)
        scored = import_judge_output(external_path, rows, predictions, args.judge)
        external_bytes = external_path.read_bytes()
        baseline_type = None
        if args.judge == "vlm":
            if not args.judge_backend or not args.judge_model:
                raise ValidationError(
                    "external VLM judge output requires explicit --judge-backend and --judge-model"
                )
            if args.judge_temperature is None or not args.judge_prompt_sha256:
                raise ValidationError(
                    "external VLM judge output requires its actual prompt SHA-256 and temperature "
                    "via --judge-prompt-sha256 and --judge-temperature"
                )
            current_prompt_hash = sha256_file(ROOT / "judges" / "vlm_prompts.jsonl")
            if not re.fullmatch(r"[0-9a-f]{64}", args.judge_prompt_sha256):
                raise ValidationError("--judge-prompt-sha256 must be 64 lowercase hex characters")
            if args.judge_prompt_sha256 != current_prompt_hash:
                raise ValidationError(
                    "external VLM judge prompt SHA-256 does not match the current benchmark prompts"
                )
            if not 0.0 <= args.judge_temperature <= 100.0:
                raise ValidationError("--judge-temperature must be between 0 and 100")
            judge_model = args.judge_model
            judge_extra = {
                "backend": args.judge_backend,
                "temperature": float(args.judge_temperature),
                "prompt_sha256": args.judge_prompt_sha256,
                "external_configuration_declared": True,
                "raw_judge_output": "vlm_raw_judge.jsonl",
                "raw_judge_sha256": hashlib.sha256(external_bytes).hexdigest(),
                "external_source_name": external_path.name,
            }
    else:
        baseline_type = run_meta.get("baseline_type")
        if baseline_type == "copy_source" and not args.force_judge:
            pred_by_id = {row["sample_id"]: row for row in predictions}
            scored = []
            for manifest_row in rows:
                sample_id = manifest_row["sample_id"]
                contract = load_contract_for_manifest_row(manifest_row)
                status = pred_by_id[sample_id].get("status", "failed")
                scored.append(
                    baseline_score_row(
                        sample_id, args.judge, status, contract, baseline_type
                    )
                )
        elif args.judge == "vlm":
            args.judge_model = args.judge_model or DEFAULT_VLM_MODEL
            raw_path = results_dir / "vlm_raw_judge.jsonl"
            run_openrouter_judge(rows, predictions, run_dir, raw_path, args)
            scored = import_judge_output(raw_path, rows, predictions, args.judge)
            baseline_type = None
            judge_model = args.judge_model
            judge_extra = {
                "backend": "openrouter",
                "frames_per_video": args.frames,
                "raw_judge_output": "vlm_raw_judge.jsonl",
                "raw_judge_sha256": sha256_file(raw_path),
            }
        else:
            raise ValidationError(
                "human judging uses the built-in UI (omit --judge-output) or pass "
                "--judge-output with reproducible judge JSONL"
            )

    if args.judge == "human":
        invalidate_human_derivatives(results_dir)
        for row in scored:
            row["annotator_id"] = annotator_id
        human_dir = results_dir / "human"
        output_path = human_dir / f"{annotator_id}.jsonl"
        write_jsonl(output_path, scored)
        meta = {
            "annotator_id": annotator_id,
            "created_at": utc_now(),
            "run_name": args.run,
            "benchmark_version": BENCHMARK_VERSION,
            "asset_bundle_sha256": run_meta["asset_bundle_sha256"],
            "prediction_bundle_sha256": prediction_bundle_sha256(run_dir, predictions),
            "normalized_judge_sha256": sha256_file(output_path),
        }
        if external_bytes is not None:
            raw_path = human_dir / f"{annotator_id}.raw.jsonl"
            raw_path.write_bytes(external_bytes)
            meta.update({
                "backend": "external_file",
                "raw_judge_output": raw_path.name,
                "raw_judge_sha256": hashlib.sha256(external_bytes).hexdigest(),
            })
        write_json(human_dir / f"{annotator_id}.meta.json", meta)
    else:
        invalidate_vlm_derivatives(results_dir)
        raw_path = results_dir / "vlm_raw_judge.jsonl"
        if external_bytes is not None:
            raw_path.write_bytes(external_bytes)
        elif baseline_type:
            raw_path.unlink(missing_ok=True)
        output_path = results_dir / "per_sample.jsonl"
        write_jsonl(output_path, scored)
        write_judge_meta(
            args.run,
            args.judge,
            run_meta,
            predictions,
            run_dir,
            baseline_type,
            judge_model,
            judge_extra,
        )
    print(f"wrote results: {output_path.relative_to(ROOT)}")
    return 0


def per_sample_metrics(score_row, contract):
    # Re-validate the stored row: a hand-edited per_sample.jsonl must not score.
    for field, default in JUDGE_SCALARS.items():
        _rubric_value(score_row, field, default)
    preserve_scores = _validated_scores(score_row, "preserve_scores", preserve_ids(contract))
    effect_scores = _validated_scores(score_row, "effect_scores", effect_ids(contract))
    _check_edit_floor_gate(
        {"edit_score": _rubric_value(score_row, "edit_score", 0), "effect_scores": effect_scores},
        score_row.get("sample_id", "?"),
    )
    missing = bool(score_row.get("missing")) or score_row.get("status") != "ok"
    if missing:
        return {
            "preservation_axis": 0.0,
            "consequence_axis": 0.0,
            "physical_effect": 0.0,
            "edit_success": 0.0,
            "quality": 0.0,
            "missing": True,
        }

    edit_score = _rubric_value(score_row, "edit_score", 0)
    preservation = _mean_level(preserve_scores.values())
    consequence = _mean_level(effect_scores.values())
    physical_ids = set(effect_ids(contract, kind="physical"))
    physical = _mean_level(
        score for item, score in effect_scores.items() if item in physical_ids
    )
    temporal = _rubric_value(score_row, "temporal_consistency", 0)
    artifact_freedom = _rubric_value(score_row, "artifact_freedom", 0)
    return {
        "preservation_axis": preservation,
        "consequence_axis": consequence,
        "physical_effect": physical,
        "edit_success": rubric.normalize(edit_score, "edit_score"),
        "quality": (rubric.normalize(temporal) + rubric.normalize(artifact_freedom)) / 2.0,
        "missing": False,
    }


def _mean_level(levels):
    """Mean of 0-4 levels on [0, 1]; an empty item set scores 0."""
    levels = list(levels)
    if not levels:
        return 0.0
    return rubric.normalize_scores({index: level for index, level in enumerate(levels)})


def mean(values):
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


def rounded(value):
    return round(float(value), 6)


def aggregate_metrics(metrics):
    metrics = list(metrics)
    n = len(metrics)
    missing = sum(1 for row in metrics if row["missing"])
    return {
        "n": n,
        "missing": missing,
        "failure_rate": rounded(missing / n) if n else 0.0,
        "preservation_axis": rounded(mean(row["preservation_axis"] for row in metrics)),
        "consequence_axis": rounded(mean(row["consequence_axis"] for row in metrics)),
        "physical_effect": rounded(mean(row["physical_effect"] for row in metrics)),
        "edit_success": rounded(mean(row["edit_success"] for row in metrics)),
        "quality": rounded(mean(row["quality"] for row in metrics)),
    }


def aggregate_scene_groups(manifest_rows, metrics_by_id):
    grouped = defaultdict(list)
    for row in manifest_rows:
        grouped[(row["source_dataset"], row["scene_group"])].append(
            metrics_by_id[row["sample_id"]]
        )
    per_scene = {"/".join(key): aggregate_metrics(values) for key, values in grouped.items()}
    metric_names = (
        "failure_rate", "preservation_axis", "consequence_axis", "physical_effect",
        "edit_success", "quality",
    )
    selected_metrics = [metrics_by_id[row["sample_id"]] for row in manifest_rows]
    result = {
        "n": len(manifest_rows),
        "n_scene_groups": len(per_scene),
        "missing": sum(1 for row in selected_metrics if row["missing"]),
    }
    for name in metric_names:
        result[name] = rounded(mean(scene[name] for scene in per_scene.values()))
    return result, dict(sorted(per_scene.items()))


def per_sample_filename(judge):
    return "human_per_sample.jsonl" if judge == "human" else "per_sample.jsonl"


def load_primary_scores(run_name, judge="vlm"):
    filename = per_sample_filename(judge)
    result_path = ROOT / "results" / run_name / filename
    if not result_path.exists():
        hint = ""
        other_judge = "vlm" if judge == "human" else "human"
        if (ROOT / "results" / run_name / per_sample_filename(other_judge)).exists():
            hint = f" (found {other_judge} results; try: report {run_name} --judge {other_judge})"
        raise ValidationError(
            f"missing {judge} per-sample results: results/{run_name}/{filename}{hint}"
        )
    return read_jsonl(result_path)


from calibration import (
    agreement_between,
    calibration_is_current,
    cmd_agree,
    cmd_calibrate_vlm,
    cmd_check_hard_negative,
    cmd_human_consensus,
    current_human_consensus_binding,
    current_vlm_binding,
)


def build_summary(run_name, score_rows, judge="vlm"):
    validated = validate_predictions(run_name)
    manifest_rows, _predictions, run_meta, _run_dir = validated
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    score_counts = Counter(row.get("sample_id") for row in score_rows)
    duplicates = sorted(sample_id for sample_id, count in score_counts.items() if count > 1)
    if duplicates:
        raise ValidationError(f"duplicate score rows: {duplicates}")
    extra_scores = sorted(set(score_counts) - set(manifest_by_id), key=str)
    if extra_scores:
        raise ValidationError(f"score results contain unknown sample IDs: {extra_scores}")
    score_by_id = {row["sample_id"]: row for row in score_rows}

    metrics_by_id = {}
    for sample_id, manifest_row in manifest_by_id.items():
        contract = load_contract_for_manifest_row(manifest_row)
        score_row = score_by_id.get(sample_id)
        if score_row is None:
            score_row = empty_score_row(
                sample_id, judge, "failed", "missing per-sample result", contract
            )
        metrics_by_id[sample_id] = per_sample_metrics(score_row, contract)

    summary, by_scene = aggregate_scene_groups(manifest_rows, metrics_by_id)
    summary["task_weighted"] = aggregate_metrics(metrics_by_id.values())
    summary["by_scene_group"] = by_scene
    summary["run_name"] = run_name
    summary["judge"] = judge
    summary["benchmark_version"] = BENCHMARK_VERSION
    summary["created_at"] = utc_now()
    summary["leakage_audit"] = run_meta["leakage_audit"]

    for group_key in ("category", "operation", "difficulty"):
        grouped_rows = defaultdict(list)
        for row in manifest_rows:
            grouped_rows[row[group_key]].append(row)
        summary[f"by_{group_key}"] = {
            group: aggregate_scene_groups(group_rows, metrics_by_id)[0]
            for group, group_rows in sorted(grouped_rows.items())
        }

    agreement_path = ROOT / "results" / run_name / "agreement.json"
    if agreement_path.exists():
        summary["human_vlm_agreement"] = read_json(agreement_path)
    calibration_path = ROOT / "results" / run_name / "vlm_calibration.json"
    calibration_passed = False
    calibration_status = "missing"
    if calibration_path.exists():
        calibration_passed = calibration_is_current(run_name, read_json(calibration_path))
        calibration_status = "passed" if calibration_passed else "stale_or_failed"
    human_meta_path = ROOT / "results" / run_name / "human_consensus_meta.json"
    human_meta = read_json(human_meta_path) if human_meta_path.exists() else {}
    try:
        current_human_consensus_binding(run_name, validated)
        human_binding_current = True
    except (ValidationError, OSError):
        human_binding_current = False
    human_ready = bool(
        human_binding_current
        and human_meta.get("num_raters", 0) >= 3
        and human_meta.get("pairwise_accuracy", 0.0) >= HUMAN_AGREEMENT_THRESHOLD
    )
    judge_eligible = human_ready if judge == "human" else calibration_passed
    summary["judge_calibrated"] = judge_eligible
    summary["calibration_status"] = calibration_status if judge == "vlm" else "not_applicable"
    summary["evaluation_mode"] = (
        "human_consensus" if judge == "human" and human_ready
        else "human_diagnostic" if judge == "human"
        else "calibrated_vlm" if calibration_passed
        else "automatic_diagnostic"
    )
    summary["benchmark_eligible"] = bool(
        run_meta["leakage_audit"]["benchmark_eligible"] and judge_eligible
    )
    return summary


def write_leaderboard(run_name, summary):
    agreement = summary.get("human_vlm_agreement", {})
    agreement_value = agreement.get("overall_accuracy", "")
    lines = [
        "# CF-VEdit Leaderboard",
        "",
        "| run | judge | preservation | consequence | physical | edit_success | quality | n | missing | failure_rate | human_vlm_accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {run_name} | {summary.get('judge', 'vlm')} | "
            f"{summary['preservation_axis']:.3f} | "
            f"{summary['consequence_axis']:.3f} | {summary['physical_effect']:.3f} | "
            f"{summary['edit_success']:.3f} | {summary['quality']:.3f} | "
            f"{summary['n']} | {summary['missing']} | {summary['failure_rate']:.3f} | "
            f"{agreement_value} |"
        ),
        "",
        f"Eligibility: {'leaderboard' if summary.get('benchmark_eligible') else 'diagnostic only'}.",
        "Scope notes: scores are macro-averaged over scene groups; the benchmark is removal-only.",
    ]
    path = ROOT / "results" / run_name / f"leaderboard.{summary.get('judge', 'vlm')}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_overall(args):
    import composite

    validated = validate_predictions(args.run)
    if args.judge == "vlm":
        current_vlm_binding(args.run, validated)
    else:
        current_human_consensus_binding(args.run, validated)
    real_rows_raw = load_primary_scores(args.run, args.judge)
    real_summary = build_summary(args.run, real_rows_raw, args.judge)

    manifest_by_id = {row["sample_id"]: row for row in validated[0]}
    real_rows = []
    for score_row in real_rows_raw:
        manifest_row = manifest_by_id[score_row["sample_id"]]
        metrics = per_sample_metrics(
            score_row, load_contract_for_manifest_row(manifest_row)
        )
        if not metrics["missing"]:
            real_rows.append({"scene_group": manifest_row["scene_group"], **metrics})

    sim_dir = ROOT / "results" / args.run / "benchmarks" / "kubric_sim"
    sim_summary_path = sim_dir / "summary.json"
    if not sim_summary_path.exists():
        raise ValidationError(
            f"missing simulation-track results: {sim_summary_path}. "
            "The overall score needs both tracks; score the simulation track first "
            "(evaluate_sim_track.py)."
        )
    sim_summary = read_json(sim_summary_path)
    sim_rows = read_jsonl(sim_dir / "per_sample.jsonl")

    result = composite.build_composite(real_summary, real_rows, sim_summary, sim_rows)
    result["run_name"] = args.run
    result["created_at"] = utc_now()
    write_json(ROOT / "results" / args.run / "composite.json", result)
    print(
        f"S_overall = {result['s_overall']:.4f} "
        f"(sim {result['tracks']['sim']['score']:.4f}, real {result['tracks']['real']['score']:.4f}); "
        f"null baseline {composite.NULL_BASELINE}"
    )
    print(f"wrote results/{args.run}/composite.json")
    return 0


def cmd_report(args):
    validated = validate_predictions(args.run)
    if args.judge == "vlm":
        current_vlm_binding(args.run, validated)
    else:
        current_human_consensus_binding(args.run, validated)
    score_rows = load_primary_scores(args.run, args.judge)
    summary = build_summary(args.run, score_rows, args.judge)
    summary_name = f"summary.{args.judge}.json"
    leaderboard_name = f"leaderboard.{args.judge}.md"
    write_json(ROOT / "results" / args.run / summary_name, summary)
    write_leaderboard(args.run, summary)
    print(f"wrote summary: results/{args.run}/{summary_name}")
    print(f"wrote leaderboard: results/{args.run}/{leaderboard_name}")
    return 0


def validate_runtime_output_path(output_path, run_name):
    """Allow repo-external output or this run's results; reject every asset path."""
    validate_run_name(run_name)
    resolved = Path(output_path).resolve()
    root = ROOT.resolve()
    current_results = (ROOT / "results" / run_name).resolve()
    inside_repo = resolved == root or str(resolved).startswith(str(root) + os.sep)
    inside_current_results = resolved == current_results or str(resolved).startswith(
        str(current_results) + os.sep
    )
    if inside_repo and not inside_current_results:
        raise ValidationError(
            "runtime output inside the repo must stay under current run results"
        )
    return resolved


def cmd_visualize(args):
    results_dir = ROOT / "results" / args.run
    judge = "vlm" if args.mode == "automatic" else "human"
    validated = validate_predictions(args.run)
    if judge == "vlm":
        current_vlm_binding(args.run, validated)
    else:
        current_human_consensus_binding(args.run, validated)

    summary = build_summary(args.run, load_primary_scores(args.run, judge), judge)
    if args.mode == "automatic":
        summary = dict(summary)
        summary["source_evaluation_mode"] = summary["evaluation_mode"]
        summary["source_benchmark_eligible"] = summary["benchmark_eligible"]
        summary["benchmark_eligible"] = False
        summary["judge_calibrated"] = False
        summary["evaluation_mode"] = "automatic_diagnostic"
        summary_path = results_dir / "summary.automatic.json"
    else:
        summary_path = results_dir / "summary.human.json"
    write_json(summary_path, summary)

    human_meta = None
    vlm_summary = None
    agreement = None
    if args.mode == "human":
        human_meta = read_json(results_dir / "human_consensus_meta.json")
        vlm_path = results_dir / "per_sample.jsonl"
        if vlm_path.exists():
            try:
                current_vlm_binding(args.run, validated)
            except ValidationError:
                vlm_summary = None
            else:
                vlm_rows = read_jsonl(vlm_path)
                vlm_summary = build_summary(args.run, vlm_rows, "vlm")
                agreement = agreement_between(
                    vlm_rows,
                    read_jsonl(results_dir / "human_per_sample.jsonl"),
                    args.run,
                )

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = results_dir / f"visualization.{args.mode}.svg"
    if output_path.suffix.lower() != ".svg":
        raise ValidationError("visualization output must use the .svg image extension")
    output_path = validate_runtime_output_path(output_path, args.run)

    try:
        from visualize_results import render_result_svg
    except ImportError as exc:
        raise ValidationError(f"could not import visualization renderer: {exc}") from exc
    render_result_svg(
        output_path,
        run_name=args.run,
        mode=args.mode,
        summary=summary,
        summary_sha256=sha256_file(summary_path),
        human_meta=human_meta,
        vlm_summary=vlm_summary,
        agreement=agreement,
    )
    try:
        display_path = output_path.relative_to(ROOT)
    except ValueError:
        display_path = output_path
    print(f"wrote visualization: {display_path}")
    return 0


from human_judge import launch_human_ui

def build_parser():
    parser = argparse.ArgumentParser(description="CF-VEdit benchmark CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_manifest = subparsers.add_parser("validate-manifest")
    validate_manifest.set_defaults(func=cmd_validate_manifest)

    list_parser = subparsers.add_parser("list")
    list_parser.set_defaults(func=cmd_list)

    leakage = subparsers.add_parser("audit-leakage")
    leakage.add_argument("--training-manifest", required=True)
    leakage.add_argument("--output", default=None)
    leakage.set_defaults(func=cmd_audit_leakage)

    validate = subparsers.add_parser("validate")
    validate.add_argument("run")
    validate.set_defaults(func=cmd_validate)

    score = subparsers.add_parser("score")
    score.add_argument("run")
    score.add_argument("--judge", choices=["vlm", "human"], required=True)
    score.add_argument(
        "--annotator-id",
        default=None,
        help="required stable ID for each independent human rater",
    )
    score.add_argument(
        "--force-judge",
        action="store_true",
        help="run the actual judge even for the copy_source offline smoke anchor",
    )
    score.add_argument(
        "--judge-output",
        help="JSONL file with judge rows using the shared per-sample schema "
        "(overrides the built-in OpenRouter VLM / human UI judge)",
    )
    score.add_argument(
        "--api-key",
        default=None,
        help="OpenRouter API key for the VLM judge (defaults to OPENROUTER_API_KEY)",
    )
    score.add_argument(
        "--judge-model",
        default=None,
        help=f"judge model identifier (built-in OpenRouter default: {DEFAULT_VLM_MODEL})",
    )
    score.add_argument(
        "--judge-backend",
        default=None,
        help="required backend identifier when importing external VLM judge output",
    )
    score.add_argument(
        "--judge-temperature",
        type=float,
        default=None,
        help="actual temperature used to create imported external VLM output",
    )
    score.add_argument(
        "--judge-prompt-sha256",
        default=None,
        help="SHA-256 of the exact benchmark prompt file used by an external VLM judge",
    )
    score.add_argument(
        "--frames",
        type=int,
        default=8,
        help="frames sampled per video for the VLM judge",
    )
    score.set_defaults(func=cmd_score)

    report = subparsers.add_parser("report")
    report.add_argument("run")
    report.add_argument(
        "--judge",
        choices=["vlm", "human"],
        default="vlm",
        help="which judge's per-sample results to aggregate (default: vlm)",
    )
    report.set_defaults(func=cmd_report)

    overall = subparsers.add_parser(
        "overall", help="combine the real and simulation tracks into S_overall (see composite.py)"
    )
    overall.add_argument("run")
    overall.add_argument("--judge", choices=["vlm", "human"], default="vlm")
    overall.set_defaults(func=cmd_overall)

    visualize = subparsers.add_parser("visualize")
    visualize.add_argument("run")
    visualize.add_argument(
        "--mode",
        choices=["automatic", "human"],
        required=True,
        help="automatic renders VLM diagnostic results; human renders consensus results",
    )
    visualize.add_argument(
        "--output",
        default=None,
        help="optional .svg output path (default: results/<run>/visualization.<mode>.svg)",
    )
    visualize.set_defaults(func=cmd_visualize)

    consensus = subparsers.add_parser("human-consensus")
    consensus.add_argument("run")
    consensus.add_argument("--min-raters", type=int, default=3)
    consensus.set_defaults(func=cmd_human_consensus)

    agree = subparsers.add_parser("agree")
    agree.add_argument("run")
    agree.set_defaults(func=cmd_agree)

    check_hard_negative = subparsers.add_parser("check-hard-negative")
    check_hard_negative.add_argument("run")
    check_hard_negative.add_argument("--min-accuracy", type=float, default=VLM_ACCURACY_THRESHOLD)
    check_hard_negative.set_defaults(func=cmd_check_hard_negative)

    calibrate = subparsers.add_parser("calibrate-vlm")
    calibrate.add_argument("run")
    calibrate.add_argument("--min-accuracy", type=float, default=VLM_ACCURACY_THRESHOLD)
    calibrate.add_argument(
        "--min-human-agreement", type=float, default=HUMAN_AGREEMENT_THRESHOLD
    )
    calibrate.add_argument(
        "--hard-negative-run",
        action="append",
        default=[],
        help="repeat for exactly one copy, freeze, and reverse hard-negative run",
    )
    calibrate.set_defaults(func=cmd_calibrate_vlm)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

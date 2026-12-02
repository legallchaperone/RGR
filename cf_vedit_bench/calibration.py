"""Hash-bound judge evidence, human consensus, and VLM calibration."""

from collections import Counter, defaultdict

import rubric

__all__ = [
    "agreement_between",
    "calibration_is_current",
    "cmd_agree",
    "cmd_calibrate_vlm",
    "cmd_check_hard_negative",
    "cmd_human_consensus",
    "current_human_consensus_binding",
    "current_vlm_binding",
]

_CORE_NAMES = (
    "BENCHMARK_VERSION", "HARD_NEGATIVE_VARIANTS", "HUMAN_AGREEMENT_THRESHOLD",
    "ROOT", "VLM_ACCURACY_THRESHOLD", "ValidationError", "asset_bundle_sha256",
    "effect_ids", "invalidate_human_derivatives", "load_contract_for_manifest_row",
    "load_manifest", "mean", "normalize_score_row", "prediction_bundle_sha256",
    "preserve_ids", "read_json", "read_jsonl", "rounded", "sha256_file",
    "utc_now", "validate_predictions", "write_json", "write_jsonl",
)


def _load_core():
    import bench

    globals().update({name: getattr(bench, name) for name in _CORE_NAMES})


def current_vlm_binding(run_name, validated=None):
    _load_core()
    if validated is None:
        validated = validate_predictions(run_name)
    _rows, predictions, run_meta, run_dir = validated
    results_dir = ROOT / "results" / run_name
    score_path = results_dir / "per_sample.jsonl"
    meta_path = results_dir / "vlm_judge_meta.json"
    if not score_path.exists() or not meta_path.exists():
        raise ValidationError(f"missing VLM judge evidence for {run_name}")
    meta = read_json(meta_path)
    expected_prediction_hash = prediction_bundle_sha256(run_dir, predictions)
    expected_score_hash = sha256_file(score_path)
    if meta.get("asset_bundle_sha256") != run_meta["asset_bundle_sha256"]:
        raise ValidationError("VLM judge metadata is bound to different benchmark assets")
    if meta.get("prediction_bundle_sha256") != expected_prediction_hash:
        raise ValidationError("VLM judge metadata is bound to different predictions")
    if meta.get("normalized_judge_sha256") != expected_score_hash:
        raise ValidationError("VLM judge metadata is bound to different normalized output")
    if (
        meta.get("baseline_type") is None
        and (meta.get("backend") != "openrouter" or "external_source_name" in meta)
        and meta.get("external_configuration_declared") is not True
    ):
        raise ValidationError("external VLM judge metadata lacks declared prompt/temperature provenance")
    binding = {
        "run_name": run_name,
        "benchmark_version": BENCHMARK_VERSION,
        "asset_bundle_sha256": run_meta["asset_bundle_sha256"],
        "prediction_bundle_sha256": expected_prediction_hash,
        "normalized_judge_sha256": expected_score_hash,
        "judge_meta_sha256": sha256_file(meta_path),
    }
    raw_name = meta.get("raw_judge_output")
    if raw_name:
        raw_path = results_dir / raw_name
        if not raw_path.exists():
            raise ValidationError("VLM raw judge artifact is missing")
        raw_hash = sha256_file(raw_path)
        if meta.get("raw_judge_sha256") != raw_hash:
            raise ValidationError("VLM raw judge artifact hash does not match metadata")
        binding["raw_judge_sha256"] = raw_hash
    elif meta.get("baseline_type") is None:
        raise ValidationError("non-baseline VLM judge metadata must name a raw artifact")
    return binding


def human_rater_binding(run_name, annotator, run_meta, predictions, run_dir):
    _load_core()
    human_dir = ROOT / "results" / run_name / "human"
    label_path = human_dir / f"{annotator}.jsonl"
    meta_path = human_dir / f"{annotator}.meta.json"
    if not label_path.exists() or not meta_path.exists():
        raise ValidationError(f"missing audit artifacts for human rater {annotator}")
    meta = read_json(meta_path)
    expected_prediction_hash = prediction_bundle_sha256(run_dir, predictions)
    label_hash = sha256_file(label_path)
    if meta.get("asset_bundle_sha256") != run_meta["asset_bundle_sha256"]:
        raise ValidationError(f"human rater {annotator} is bound to different assets")
    if meta.get("prediction_bundle_sha256") != expected_prediction_hash:
        raise ValidationError(f"human rater {annotator} is bound to different predictions")
    if meta.get("normalized_judge_sha256") != label_hash:
        raise ValidationError(f"human rater {annotator} label hash mismatch")
    binding = {
        "normalized_judge_sha256": label_hash,
        "judge_meta_sha256": sha256_file(meta_path),
    }
    raw_name = meta.get("raw_judge_output")
    if raw_name:
        raw_path = human_dir / raw_name
        if not raw_path.exists() or meta.get("raw_judge_sha256") != sha256_file(raw_path):
            raise ValidationError(f"human rater {annotator} raw artifact mismatch")
        binding["raw_judge_sha256"] = sha256_file(raw_path)
    return binding


def current_human_consensus_binding(run_name, validated=None):
    _load_core()
    if validated is None:
        validated = validate_predictions(run_name)
    _rows, predictions, run_meta, run_dir = validated
    results_dir = ROOT / "results" / run_name
    consensus_path = results_dir / "human_per_sample.jsonl"
    meta_path = results_dir / "human_consensus_meta.json"
    if not consensus_path.exists() or not meta_path.exists():
        raise ValidationError("missing human consensus evidence")
    meta = read_json(meta_path)
    annotators = meta.get("annotators")
    if (
        not isinstance(annotators, list)
        or len(annotators) != len(set(annotators))
        or meta.get("num_raters") != len(annotators)
    ):
        raise ValidationError("human consensus annotator metadata is invalid")
    expected = {
        "asset_bundle_sha256": run_meta["asset_bundle_sha256"],
        "prediction_bundle_sha256": prediction_bundle_sha256(run_dir, predictions),
        "human_per_sample_sha256": sha256_file(consensus_path),
        "raters": {
            annotator: human_rater_binding(
                run_name, annotator, run_meta, predictions, run_dir
            )
            for annotator in annotators
        },
    }
    if meta.get("binding") != expected:
        raise ValidationError("human consensus metadata is stale or unbound")
    return {
        **expected,
        "human_consensus_meta_sha256": sha256_file(meta_path),
    }


def _validate_hard_negative_gold(rows, gold_rows, variant):
    _load_core()
    counts = Counter(row.get("sample_id") for row in gold_rows)
    expected_ids = {row["sample_id"] for row in rows}
    if set(counts) != expected_ids or any(count != 1 for count in counts.values()):
        raise ValidationError("hard-negative gold must contain each benchmark sample exactly once")
    gold_by_id = {row["sample_id"]: row for row in gold_rows}
    for manifest_row in rows:
        contract = load_contract_for_manifest_row(manifest_row)
        expected = {
            "sample_id": manifest_row["sample_id"],
            "edit_score": 0,
            "preserve_scores": {item: rubric.MAX_LEVEL for item in preserve_ids(contract)},
            "effect_scores": {item: 0 for item in effect_ids(contract)},
            "temporal_consistency": rubric.MAX_LEVEL,
            "artifact_freedom": rubric.MAX_LEVEL,
            "short_reason": (
                f"deterministic {variant} hard negative; requested edit absent"
            ),
        }
        if gold_by_id[manifest_row["sample_id"]] != expected:
            raise ValidationError(
                f"hard-negative gold mismatch for {manifest_row['sample_id']}"
            )


def hard_negative_binding(run_name):
    _load_core()
    validated = validate_predictions(run_name)
    rows, predictions, run_meta, run_dir = validated
    variant = run_meta.get("calibration_variant")
    if variant not in HARD_NEGATIVE_VARIANTS:
        raise ValidationError(f"{run_name} is not a recognized hard-negative run")
    results_dir = ROOT / "results" / run_name
    gold_path = results_dir / "calibration_gold.jsonl"
    gold_meta_path = results_dir / "calibration_gold_meta.json"
    if not gold_path.exists() or not gold_meta_path.exists():
        raise ValidationError(f"missing calibration gold audit artifacts for {run_name}")
    _validate_hard_negative_gold(rows, read_jsonl(gold_path), variant)
    gold_meta = read_json(gold_meta_path)
    expected_gold_meta = {
        "run_name": run_name,
        "variant": variant,
        "benchmark_version": BENCHMARK_VERSION,
        "asset_bundle_sha256": run_meta["asset_bundle_sha256"],
        "prediction_bundle_sha256": prediction_bundle_sha256(run_dir, predictions),
        "calibration_gold_sha256": sha256_file(gold_path),
    }
    if any(gold_meta.get(key) != value for key, value in expected_gold_meta.items()):
        raise ValidationError(f"stale or unbound calibration gold for {run_name}")
    return {
        "run_name": run_name,
        "variant": variant,
        "run_meta_sha256": sha256_file(ROOT / "predictions" / run_name / "run_meta.json"),
        "calibration_gold_sha256": sha256_file(gold_path),
        "calibration_gold_meta_sha256": sha256_file(gold_meta_path),
        "judge": current_vlm_binding(run_name, validated),
    }


def calibration_is_current(run_name, calibration):
    _load_core()
    if calibration.get("passed") is not True:
        return False
    try:
        min_accuracy = float(calibration["min_accuracy"])
        min_human_agreement = float(calibration["min_human_agreement"])
        if (
            not VLM_ACCURACY_THRESHOLD <= min_accuracy <= 1.0
            or not HUMAN_AGREEMENT_THRESHOLD <= min_human_agreement <= 1.0
        ):
            return False
        results_dir = ROOT / "results" / run_name
        human_meta = read_json(results_dir / "human_consensus_meta.json")
        if (
            human_meta.get("num_raters", 0) < 3
            or human_meta.get("pairwise_accuracy", 0.0) < min_human_agreement
        ):
            return False
        stored_hard_negatives = calibration.get("binding", {}).get("hard_negatives", [])
        if (
            len(stored_hard_negatives) != len(HARD_NEGATIVE_VARIANTS)
            or {item["variant"] for item in stored_hard_negatives}
            != HARD_NEGATIVE_VARIANTS
        ):
            return False
        hard_negative_checks = [
            evaluate_hard_negative(item["run_name"], min_accuracy)
            for item in stored_hard_negatives
        ]
        if not all(check["passed"] for check in hard_negative_checks):
            return False
        target_identity = judge_identity(run_name)
        if any(check["judge_identity"] != target_identity for check in hard_negative_checks):
            return False
        human_rows = read_jsonl(results_dir / "human_per_sample.jsonl")
        agreement = agreement_between(
            read_jsonl(results_dir / "per_sample.jsonl"), human_rows, run_name
        )
        required_fields = ("edit", "preserve_items", "effects", "physical_effects")
        if agreement["overall_accuracy"] < min_accuracy or any(
            agreement["by_field"][field]["accuracy"] < min_accuracy
            for field in required_fields
        ):
            return False
        if not _gold_spans_enough_levels(human_rows):
            return False
        expected = {
            "target": current_vlm_binding(run_name),
            "human": current_human_consensus_binding(run_name),
            "hard_negatives": [check["binding"] for check in hard_negative_checks],
        }
    except (KeyError, TypeError, ValueError, ValidationError, OSError):
        return False
    return calibration.get("binding") == expected


MIN_GOLD_LEVELS = 3


def _gold_spans_enough_levels(human_rows):
    """Reject a degenerate gold set before it can certify a judge."""
    edit_levels = {row.get("edit_score") for row in human_rows}
    effect_levels = {
        score for row in human_rows for score in row.get("effect_scores", {}).values()
    }
    return (
        len(edit_levels) >= MIN_GOLD_LEVELS and len(effect_levels) >= MIN_GOLD_LEVELS
    )


def cmd_human_consensus(args):
    _load_core()
    if args.min_raters < 3:
        raise ValidationError("human consensus requires at least three independent raters")
    rows, predictions, _run_meta, _run_dir = validate_predictions(args.run)
    results_dir = ROOT / "results" / args.run
    human_dir = results_dir / "human"
    paths = (
        sorted(path for path in human_dir.glob("*.jsonl") if not path.name.endswith(".raw.jsonl"))
        if human_dir.exists()
        else []
    )
    if len(paths) < args.min_raters:
        raise ValidationError(
            f"need at least {args.min_raters} independent human raters; found {len(paths)}"
        )
    annotators = [path.stem for path in paths]
    by_annotator = {}
    expected_ids = {row["sample_id"] for row in rows}
    for annotator_id, path in zip(annotators, paths):
        labels = read_jsonl(path)
        counts = Counter(row.get("sample_id") for row in labels)
        if any(count != 1 for count in counts.values()) or set(counts) != expected_ids:
            raise ValidationError(f"human rater {annotator_id} has incomplete or duplicate labels")
        by_annotator[annotator_id] = {row["sample_id"]: row for row in labels}

    pred_by_id = {row["sample_id"]: row for row in predictions}
    consensus = []
    rater_pair_groups = {
        "edit": [],
        "temporal_consistency": [],
        "artifact_freedom": [],
        "preserve_items": [],
        "effects": [],
        "physical_effects": [],
    }
    adjudication_required = []
    for manifest_row in rows:
        sample_id = manifest_row["sample_id"]
        contract = load_contract_for_manifest_row(manifest_row)
        labels = [by_annotator[annotator][sample_id] for annotator in annotators]
        if pred_by_id[sample_id].get("status") == "ok" and any(label.get("missing") for label in labels):
            raise ValidationError(f"human labels incomplete for {sample_id}")
        def consensus_level(values, label):
            values = list(values)
            if rubric.needs_adjudication(values):
                adjudication_required.append({"item": label, "values": values})
            return rubric.ordinal_consensus(values, label)

        edit = consensus_level(
            (label.get("edit_score") for label in labels), f"{sample_id}.edit"
        )
        preserve_scores = {
            item_id: consensus_level(
                (label.get("preserve_scores", {}).get(item_id) for label in labels),
                f"{sample_id}.preserve.{item_id}",
            )
            for item_id in preserve_ids(contract)
        }
        effect_scores = {
            item_id: (
                consensus_level(
                    (label.get("effect_scores", {}).get(item_id) for label in labels),
                    f"{sample_id}.effect.{item_id}",
                )
                if edit else 0
            )
            for item_id in effect_ids(contract)
        }
        temporal = consensus_level(
            (label.get("temporal_consistency") for label in labels), f"{sample_id}.temporal"
        )
        artifact_freedom = consensus_level(
            (label.get("artifact_freedom") for label in labels), f"{sample_id}.artifacts"
        )
        raw = {
            "edit_score": edit,
            "preserve_scores": preserve_scores,
            "effect_scores": effect_scores,
            "temporal_consistency": temporal,
            "artifact_freedom": artifact_freedom,
            "short_reason": " | ".join(
                label.get("short_reason", "") for label in labels if label.get("short_reason")
            )[:500],
        }
        consensus.append(
            normalize_score_row(
                raw, sample_id, "human", pred_by_id[sample_id].get("status", "failed"), contract
            )
        )
        for left_index in range(len(labels)):
            for right_index in range(left_index + 1, len(labels)):
                left, right = labels[left_index], labels[right_index]
                for field, key in (
                    ("edit", "edit_score"),
                    ("temporal_consistency", "temporal_consistency"),
                    ("artifact_freedom", "artifact_freedom"),
                ):
                    rater_pair_groups[field].append((left.get(key), right.get(key)))
                for item_id in preserve_ids(contract):
                    rater_pair_groups["preserve_items"].append((
                        left.get("preserve_scores", {}).get(item_id),
                        right.get("preserve_scores", {}).get(item_id),
                    ))
                for item_id in effect_ids(contract):
                    pair = (
                        left.get("effect_scores", {}).get(item_id),
                        right.get("effect_scores", {}).get(item_id),
                    )
                    rater_pair_groups["effects"].append(pair)
                    if item_id in effect_ids(contract, kind="physical"):
                        rater_pair_groups["physical_effects"].append(pair)

    invalidate_human_derivatives(results_dir)
    consensus_path = results_dir / "human_per_sample.jsonl"
    write_jsonl(consensus_path, consensus)
    all_rater_pairs = [pair for pairs in rater_pair_groups.values() for pair in pairs]
    agreement = rounded(rubric.pairwise_agreement(all_rater_pairs))
    by_field = {
        field: {
            "accuracy": rounded(rubric.pairwise_agreement(pairs)),
            "exact_agreement": rounded(rubric.exact_agreement(pairs)),
            "within_one": rounded(rubric.within_one(pairs)),
            "mean_absolute_error": rounded(rubric.mean_absolute_error(pairs)),
            "quadratic_kappa": rounded(rubric.quadratic_weighted_kappa(pairs)),
            "n": len(pairs),
        }
        for field, pairs in rater_pair_groups.items()
    }
    meta = {
        "run_name": args.run,
        "created_at": utc_now(),
        "annotators": annotators,
        "min_raters": args.min_raters,
        "num_raters": len(annotators),
        "pairwise_accuracy": agreement,
        "agreement_threshold": HUMAN_AGREEMENT_THRESHOLD,
        "agreement_passed": agreement >= HUMAN_AGREEMENT_THRESHOLD,
        "pooled_quadratic_kappa": rounded(rubric.quadratic_weighted_kappa(all_rater_pairs)),
        "by_field": by_field,
        "adjudication_required": adjudication_required,
        "adjudication_required_n": len(adjudication_required),
        "binding": {
            "asset_bundle_sha256": asset_bundle_sha256(rows),
            "prediction_bundle_sha256": prediction_bundle_sha256(
                ROOT / "predictions" / args.run, predictions
            ),
            "human_per_sample_sha256": sha256_file(consensus_path),
            "raters": {
                annotator: human_rater_binding(
                    args.run,
                    annotator,
                    _run_meta,
                    predictions,
                    ROOT / "predictions" / args.run,
                )
                for annotator in annotators
            },
        },
    }
    write_json(results_dir / "human_consensus_meta.json", meta)
    print(f"wrote consensus: results/{args.run}/human_per_sample.jsonl")
    print(f"human pairwise accuracy: {agreement:.3f}")
    return 0


def agreement_between(candidate_rows, gold_rows, run_name):
    _load_core()
    manifest_rows = load_manifest(validate=True)
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}

    def index_complete(rows, label):
        counts = Counter(row.get("sample_id") for row in rows)
        duplicates = sorted(item for item, count in counts.items() if count > 1)
        if duplicates:
            raise ValidationError(f"duplicate {label} rows: {duplicates}")
        if set(counts) != set(manifest_by_id):
            raise ValidationError(
                f"{label} sample mismatch; missing={sorted(set(manifest_by_id) - set(counts))}, "
                f"extra={sorted(set(counts) - set(manifest_by_id), key=str)}"
            )
        return {row["sample_id"]: row for row in rows}

    candidate_by_id = index_complete(candidate_rows, "candidate judge")
    gold_by_id = index_complete(gold_rows, "gold judge")
    pair_groups = {
        "edit": [],
        "temporal_consistency": [],
        "artifact_freedom": [],
        "preserve_items": [],
        "effects": [],
        "physical_effects": [],
    }
    for sample_id, manifest_row in manifest_by_id.items():
        candidate = candidate_by_id[sample_id]
        gold = gold_by_id[sample_id]
        contract = load_contract_for_manifest_row(manifest_row)
        for field, key in (
            ("edit", "edit_score"),
            ("temporal_consistency", "temporal_consistency"),
            ("artifact_freedom", "artifact_freedom"),
        ):
            if key in candidate and key in gold:
                pair_groups[field].append((candidate[key], gold[key]))
        for item_id in preserve_ids(contract):
            if "preserve_scores" in candidate and "preserve_scores" in gold:
                pair_groups["preserve_items"].append((
                    candidate["preserve_scores"].get(item_id),
                    gold["preserve_scores"].get(item_id),
                ))
        for item_id in effect_ids(contract):
            if "effect_scores" not in candidate or "effect_scores" not in gold:
                continue
            pair = (
                candidate["effect_scores"].get(item_id),
                gold["effect_scores"].get(item_id),
            )
            pair_groups["effects"].append(pair)
            if item_id in effect_ids(contract, kind="physical"):
                pair_groups["physical_effects"].append(pair)

    pair_groups = {field: pairs for field, pairs in pair_groups.items() if pairs}
    all_pairs = [pair for pairs in pair_groups.values() for pair in pairs]
    by_field = {
        field: {
            "accuracy": rounded(rubric.pairwise_agreement(pairs)),
            "exact_agreement": rounded(rubric.exact_agreement(pairs)),
            "within_one": rounded(rubric.within_one(pairs)),
            "quadratic_kappa": rounded(rubric.quadratic_weighted_kappa(pairs)),
            "n": len(pairs),
        }
        for field, pairs in pair_groups.items()
    }
    return {
        "run_name": run_name,
        "n": len(manifest_rows),
        "overall_accuracy": rounded(rubric.pairwise_agreement(all_pairs)),
        "overall_quadratic_kappa": rounded(rubric.quadratic_weighted_kappa(all_pairs)),
        "by_field": by_field,
    }


def cmd_agree(args):
    _load_core()
    results_dir = ROOT / "results" / args.run
    agreement = agreement_between(
        read_jsonl(results_dir / "per_sample.jsonl"),
        read_jsonl(results_dir / "human_per_sample.jsonl"),
        args.run,
    )
    write_json(results_dir / "agreement.json", agreement)
    print(f"wrote agreement: results/{args.run}/agreement.json")
    return 0


def judge_identity(run_name):
    _load_core()
    meta = read_json(ROOT / "results" / run_name / "vlm_judge_meta.json")
    return {
        key: meta.get(key)
        for key in (
            "backend", "judge_model", "judge_version", "temperature",
            "prompt_sha256", "frames_per_video",
        )
    }


def evaluate_hard_negative(run_name, min_accuracy):
    _load_core()
    binding = hard_negative_binding(run_name)
    results_dir = ROOT / "results" / run_name
    agreement = agreement_between(
        read_jsonl(results_dir / "per_sample.jsonl"),
        read_jsonl(results_dir / "calibration_gold.jsonl"),
        run_name,
    )
    required_fields = ["edit", "effects"]
    if binding["variant"] == "copy":
        required_fields.append("preserve_items")
    failures = {
        field: agreement["by_field"][field]["accuracy"]
        for field in required_fields
        if agreement["by_field"][field]["accuracy"] < min_accuracy
    }
    asserted_accuracy = rounded(
        mean(agreement["by_field"][field]["accuracy"] for field in required_fields)
    )
    return {
        "run_name": run_name,
        "variant": binding["variant"],
        "created_at": utc_now(),
        "min_accuracy": min_accuracy,
        "asserted_fields": required_fields,
        "asserted_accuracy": asserted_accuracy,
        "overall_accuracy": agreement["overall_accuracy"],
        "required_field_failures": failures,
        "passed": not failures,
        "judge_identity": judge_identity(run_name),
        "binding": binding,
    }


def cmd_check_hard_negative(args):
    _load_core()
    if not 0.0 <= args.min_accuracy <= 1.0:
        raise ValidationError("--min-accuracy must be between 0 and 1")
    check = evaluate_hard_negative(args.run, args.min_accuracy)
    write_json(ROOT / "results" / args.run / "hard_negative_check.json", check)
    print(f"Hard-negative check ({check['variant']}): {'PASS' if check['passed'] else 'FAIL'}")
    return 0 if check["passed"] else 1


def cmd_calibrate_vlm(args):
    _load_core()
    if not VLM_ACCURACY_THRESHOLD <= args.min_accuracy <= 1.0:
        raise ValidationError(
            f"--min-accuracy must be between {VLM_ACCURACY_THRESHOLD} and 1"
        )
    if not HUMAN_AGREEMENT_THRESHOLD <= args.min_human_agreement <= 1.0:
        raise ValidationError(
            "--min-human-agreement must be between "
            f"{HUMAN_AGREEMENT_THRESHOLD} and 1"
        )
    results_dir = ROOT / "results" / args.run
    consensus_meta_path = results_dir / "human_consensus_meta.json"
    if not consensus_meta_path.exists():
        raise ValidationError("VLM calibration requires three-rater human consensus")
    consensus_meta = read_json(consensus_meta_path)
    if consensus_meta.get("num_raters", 0) < 3:
        raise ValidationError("VLM calibration requires consensus from at least three human raters")
    if consensus_meta.get("pairwise_accuracy", 0.0) < args.min_human_agreement:
        raise ValidationError(
            "VLM calibration requires human pairwise agreement at or above "
            f"{args.min_human_agreement:.3f}"
        )
    current_human_consensus_binding(args.run)
    judge_meta_path = results_dir / "vlm_judge_meta.json"
    if not judge_meta_path.exists() or read_json(judge_meta_path).get("baseline_type"):
        raise ValidationError("VLM calibration requires real judge outputs, not an offline anchor")
    current_vlm_binding(args.run)

    hard_negative_runs = list(dict.fromkeys(args.hard_negative_run))
    if len(hard_negative_runs) != len(HARD_NEGATIVE_VARIANTS):
        raise ValidationError(
            "VLM calibration requires exactly one copy, freeze, and reverse hard-negative run"
        )
    hard_negative_checks = [
        evaluate_hard_negative(run_name, args.min_accuracy)
        for run_name in hard_negative_runs
    ]
    if {check["variant"] for check in hard_negative_checks} != HARD_NEGATIVE_VARIANTS:
        raise ValidationError(
            "VLM calibration requires exactly one copy, freeze, and reverse hard-negative run"
        )
    target_identity = judge_identity(args.run)
    if any(check["judge_identity"] != target_identity for check in hard_negative_checks):
        raise ValidationError("hard negatives must use the same judge backend/model/configuration")
    for check in hard_negative_checks:
        write_json(
            ROOT / "results" / check["run_name"] / "hard_negative_check.json", check
        )

    human_rows = read_jsonl(results_dir / "human_per_sample.jsonl")
    if not _gold_spans_enough_levels(human_rows):
        raise ValidationError(
            "VLM calibration suite needs human gold spanning at least "
            f"{MIN_GOLD_LEVELS} distinct levels on both edit_score and effect scores"
        )
    agreement = agreement_between(
        read_jsonl(results_dir / "per_sample.jsonl"), human_rows, args.run
    )
    write_json(results_dir / "agreement.json", agreement)
    required_fields = ("edit", "preserve_items", "effects", "physical_effects")
    failures = {
        field: agreement["by_field"][field]["accuracy"]
        for field in required_fields
        if agreement["by_field"][field]["accuracy"] < args.min_accuracy
    }
    hard_negatives_passed = all(check["passed"] for check in hard_negative_checks)
    passed = (
        agreement["overall_accuracy"] >= args.min_accuracy
        and not failures
        and hard_negatives_passed
    )
    binding = {
        "target": current_vlm_binding(args.run),
        "human": current_human_consensus_binding(args.run),
        "hard_negatives": [check["binding"] for check in hard_negative_checks],
    }
    calibration = {
        "run_name": args.run,
        "created_at": utc_now(),
        "min_accuracy": args.min_accuracy,
        "min_human_agreement": args.min_human_agreement,
        "human_pairwise_accuracy": consensus_meta["pairwise_accuracy"],
        "overall_accuracy": agreement["overall_accuracy"],
        "required_field_failures": failures,
        "hard_negative_checks": [
            {
                "run_name": check["run_name"],
                "variant": check["variant"],
                "passed": check["passed"],
                "overall_accuracy": check["overall_accuracy"],
            }
            for check in hard_negative_checks
        ],
        "passed": passed,
        "binding": binding,
        "note": "Full calibration binds three-rater human gold and copy/freeze/reverse hard negatives.",
    }
    write_json(results_dir / "vlm_calibration.json", calibration)
    print(f"VLM calibration: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1

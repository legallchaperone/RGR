#!/usr/bin/env python3
"""Merge independent judge passes into one scored file, with self-consistency."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bench  # noqa: E402
import rubric  # noqa: E402


def load_pass(path, rows_by_id):
    labels = {}
    for raw in bench.read_jsonl(Path(path)):
        sample_id = raw.get("sample_id")
        if sample_id not in rows_by_id:
            raise SystemExit(f"{path}: unknown sample_id {sample_id!r}")
        if raw.get("missing"):
            # A row the judge could not produce carries all-zero levels as a
            # placeholder, not an observation.
            continue
        contract = bench.load_contract_for_manifest_row(rows_by_id[sample_id])
        labels[sample_id] = bench.normalize_score_row(raw, sample_id, "vlm", "ok", contract)
    return labels


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--pass", dest="passes", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--meta", required=True)
    args = parser.parse_args(argv)

    if len(args.passes) < 3 or len(args.passes) % 2 == 0:
        raise SystemExit("need an odd number of passes, at least 3, so the median is observed")

    rows, _predictions, _run_meta, _run_dir = bench.validate_predictions(args.run)
    rows_by_id = {row["sample_id"]: row for row in rows}
    passes = [load_pass(path, rows_by_id) for path in args.passes]

    covered = set.intersection(*(set(labels) for labels in passes))
    merged = []
    pair_groups = {"edit": [], "temporal_consistency": [], "artifact_freedom": [],
                   "preserve_items": [], "effects": []}
    wide_spread = []

    for sample_id in sorted(covered):
        contract = bench.load_contract_for_manifest_row(rows_by_id[sample_id])
        labels = [labels[sample_id] for labels in passes]

        def merge(values, label):
            values = list(values)
            if rubric.needs_adjudication(values):
                wide_spread.append({"item": label, "values": values})
            return rubric.ordinal_consensus(values, label)

        raw = {
            "sample_id": sample_id,
            "edit_score": merge((row["edit_score"] for row in labels), f"{sample_id}.edit"),
            "preserve_scores": {
                item: merge(
                    (row["preserve_scores"][item] for row in labels),
                    f"{sample_id}.preserve.{item}",
                )
                for item in bench.preserve_ids(contract)
            },
            "effect_scores": {
                item: merge(
                    (row["effect_scores"][item] for row in labels),
                    f"{sample_id}.effect.{item}",
                )
                for item in bench.effect_ids(contract)
            },
            "temporal_consistency": merge(
                (row["temporal_consistency"] for row in labels), f"{sample_id}.temporal"
            ),
            "artifact_freedom": merge(
                (row["artifact_freedom"] for row in labels), f"{sample_id}.artifact"
            ),
            "short_reason": " | ".join(
                row["short_reason"] for row in labels if row.get("short_reason")
            )[:500],
        }
        if raw["edit_score"] == 0:
            # The floor gate applies to the merged row too.
            raw["effect_scores"] = {item: 0 for item in raw["effect_scores"]}
        merged.append(raw)

        for left in range(len(labels)):
            for right in range(left + 1, len(labels)):
                a, b = labels[left], labels[right]
                pair_groups["edit"].append((a["edit_score"], b["edit_score"]))
                pair_groups["temporal_consistency"].append(
                    (a["temporal_consistency"], b["temporal_consistency"])
                )
                pair_groups["artifact_freedom"].append(
                    (a["artifact_freedom"], b["artifact_freedom"])
                )
                for item in bench.preserve_ids(contract):
                    pair_groups["preserve_items"].append(
                        (a["preserve_scores"][item], b["preserve_scores"][item])
                    )
                for item in bench.effect_ids(contract):
                    pair_groups["effects"].append(
                        (a["effect_scores"][item], b["effect_scores"][item])
                    )

    bench.write_jsonl(Path(args.output), merged)
    all_pairs = [pair for pairs in pair_groups.values() for pair in pairs]
    meta = {
        "run_name": args.run,
        "created_at": bench.utc_now(),
        "kind": "self_consistency",
        "note": (
            "Repeated passes of one model judge. Shared model, prompt and blind "
            "spots: this is order/sampling spread, NOT inter-rater reliability, "
            "and it can never substitute for three independent human raters."
        ),
        "n_passes": len(passes),
        "n_samples": len(merged),
        "pass_files": list(args.passes),
        "pairwise_agreement": bench.rounded(rubric.pairwise_agreement(all_pairs)),
        "exact_agreement": bench.rounded(rubric.exact_agreement(all_pairs)),
        "within_one": bench.rounded(rubric.within_one(all_pairs)),
        "quadratic_kappa": bench.rounded(rubric.quadratic_weighted_kappa(all_pairs)),
        "by_field": {
            field: {
                "pairwise_agreement": bench.rounded(rubric.pairwise_agreement(pairs)),
                "exact_agreement": bench.rounded(rubric.exact_agreement(pairs)),
                "n": len(pairs),
            }
            for field, pairs in pair_groups.items() if pairs
        },
        "wide_spread_items": wide_spread,
        "wide_spread_n": len(wide_spread),
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"merged {len(merged)} samples from {len(passes)} passes -> {args.output}")
    print(
        f"self-consistency: pairwise {meta['pairwise_agreement']}, "
        f"exact {meta['exact_agreement']}, wide-spread items {meta['wide_spread_n']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

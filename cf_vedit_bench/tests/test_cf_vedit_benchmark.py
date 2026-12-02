import hashlib
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bench  # noqa: E402
import rubric  # noqa: E402
from judges import vlm_judge  # noqa: E402


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def raw_label(sample_id, contract, *, target=0, preserve=None, effects=None):
    """Build an ordinal judge row."""
    preserve_ids = bench.preserve_ids(contract)
    effect_ids = bench.effect_ids(contract)
    hit_preserve = preserve_ids if preserve is None else preserve
    hit_effects = [] if effects is None else effects
    return {
        "sample_id": sample_id,
        "edit_score": rubric.MAX_LEVEL if target else 0,
        "preserve_scores": {
            item: rubric.MAX_LEVEL if item in hit_preserve else 0 for item in preserve_ids
        },
        "effect_scores": {
            item: rubric.MAX_LEVEL if item in hit_effects else 0 for item in effect_ids
        },
        "temporal_consistency": rubric.MAX_LEVEL,
        "artifact_freedom": rubric.MAX_LEVEL,
        "short_reason": "test label",
    }


class BenchmarkShapeTest(unittest.TestCase):
    def test_manifest_has_scene_level_provenance_and_atomic_contracts(self):
        rows = read_jsonl(ROOT / "manifest.jsonl")
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({row["scene_group"] for row in rows}), 27)
        self.assertEqual({row["operation"] for row in rows}, {"remove"})
        sample_ids = {row["sample_id"] for row in rows}
        self.assertNotIn("piq_simple_eval_0261_add", sample_ids)
        converted_ids = {
            "piq_simple_eval_0038_remove",
            "piq_simple_eval_0050_remove",
            "piq_simple_eval_0051_remove",
            "piq_simple_eval_0248_remove",
            "piq_simple_eval_0251_remove",
            "piq_verified_0113_remove",
            "piq_verified_0125_remove",
            "piq_verified_0128_remove",
            "piq_verified_0140_remove",
            "piq_verified_0182_remove",
        }
        self.assertTrue(converted_ids <= sample_ids)
        self.assertEqual(
            {row["source_dataset"] for row in rows},
            {"Physics-IQ", "Physics-IQ-Verified"},
        )
        verified_rows = [row for row in rows if row["source_dataset"] == "Physics-IQ-Verified"]
        self.assertEqual(len(verified_rows), 22)
        expansion_ids = {
            "piq_verified_0008_remove",
            "piq_verified_0014_remove",
            "piq_verified_0020_remove",
            "piq_verified_0041_remove",
            "piq_verified_0083_remove",
            "piq_verified_0086_remove",
            "piq_verified_0131_remove",
            "piq_verified_0134_remove",
            "piq_verified_0143_remove",
            "piq_verified_0188_remove",
        }
        self.assertTrue(expansion_ids <= sample_ids)
        self.assertEqual(
            {row["category"] for row in rows},
            {"Solid Mechanics", "Fluid Dynamics", "Optics", "Thermodynamics", "Magnetism"},
        )
        provenance = {
            row["sample_id"]: row
            for row in read_jsonl(ROOT / "annotations" / "provenance.jsonl")
        }
        for row in rows:
            self.assertTrue(row["scene_group"])
            contract = json.loads((ROOT / row["contract"]).read_text(encoding="utf-8"))
            self.assertEqual(contract["schema_version"], bench.CONTRACT_VERSION)
            self.assertTrue({item["kind"] for item in contract["effects"]} <= {"physical", "visible"})
            self.assertNotIn("visible_outcome", bench.effect_ids(contract))
            self.assertEqual(len(bench.effect_ids(contract)), len(set(bench.effect_ids(contract))))
            self.assertEqual(len(bench.preserve_ids(contract)), len(set(bench.preserve_ids(contract))))
            self.assertFalse({"affected_regions", "counterfactual_state", "preserve_regions"} & set(contract))
            source = provenance[row["sample_id"]]
            self.assertEqual(source["scene_group"], row["scene_group"])
            if row["source_dataset"] == "Physics-IQ-Verified":
                self.assertEqual(source["leakage_check_scope"], "scene_group")
                self.assertEqual(source["source_metadata"]["license"], "CC-BY-4.0")
                self.assertIn("clip_window_seconds", source["source_metadata"])
            else:
                self.assertEqual(source["leakage_check_scope"], "exact_asset")

    def test_effect_kinds_are_mixed_so_the_physical_axis_is_not_a_duplicate(self):
        kinds = set()
        for row in bench.load_manifest():
            contract = bench.load_contract_for_manifest_row(row)
            kinds.update(item["kind"] for item in contract["effects"])
        self.assertEqual(kinds, {"physical", "visible"})

    def test_asset_bundle_hash_covers_more_than_manifest(self):
        rows = bench.load_manifest(validate=True)
        self.assertEqual(len(bench.asset_bundle_sha256(rows)), 64)
        self.assertNotEqual(bench.asset_bundle_sha256(rows), bench.manifest_sha256())

    def test_versioned_prompts_must_match_current_manifest_and_contracts(self):
        original_read_jsonl = bench.read_jsonl

        def stale_prompt_rows(path):
            rows = original_read_jsonl(path)
            if Path(path) == ROOT / "judges" / "vlm_prompts.jsonl":
                rows[0] = dict(rows[0], prompt=rows[0]["prompt"] + "stale")
            return rows

        with mock.patch.object(bench, "read_jsonl", side_effect=stale_prompt_rows):
            with self.assertRaisesRegex(bench.ValidationError, "stale VLM prompt"):
                bench.load_manifest(validate=True)

    def test_balloon_removal_task_has_independent_retained_object_effect(self):
        row = next(
            row for row in bench.load_manifest()
            if row["sample_id"] == "piq_simple_eval_0037_remove"
        )
        contract = bench.load_contract_for_manifest_row(row)
        self.assertEqual(row["target_ref"], "air-pump hose")
        self.assertIn("preserve_black_balloon", bench.preserve_ids(contract))
        self.assertEqual(bench.effect_ids(contract), ["balloon_remains_uninflated"])

    def test_runtime_concerns_use_separate_deep_modules(self):
        self.assertEqual(bench.launch_human_ui.__module__, "human_judge")
        self.assertEqual(bench.current_vlm_binding.__module__, "calibration")
        self.assertEqual(bench.cmd_calibrate_vlm.__module__, "calibration")
        self.assertFalse(hasattr(bench, "HUMAN_UI_HTML"))


class ScoreContractTest(unittest.TestCase):
    contract = {
        "effects": [
            {"id": "visible", "kind": "visible", "description": "visible"},
            {"id": "physics", "kind": "physical", "description": "physical"},
        ],
        "preserve_items": [
            {"id": "p1", "description": "one"},
            {"id": "p2", "description": "two"},
        ],
    }

    def normalize(self, **overrides):
        raw = {
            "edit_score": 4,
            "preserve_scores": {"p1": 4, "p2": 0},
            "effect_scores": {"visible": 4, "physics": 0},
            "temporal_consistency": 4,
            "artifact_freedom": 4,
            "short_reason": "ok",
        }
        raw.update(overrides)
        return bench.normalize_score_row(raw, "sample", "human", "ok", self.contract)

    def test_axes_are_disjoint_and_preservation_is_fractional(self):
        metrics = bench.per_sample_metrics(self.normalize(), self.contract)
        self.assertEqual(metrics["preservation_axis"], 0.5)
        self.assertEqual(metrics["consequence_axis"], 0.5)
        self.assertEqual(metrics["physical_effect"], 0)
        self.assertEqual(metrics["edit_success"], 1)

    def test_partial_credit_is_continuous_not_binary(self):
        partial = bench.per_sample_metrics(
            self.normalize(effect_scores={"visible": 3, "physics": 2}), self.contract
        )
        self.assertEqual(partial["consequence_axis"], (3 + 2) / 8)
        self.assertEqual(partial["physical_effect"], 0.5)

    def test_physical_axis_comes_from_physical_effect_id(self):
        metrics = bench.per_sample_metrics(
            self.normalize(effect_scores={"visible": 4, "physics": 4}), self.contract
        )
        self.assertEqual(metrics["consequence_axis"], 1)
        self.assertEqual(metrics["physical_effect"], 1)

    def test_failed_target_cannot_claim_effects(self):
        with self.assertRaisesRegex(bench.ValidationError, "claim downstream"):
            self.normalize(edit_score=0, effect_scores={"visible": 3, "physics": 0})

    def test_unknown_missing_and_wrong_typed_values_are_rejected(self):
        with self.assertRaisesRegex(bench.ValidationError, "unknown IDs"):
            self.normalize(effect_scores={"visible": 4, "physics": 0, "invented": 4})
        with self.assertRaisesRegex(bench.ValidationError, "missing scores"):
            self.normalize(preserve_scores={"p1": 4})
        with self.assertRaisesRegex(bench.ValidationError, "must be an integer"):
            self.normalize(edit_score="false")
        with self.assertRaisesRegex(bench.ValidationError, "must be an integer"):
            self.normalize(edit_score=True)
        with self.assertRaisesRegex(bench.ValidationError, "within 0-4"):
            self.normalize(edit_score=5)

    def test_vlm_parser_requires_exact_v1_shape(self):
        parsed = vlm_judge.parse_judge_json(json.dumps({
            "edit_score": 4,
            "preserve_scores": {"p1": 4, "p2": 3},
            "effect_scores": {"visible": 2, "physics": 0},
            "temporal_consistency": 4,
            "artifact_freedom": 3,
            "short_reason": "ok",
        }))
        self.assertEqual(parsed["effect_scores"], {"visible": 2, "physics": 0})
        self.assertEqual(parsed["edit_score"], 4)
        with self.assertRaises(vlm_judge.JudgeError):
            vlm_judge.parse_judge_json(json.dumps({"edit_score": 1}))
        with self.assertRaises(vlm_judge.JudgeError):
            vlm_judge.parse_judge_json("{not valid json}")

    def test_vlm_sample_failure_does_not_abort_later_samples(self):
        rows = bench.load_manifest(validate=True)[:2]
        predictions = {
            row["sample_id"]: {
                "sample_id": row["sample_id"],
                "status": "ok",
                "video": f"videos/{row['sample_id']}.mp4",
            }
            for row in rows
        }
        second_contract = bench.load_contract_for_manifest_row(rows[1])
        valid_response = json.dumps({
            "edit_score": 0,
            "preserve_scores": {item: 4 for item in bench.preserve_ids(second_contract)},
            "effect_scores": {item: 0 for item in bench.effect_ids(second_contract)},
            "temporal_consistency": 4,
            "artifact_freedom": 4,
            "short_reason": "ok",
        })
        with (
            mock.patch.object(vlm_judge, "extract_frames", return_value=[b"frame"]),
            mock.patch.object(
                vlm_judge,
                "call_openrouter",
                side_effect=[vlm_judge.JudgeError("transient"), valid_response],
            ),
        ):
            results = vlm_judge.judge_predictions(
                ROOT, rows, predictions, ROOT / "predictions" / "unused", "key",
                log=lambda _message: None,
            )
        self.assertTrue(results[rows[0]["sample_id"]]["missing"])
        self.assertIn("transient", results[rows[0]["sample_id"]]["short_reason"])
        self.assertIn(rows[1]["sample_id"], results)


class LeakageDeclarationTest(unittest.TestCase):
    rows = [
        {"source_dataset": "Physics-IQ", "scene_group": "duck_static"},
        {"source_dataset": "Physics-IQ", "scene_group": "ball_in_sand"},
    ]

    def declaration(self, status="declared_clean", datasets=None, groups=None):
        return {
            "status": status,
            "source_datasets": datasets or [],
            "scene_groups": groups or [],
            "notes": "test",
        }

    def test_clean_declaration_rejects_dataset_or_scene_overlap(self):
        with self.assertRaisesRegex(bench.ValidationError, "overlaps"):
            bench.validate_training_data_declaration(
                self.declaration(datasets=["Physics-IQ"]), self.rows
            )
        with self.assertRaisesRegex(bench.ValidationError, "overlaps"):
            bench.validate_training_data_declaration(
                self.declaration(groups=["duck_static"]), self.rows
            )
        with self.assertRaisesRegex(bench.ValidationError, "overlaps"):
            bench.validate_training_data_declaration(
                self.declaration(datasets=["Physics-IQ"]),
                [{"source_dataset": "Physics-IQ-Verified", "scene_group": "new_scene"}],
            )

    def test_unknown_is_diagnostic_only(self):
        audit = bench.validate_training_data_declaration(
            self.declaration(status="unknown"), self.rows
        )
        self.assertFalse(audit["benchmark_eligible"])


class OverallScoreTest(unittest.TestCase):
    run_name = "unittest_overall"

    def tearDown(self):
        shutil.rmtree(ROOT / "predictions" / self.run_name, ignore_errors=True)
        shutil.rmtree(ROOT / "results" / self.run_name, ignore_errors=True)

    def test_overall_refuses_when_only_the_real_track_exists(self):
        subprocess.run(
            [sys.executable, "baselines/copy_source.py", "--run-name", self.run_name],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        subprocess.run(
            [sys.executable, "bench.py", "score", self.run_name, "--judge", "vlm"],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        completed = subprocess.run(
            [sys.executable, "bench.py", "overall", self.run_name],
            cwd=ROOT, text=True, capture_output=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("needs both tracks", completed.stderr)


class BenchmarkCliTest(unittest.TestCase):
    run_name = "unittest_cli"

    def tearDown(self):
        shutil.rmtree(ROOT / "predictions" / self.run_name, ignore_errors=True)
        shutil.rmtree(ROOT / "results" / self.run_name, ignore_errors=True)
        for hard_negative_run in (
            "unittest_hardneg", "unittest_hardneg_copy",
            "unittest_hardneg_freeze", "unittest_hardneg_reverse",
        ):
            shutil.rmtree(ROOT / "predictions" / hard_negative_run, ignore_errors=True)
            shutil.rmtree(ROOT / "results" / hard_negative_run, ignore_errors=True)
        (ROOT / "predictions" / "unittest_training_manifest.jsonl").unlink(missing_ok=True)

    def run_cli(self, *args, check=True):
        return subprocess.run(
            [sys.executable, "bench.py", *args], cwd=ROOT, text=True,
            capture_output=True, check=check,
        )

    def make_baseline(self):
        subprocess.run(
            [sys.executable, "baselines/copy_source.py", "--run-name", self.run_name],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )

    def external_vlm_options(self, backend="external-test", model="test-vlm"):
        return (
            "--judge-backend", backend,
            "--judge-model", model,
            "--judge-temperature", "0",
            "--judge-prompt-sha256", bench.sha256_file(ROOT / "judges" / "vlm_prompts.jsonl"),
        )

    def write_human_input(self, path):
        with path.open("w", encoding="utf-8") as handle:
            for manifest_row in bench.load_manifest(validate=True):
                contract = bench.load_contract_for_manifest_row(manifest_row)
                handle.write(json.dumps(raw_label(manifest_row["sample_id"], contract)) + "\n")

    def write_vlm_input(self, path, *, omit_sample_id=None):
        with path.open("w", encoding="utf-8") as handle:
            for manifest_row in bench.load_manifest(validate=True):
                if manifest_row["sample_id"] == omit_sample_id:
                    continue
                contract = bench.load_contract_for_manifest_row(manifest_row)
                handle.write(json.dumps(raw_label(manifest_row["sample_id"], contract)) + "\n")

    def test_copy_source_validates_scores_and_reports_by_scene(self):
        self.make_baseline()
        expected_samples = len(bench.load_manifest(validate=True))
        expected_groups = len({row["scene_group"] for row in bench.load_manifest()})
        self.assertIn(
            f"valid predictions: {expected_samples}",
            self.run_cli("validate", self.run_name).stdout,
        )
        self.run_cli("score", self.run_name, "--judge", "vlm")
        self.run_cli("report", self.run_name)
        summary = json.loads(
            (ROOT / "results" / self.run_name / "summary.vlm.json").read_text()
        )
        self.assertEqual(summary["n"], expected_samples)
        self.assertEqual(summary["n_scene_groups"], expected_groups)
        self.assertEqual(summary["preservation_axis"], 1)
        self.assertEqual(summary["consequence_axis"], 0)
        self.assertFalse(summary["benchmark_eligible"])
        self.assertEqual(summary["evaluation_mode"], "automatic_diagnostic")
        self.assertTrue((ROOT / "results" / self.run_name / "leaderboard.vlm.md").exists())

    def test_stale_unbound_calibration_cannot_grant_eligibility(self):
        self.make_baseline()
        self.run_cli("score", self.run_name, "--judge", "vlm")
        calibration_path = ROOT / "results" / self.run_name / "vlm_calibration.json"
        calibration_path.write_text('{"passed": true}\n', encoding="utf-8")
        self.run_cli("report", self.run_name, "--judge", "vlm")
        summary = json.loads(
            (ROOT / "results" / self.run_name / "summary.vlm.json").read_text()
        )
        self.assertFalse(summary["judge_calibrated"])
        self.assertFalse(summary["benchmark_eligible"])

    def test_missing_external_judge_row_counts_as_missing(self):
        self.make_baseline()
        manifest, predictions, _meta, _run_dir = bench.validate_predictions(self.run_name)
        omitted = manifest[-1]["sample_id"]
        input_path = ROOT / "predictions" / self.run_name / "partial_vlm.jsonl"
        self.write_vlm_input(input_path, omit_sample_id=omitted)
        imported = bench.import_judge_output(input_path, manifest, predictions, "vlm")
        imported_by_id = {row["sample_id"]: row for row in imported}
        self.assertTrue(imported_by_id[omitted]["missing"])
        self.run_cli(
            "score", self.run_name, "--judge", "vlm", "--judge-output", str(input_path),
            *self.external_vlm_options(),
        )
        rows = {row["sample_id"]: row for row in read_jsonl(
            ROOT / "results" / self.run_name / "per_sample.jsonl"
        )}
        self.assertTrue(rows[omitted]["missing"])
        self.run_cli("report", self.run_name, "--judge", "vlm")
        summary = json.loads(
            (ROOT / "results" / self.run_name / "summary.vlm.json").read_text()
        )
        self.assertEqual(summary["missing"], 1)
        self.assertGreater(summary["failure_rate"], 0)

    def test_external_judge_is_archived_and_audited_and_offline_score_removes_stale_raw(self):
        self.make_baseline()
        input_path = ROOT / "predictions" / self.run_name / "external_vlm.jsonl"
        self.write_vlm_input(input_path)
        unsupported = self.run_cli(
            "score", self.run_name, "--judge", "vlm", "--judge-output", str(input_path),
            "--judge-backend", "vendor-api", "--judge-model", "vendor/model-v1",
            check=False,
        )
        self.assertNotEqual(unsupported.returncode, 0)
        self.assertIn("prompt SHA-256 and temperature", unsupported.stderr)
        self.run_cli(
            "score", self.run_name, "--judge", "vlm", "--judge-output", str(input_path),
            *self.external_vlm_options("vendor-api", "vendor/model-v1"),
        )
        raw_path = ROOT / "results" / self.run_name / "vlm_raw_judge.jsonl"
        self.assertEqual(raw_path.read_bytes(), input_path.read_bytes())
        meta = json.loads(
            (ROOT / "results" / self.run_name / "vlm_judge_meta.json").read_text()
        )
        self.assertEqual(meta["backend"], "vendor-api")
        self.assertEqual(meta["judge_model"], "vendor/model-v1")
        self.assertEqual(meta["temperature"], 0.0)
        self.assertEqual(
            meta["prompt_sha256"],
            bench.sha256_file(ROOT / "judges" / "vlm_prompts.jsonl"),
        )
        self.assertTrue(meta["external_configuration_declared"])
        self.assertEqual(meta["raw_judge_sha256"], hashlib.sha256(input_path.read_bytes()).hexdigest())
        calibration_path = ROOT / "results" / self.run_name / "vlm_calibration.json"
        calibration_path.write_text('{"passed": true}\n', encoding="utf-8")
        self.run_cli("score", self.run_name, "--judge", "vlm")
        self.assertFalse(raw_path.exists())
        self.assertFalse(calibration_path.exists())

    def test_three_human_raters_produce_consensus_without_clobbering_vlm_report(self):
        self.make_baseline()
        self.run_cli("score", self.run_name, "--judge", "vlm")
        self.run_cli("report", self.run_name, "--judge", "vlm")
        input_path = ROOT / "predictions" / self.run_name / "human_input.jsonl"
        self.write_human_input(input_path)
        for annotator in ("rater_a", "rater_b", "rater_c"):
            self.run_cli(
                "score", self.run_name, "--judge", "human", "--annotator-id", annotator,
                "--judge-output", str(input_path),
            )
        self.run_cli("human-consensus", self.run_name)
        self.run_cli("report", self.run_name, "--judge", "human")
        self.assertTrue((ROOT / "results" / self.run_name / "summary.vlm.json").exists())
        human_summary = json.loads(
            (ROOT / "results" / self.run_name / "summary.human.json").read_text()
        )
        self.assertTrue(human_summary["judge_calibrated"])
        self.assertTrue(human_summary["benchmark_eligible"])
        meta = json.loads((ROOT / "results" / self.run_name / "human_consensus_meta.json").read_text())
        self.assertEqual(meta["num_raters"], 3)
        self.assertIn("effects", meta["by_field"])
        self.assertEqual(meta["by_field"]["preserve_items"]["accuracy"], 1)
        calibration = self.run_cli("calibrate-vlm", self.run_name, check=False)
        self.assertNotEqual(calibration.returncode, 0)
        self.assertIn("offline anchor", calibration.stderr)

    def test_low_human_agreement_is_diagnostic_and_blocks_calibration(self):
        self.make_baseline()
        agreeing_path = ROOT / "predictions" / self.run_name / "agreeing.jsonl"
        dissent_path = ROOT / "predictions" / self.run_name / "dissent.jsonl"
        self.write_human_input(agreeing_path)
        with dissent_path.open("w", encoding="utf-8") as handle:
            for manifest_row in bench.load_manifest(validate=True):
                contract = bench.load_contract_for_manifest_row(manifest_row)
                handle.write(json.dumps(raw_label(
                    manifest_row["sample_id"], contract,
                    target=1, preserve=[], effects=bench.effect_ids(contract),
                ) | {"temporal_consistency": 0, "artifact_freedom": 0}) + "\n")
        for annotator, path in (
            ("rater_a", agreeing_path),
            ("rater_b", agreeing_path),
            ("rater_c", dissent_path),
        ):
            self.run_cli(
                "score", self.run_name, "--judge", "human", "--annotator-id", annotator,
                "--judge-output", str(path),
            )
        self.run_cli("human-consensus", self.run_name)
        self.run_cli("report", self.run_name, "--judge", "human")
        summary = json.loads(
            (ROOT / "results" / self.run_name / "summary.human.json").read_text()
        )
        self.assertEqual(summary["evaluation_mode"], "human_diagnostic")
        self.assertFalse(summary["benchmark_eligible"])
        calibration = self.run_cli("calibrate-vlm", self.run_name, check=False)
        self.assertNotEqual(calibration.returncode, 0)
        self.assertIn("pairwise agreement", calibration.stderr)

    @unittest.skipUnless(
        shutil.which("ffmpeg"),
        "freeze/reverse hard-negative runs need ffmpeg on PATH",
    )
    def test_full_calibration_binds_human_gold_and_all_hard_negative_variants(self):
        self.make_baseline()
        target_labels = ROOT / "predictions" / self.run_name / "mixed_labels.jsonl"
        with target_labels.open("w", encoding="utf-8") as handle:
            for index, manifest_row in enumerate(bench.load_manifest(validate=True)):
                contract = bench.load_contract_for_manifest_row(manifest_row)
                edit_level = (0, 2, 4)[index % 3]
                effect_level = 0 if edit_level == 0 else (2 if edit_level == 2 else 4)
                handle.write(json.dumps({
                    "sample_id": manifest_row["sample_id"],
                    "edit_score": edit_level,
                    "preserve_scores": {
                        item: (4 if index % 2 == 0 else 3)
                        for item in bench.preserve_ids(contract)
                    },
                    "effect_scores": {
                        item: effect_level for item in bench.effect_ids(contract)
                    },
                    "temporal_consistency": 4,
                    "artifact_freedom": 4,
                    "short_reason": "test label",
                }) + "\n")
        self.run_cli(
            "score", self.run_name, "--judge", "vlm",
            "--judge-output", str(target_labels),
            *self.external_vlm_options(),
        )
        for annotator in ("rater_a", "rater_b", "rater_c"):
            self.run_cli(
                "score", self.run_name, "--judge", "human", "--annotator-id", annotator,
                "--judge-output", str(target_labels),
            )
        self.run_cli("human-consensus", self.run_name)

        hard_runs = []
        for variant in ("copy", "freeze", "reverse"):
            run_name = f"unittest_hardneg_{variant}"
            hard_runs.append(run_name)
            subprocess.run(
                [sys.executable, "tools/make_hard_negative_run.py", "--variant", variant,
                 "--run-name", run_name],
                cwd=ROOT, text=True, capture_output=True, check=True,
            )
            gold_path = ROOT / "results" / run_name / "calibration_gold.jsonl"
            self.run_cli(
                "score", run_name, "--judge", "vlm", "--judge-output", str(gold_path),
                *self.external_vlm_options(),
            )
        command = ["calibrate-vlm", self.run_name]
        for run_name in hard_runs:
            command.extend(["--hard-negative-run", run_name])
        self.assertIn("PASS", self.run_cli(*command).stdout)
        self.run_cli("report", self.run_name, "--judge", "vlm")
        summary = json.loads(
            (ROOT / "results" / self.run_name / "summary.vlm.json").read_text()
        )
        self.assertEqual(summary["evaluation_mode"], "calibrated_vlm")
        self.assertTrue(summary["benchmark_eligible"])
        calibration = json.loads(
            (ROOT / "results" / self.run_name / "vlm_calibration.json").read_text()
        )
        self.assertEqual(
            {item["variant"] for item in calibration["binding"]["hard_negatives"]},
            {"copy", "freeze", "reverse"},
        )
        self.run_cli("visualize", self.run_name, "--mode", "automatic")
        automatic_summary = json.loads(
            (ROOT / "results" / self.run_name / "summary.automatic.json").read_text()
        )
        automatic_svg = (
            ROOT / "results" / self.run_name / "visualization.automatic.svg"
        ).read_text(encoding="utf-8")
        self.assertFalse(automatic_summary["benchmark_eligible"])
        self.assertEqual(automatic_summary["evaluation_mode"], "automatic_diagnostic")
        self.assertIn("DIAGNOSTIC ONLY", automatic_svg)
        self.assertNotIn("LEADERBOARD ELIGIBLE", automatic_svg)

        run_meta_path = ROOT / "predictions" / self.run_name / "run_meta.json"
        original_run_meta = run_meta_path.read_bytes()
        run_meta = json.loads(original_run_meta)
        run_meta["training_data_declaration"] = {
            "status": "known_overlap",
            "source_datasets": ["Physics-IQ"],
            "scene_groups": [],
            "notes": "regression test mutation after calibration",
        }
        bench.write_json(run_meta_path, run_meta)
        stale_meta_report = self.run_cli(
            "report", self.run_name, "--judge", "vlm", check=False
        )
        self.assertNotEqual(stale_meta_report.returncode, 0)
        self.assertIn("bound to different predictions", stale_meta_report.stderr)
        run_meta_path.write_bytes(original_run_meta)

        score_path = ROOT / "results" / self.run_name / "per_sample.jsonl"
        score_path.write_bytes(score_path.read_bytes() + b"\n")
        stale_score_report = self.run_cli(
            "report", self.run_name, "--judge", "vlm", check=False
        )
        self.assertNotEqual(stale_score_report.returncode, 0)
        self.assertIn("different normalized output", stale_score_report.stderr)

    def test_visualization_rejects_repo_paths_outside_current_results(self):
        with self.assertRaisesRegex(bench.ValidationError, "current run results"):
            bench.validate_runtime_output_path(
                ROOT / "judges" / "forbidden.svg", self.run_name
            )
        allowed = ROOT / "results" / self.run_name / "allowed.svg"
        self.assertEqual(
            bench.validate_runtime_output_path(allowed, self.run_name),
            allowed.resolve(),
        )

    def test_visualize_outputs_distinct_automatic_and_human_svg_images(self):
        self.make_baseline()
        self.run_cli("score", self.run_name, "--judge", "vlm")
        automatic = self.run_cli("visualize", self.run_name, "--mode", "automatic")
        automatic_path = ROOT / "results" / self.run_name / "visualization.automatic.svg"
        self.assertIn(str(automatic_path.relative_to(ROOT)), automatic.stdout)
        automatic_svg = automatic_path.read_text(encoding="utf-8")
        self.assertTrue(automatic_svg.startswith("<svg"))
        self.assertIn("AUTOMATIC DIAGNOSTIC", automatic_svg)
        self.assertIn("NO COMBINED SCORE", automatic_svg)
        self.assertIn("summary_sha256", automatic_svg)

        input_path = ROOT / "predictions" / self.run_name / "human_input.jsonl"
        self.write_human_input(input_path)
        for annotator in ("rater_a", "rater_b", "rater_c"):
            self.run_cli(
                "score", self.run_name, "--judge", "human", "--annotator-id", annotator,
                "--judge-output", str(input_path),
            )
        self.run_cli("human-consensus", self.run_name)
        self.run_cli("visualize", self.run_name, "--mode", "human")
        human_path = ROOT / "results" / self.run_name / "visualization.human.svg"
        human_svg = human_path.read_text(encoding="utf-8")
        self.assertTrue(human_svg.startswith("<svg"))
        self.assertIn("HUMAN CONSENSUS", human_svg)
        self.assertIn("3 RATERS", human_svg)
        self.assertIn("PAIRWISE AGREEMENT", human_svg)
        self.assertIn("VLM COMPARISON", human_svg)

    def test_human_report_requires_consensus(self):
        self.make_baseline()
        result = self.run_cli("report", self.run_name, "--judge", "human", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing human consensus evidence", result.stderr)

    def test_duplicate_judge_rows_are_rejected(self):
        self.make_baseline()
        manifest_row = bench.load_manifest(validate=True)[0]
        contract = bench.load_contract_for_manifest_row(manifest_row)
        path = ROOT / "predictions" / self.run_name / "duplicate.jsonl"
        row = raw_label(manifest_row["sample_id"], contract)
        path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
        result = self.run_cli(
            "score", self.run_name, "--judge", "vlm", "--judge-output", str(path), check=False
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate sample_id", result.stderr)

    def test_corrupt_mp4_is_rejected(self):
        self.make_baseline()
        first = bench.load_manifest()[0]["sample_id"]
        (ROOT / "predictions" / self.run_name / "videos" / f"{first}.mp4").write_bytes(b"bad")
        result = self.run_cli("validate", self.run_name, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("empty or truncated", result.stderr)

    def test_scene_level_leakage_audit_catches_other_view_of_same_experiment(self):
        path = ROOT / "predictions" / "unittest_training_manifest.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({
            "id": "0016",
            "metadata": {"source": "physics-iq", "scenario_group": "ball-in-sand"},
        }) + "\n")
        result = self.run_cli("audit-leakage", "--training-manifest", str(path), check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn("physicsiq/ball_in_sand", result.stdout)

    def test_leakage_audit_rejects_unscoped_training_rows(self):
        path = ROOT / "predictions" / "unittest_training_manifest.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text('{"sample_id":"unknown_scope"}\n', encoding="utf-8")
        result = self.run_cli("audit-leakage", "--training-manifest", str(path), check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn('"unscoped_rows": 1', result.stdout)
        self.assertIn('"passed": false', result.stdout)

    def test_hard_negative_generator_rejects_unsafe_run_name(self):
        result = subprocess.run(
            [
                sys.executable,
                "tools/make_hard_negative_run.py",
                "--variant", "copy",
                "--run-name", "../contracts",
            ],
            cwd=ROOT, text=True, capture_output=True, check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid run name", result.stderr)
        self.assertTrue((ROOT / "contracts").is_dir())

    def test_copy_hard_negative_generator_writes_synthetic_gold(self):
        result = subprocess.run(
            [sys.executable, "tools/make_hard_negative_run.py", "--variant", "copy",
             "--run-name", "unittest_hardneg"],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        self.assertIn("calibration_gold.jsonl", result.stdout)
        self.assertEqual(
            len(read_jsonl(ROOT / "results" / "unittest_hardneg" / "calibration_gold.jsonl")),
            len(bench.load_manifest(validate=True)),
        )
        gold_path = ROOT / "results" / "unittest_hardneg" / "calibration_gold.jsonl"
        self.run_cli(
            "score", "unittest_hardneg", "--judge", "vlm",
            "--judge-output", str(gold_path),
            *self.external_vlm_options(),
        )
        checked = self.run_cli("check-hard-negative", "unittest_hardneg")
        self.assertIn("PASS", checked.stdout)
        check = json.loads(
            (ROOT / "results" / "unittest_hardneg" / "hard_negative_check.json").read_text()
        )
        self.assertTrue(check["passed"])
        self.assertEqual(check["variant"], "copy")


if __name__ == "__main__":
    unittest.main()

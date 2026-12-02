"""Ablation aggregation: scene-group scores -> bootstrap CI -> scores_long/summary."""
import argparse
import csv
import json
import os
CFV_REPO = os.environ.get("CFV_REPO", os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../../..")))
import statistics
import sys

import numpy as np

BENCH_ROOT = f"{CFV_REPO}/cf_vedit_bench"
RESULTS = os.path.join(BENCH_ROOT, "results")

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20260727

W = {"target": 0.2, "consequence": 0.5, "preservation": 0.3}

HUMAN_PENDING = ["real_consequence_human", "overall"]


def real_scene_group_map():
    """sample_id -> scene_group for the real track."""
    out = {}
    for line in open(os.path.join(BENCH_ROOT, "manifest.jsonl")):
        if line.strip():
            r = json.loads(line)
            out[r["sample_id"]] = r.get("scene_group") or r["sample_id"]
    return out


def load_sim(run_dir):
    """[(scene_group, metric, score)] from the reference-based sim scorer."""
    path = os.path.join(run_dir, "benchmarks", "kubric_sim", "per_sample.jsonl")
    if not os.path.exists(path):
        return [], {}
    rows, missing = [], {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        sg = r["scene_group"]
        if r.get("status") != "ok":
            missing[sg] = r.get("status", "missing")
            continue
        t = float(r["gain_target_clamped"])
        c = float(r["gain_consequence_clamped"])
        p = float(r["preservation"])
        rows += [(sg, "sim_target", t), (sg, "sim_consequence", c),
                 (sg, "sim_preservation", p),
                 (sg, "s_sim", W["target"] * t + W["consequence"] * c
                  + W["preservation"] * p)]
    return rows, missing


def load_real(run_dir, sg_map):
    """[(scene_group, metric, score)] from the VLM judge output."""
    path = os.path.join(run_dir, "per_sample.jsonl")
    if not os.path.exists(path):
        return [], {}
    per_sample, missing = {}, {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r["sample_id"]
        sg = sg_map.get(sid, sid)
        if r.get("missing") or r.get("status") != "ok":
            missing[sid] = "missing" if r.get("missing") else r.get("status", "failed")
            continue
        pres = list((r.get("preserve_scores") or {}).values())
        eff = list((r.get("effect_scores") or {}).values())
        m = {
            "real_vlm_edit": r["edit_score"] / 4.0,
            "real_vlm_preservation": (statistics.mean(pres) / 4.0) if pres else None,
            "real_vlm_consequence": (statistics.mean(eff) / 4.0) if eff else None,
            "real_vlm_quality": statistics.mean(
                [r["temporal_consistency"], r["artifact_freedom"]]) / 4.0,
        }
        m = {k: v for k, v in m.items() if v is not None}
        m["s_real_vlm"] = (W["target"] * m.get("real_vlm_edit", 0.0)
                           + W["consequence"] * m.get("real_vlm_consequence", 0.0)
                           + W["preservation"] * m.get("real_vlm_preservation", 0.0))
        per_sample.setdefault(sg, []).append(m)
    rows = []
    for sg, ms in per_sample.items():
        for metric in sorted({k for m in ms for k in m}):
            vals = [m[metric] for m in ms if metric in m]
            rows.append((sg, metric, statistics.mean(vals)))
    return rows, missing


def boot_mean_ci(vals, rng, n=BOOTSTRAP_N):
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return None, None, None
    idx = rng.integers(0, a.size, size=(n, a.size))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_delta_ci(vals_run, vals_base, groups, rng, n=BOOTSTRAP_N):
    """Paired scene-group bootstrap of mean(run) - mean(a00) over shared groups."""
    shared = [g for g in groups if g in vals_run and g in vals_base]
    if len(shared) < 2:
        return None, None, None, len(shared)
    d = np.array([vals_run[g] - vals_base[g] for g in shared], dtype=float)
    idx = rng.integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)), len(shared))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", required=True)
    ap.add_argument("--runs", required=True,
                    help="comma list of `run_id:track=bench_run_name` entries. Track "
                         "is explicit because the baseline stores BOTH tracks under a "
                         "single run name (results/<run>/per_sample.jsonl for real, "
                         "results/<run>/benchmarks/kubric_sim/ for sim).")
    args = ap.parse_args()

    sg_map = real_scene_group_map()
    long_rows, missing_report = [], {}
    # run_id -> track -> metric -> {scene_group: score}
    table = {}

    for spec in args.runs.split(","):
        spec = spec.strip()
        if not spec:
            continue
        key, _, bench_name = spec.partition("=")
        run_id, _, track = key.partition(":")
        if track not in ("sim", "real"):
            sys.exit(f"bad --runs entry {spec!r}: expected run_id:track=bench_run_name")
        run_dir = os.path.join(RESULTS, bench_name)
        if not os.path.isdir(run_dir):
            missing_report[f"{run_id}/{track}"] = f"no results dir: {run_dir}"
            print(f"[warn] missing results dir for {run_id} ({track}): {run_dir}",
                  file=sys.stderr)
            continue
        rows, miss = (load_sim(run_dir) if track == "sim"
                      else load_real(run_dir, sg_map))
        if miss:
            missing_report[f"{run_id}/{track}"] = miss
        for sg, metric, score in rows:
            long_rows.append({"run_id": run_id, "track": track,
                              "scene_group_id": sg, "metric": metric,
                              "score": f"{score:.6f}"})
            table.setdefault(run_id, {}).setdefault(track, {}).setdefault(
                metric, {})[sg] = score

    os.makedirs(args.exp_root, exist_ok=True)
    long_path = os.path.join(args.exp_root, "scores_long.csv")
    with open(long_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["run_id", "track", "scene_group_id", "metric", "score"])
        w.writeheader()
        w.writerows(long_rows)
    print(f"[agg] scores_long.csv: {len(long_rows)} rows -> {long_path}")

    summary = []
    for run_id in sorted(table):
        for track in sorted(table[run_id]):
            for metric in sorted(table[run_id][track]):
                vals = table[run_id][track][metric]
                groups = sorted(vals)
                rng = np.random.default_rng(
                    [BOOTSTRAP_SEED] + [ord(c) for c in f"{run_id}|{track}|{metric}"])
                mean, lo, hi = boot_mean_ci([vals[g] for g in groups], rng)
                base = table.get("a00", {}).get(track, {}).get(metric, {})
                if run_id == "a00" or not base:
                    dm = dlo = dhi = None
                    npair = len(groups)
                else:
                    drng = np.random.default_rng(
                        [BOOTSTRAP_SEED, 1] + [ord(c) for c in f"{run_id}|{track}|{metric}"])
                    dm, dlo, dhi, npair = paired_delta_ci(vals, base, groups, drng)
                summary.append({
                    "run_id": run_id, "track": track, "metric": metric,
                    "mean": f"{mean:.4f}",
                    "ci_lo": f"{lo:.4f}", "ci_hi": f"{hi:.4f}",
                    "delta_vs_a00": "" if dm is None else f"{dm:+.4f}",
                    "d_ci_lo": "" if dlo is None else f"{dlo:+.4f}",
                    "d_ci_hi": "" if dhi is None else f"{dhi:+.4f}",
                    "n": len(groups), "n_paired": npair, "status": "ok",
                })
    for run_id in sorted(table):
        for metric in HUMAN_PENDING:
            summary.append({"run_id": run_id, "track": "real", "metric": metric,
                            "mean": "", "ci_lo": "", "ci_hi": "", "delta_vs_a00": "",
                            "d_ci_lo": "", "d_ci_hi": "", "n": 0, "n_paired": 0,
                            "status": "pending_human_scoring"})

    sum_path = os.path.join(args.exp_root, "summary.csv")
    with open(sum_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["run_id", "track", "metric", "mean", "ci_lo", "ci_hi",
                                "delta_vs_a00", "d_ci_lo", "d_ci_hi", "n", "n_paired",
                                "status"])
        w.writeheader()
        w.writerows(summary)
    print(f"[agg] summary.csv: {len(summary)} rows -> {sum_path}")

    with open(os.path.join(args.exp_root, "missing_report.json"), "w") as fh:
        json.dump({"bootstrap_n": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED,
                   "missing": missing_report}, fh, indent=1)
    if missing_report:
        print(f"[agg] MISSING/FAILED entries recorded: "
              f"{json.dumps(missing_report)[:500]}", file=sys.stderr)


if __name__ == "__main__":
    main()

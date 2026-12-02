"""Track scores and the CF-VEdit Bench overall score."""

import bootstrap

__all__ = ["AXIS_WEIGHTS", "TRACK_WEIGHTS", "build_composite", "track_score"]

AXIS_WEIGHTS = {"edit": 0.2, "consequence": 0.5, "preservation": 0.3}
TRACK_WEIGHTS = {"sim": 0.5, "real": 0.5}
NULL_BASELINE = 0.30  # 0.2*0 + 0.5*0 + 0.3*1


class CompositeError(RuntimeError):
    pass


def track_score(edit, consequence, preservation):
    """Weighted axis score, or None if any axis is unmeasured."""
    if any(value is None for value in (edit, consequence, preservation)):
        return None
    return (
        AXIS_WEIGHTS["edit"] * edit
        + AXIS_WEIGHTS["consequence"] * consequence
        + AXIS_WEIGHTS["preservation"] * preservation
    )


def _per_group(rows, key):
    """Collapse per-task values to one value per scene group."""
    by_group = {}
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        by_group.setdefault(row["scene_group"], []).append(value)
    return {group: sum(values) / len(values) for group, values in by_group.items()}


def build_composite(real_summary, real_rows, sim_summary, sim_rows, *, resamples=None, seed=None):
    """Combine both tracks, with a paired scene-group bootstrap on each."""
    kwargs = {}
    if resamples is not None:
        kwargs["resamples"] = resamples
    if seed is not None:
        kwargs["seed"] = seed

    real_axes = {
        "edit": real_summary.get("edit_success"),
        "consequence": real_summary.get("consequence_axis"),
        "preservation": real_summary.get("preservation_axis"),
    }
    sim_axes = {
        "edit": (sim_summary.get("axes") or {}).get("target"),
        "consequence": (sim_summary.get("axes") or {}).get("consequence"),
        "preservation": (sim_summary.get("axes") or {}).get("preservation"),
    }
    s_real = track_score(**real_axes)
    s_sim = track_score(**sim_axes)
    if s_real is None or s_sim is None:
        raise CompositeError(
            "both tracks must have all three axes measured before an overall score exists"
        )

    real_task_scores = {
        row["scene_group"]: score
        for row, score in (
            (row, track_score(
                row.get("edit_success"),
                row.get("consequence_axis"),
                row.get("preservation_axis"),
            ))
            for row in real_rows
        )
        if score is not None
    }
    sim_task_scores = {
        row["scene_group"]: score
        for row, score in (
            (row, track_score(
                row.get("gain_target_clamped"),
                row.get("gain_consequence_clamped"),
                row.get("preservation"),
            ))
            for row in sim_rows
        )
        if score is not None
    }

    overall_ci = bootstrap.weighted_track_ci(
        {"sim": sim_task_scores, "real": real_task_scores}, TRACK_WEIGHTS, **kwargs
    )
    return {
        "benchmark_version": "1.0.0",
        "axis_weights": dict(AXIS_WEIGHTS),
        "track_weights": dict(TRACK_WEIGHTS),
        "tracks": {
            "real": {
                "axes": real_axes,
                "score": s_real,
                "n_scene_groups": len(real_task_scores),
                "ci": bootstrap.bootstrap_mean_ci(real_task_scores, **kwargs),
                "judge": real_summary.get("judge"),
                "evaluation_mode": real_summary.get("evaluation_mode"),
                "benchmark_eligible": real_summary.get("benchmark_eligible"),
            },
            "sim": {
                "axes": sim_axes,
                "score": s_sim,
                "n_scene_groups": len(sim_task_scores),
                "ci": bootstrap.bootstrap_mean_ci(sim_task_scores, **kwargs),
                "representation_space": sim_summary.get("representation_space"),
            },
        },
        "s_overall": TRACK_WEIGHTS["sim"] * s_sim + TRACK_WEIGHTS["real"] * s_real,
        "s_overall_ci": overall_ci,
        "interpretation": {
            "null_baseline": NULL_BASELINE,
            "null_baseline_note": (
                "Doing nothing scores 0.30 on BOTH tracks by construction "
                "(preservation 1, edit 0, consequence 0). It is not the floor: a "
                "method that damages the video scores lower. copy_source must "
                "appear on the leaderboard so 0.30 is legible."
            ),
            "ceiling_comparable": False,
            "ceiling_note": (
                "The simulation ceiling is reachable by construction (output the "
                "reference); the real ceiling requires three raters scoring 4 on "
                "every item and is effectively never reached. Track scores are "
                "comparable at the low end, not the high end."
            ),
        },
    }

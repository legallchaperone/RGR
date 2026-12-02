#!/usr/bin/env python3
"""Dependency-free SVG renderer for CF-VEdit benchmark result summaries."""

import html
import json
from pathlib import Path


WIDTH = 1200
BG = "#08111f"
PANEL = "#111d30"
PANEL_ALT = "#16243a"
TEXT = "#eef6ff"
MUTED = "#91a4bd"
PRESERVE = "#36d6b2"
CONSEQUENCE = "#ffbd59"
ACCENT = "#72a7ff"
DANGER = "#ff6b81"


def _escape(value):
    return html.escape(str(value), quote=True)


def _rect(parts, x, y, width, height, fill, radius=14, stroke=None):
    border = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    parts.append(
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
        f'rx="{radius}" fill="{fill}"{border}/>'
    )


def _text(parts, x, y, value, size=18, fill=TEXT, weight=400, anchor="start"):
    parts.append(
        f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{_escape(value)}</text>'
    )


def _score(value):
    return max(0.0, min(1.0, float(value or 0.0)))


def _metric_card(parts, x, y, width, title, value, color, subtitle):
    value = _score(value)
    _rect(parts, x, y, width, 142, PANEL)
    _text(parts, x + 22, y + 31, title.upper(), 14, MUTED, 700)
    _text(parts, x + 22, y + 86, f"{value:.3f}", 46, color, 750)
    _rect(parts, x + 22, y + 103, width - 44, 10, "#29374d", radius=5)
    _rect(parts, x + 22, y + 103, (width - 44) * value, 10, color, radius=5)
    _text(parts, x + 22, y + 132, subtitle, 12, MUTED)


def _small_metric(parts, x, y, width, title, value, color=ACCENT):
    value = _score(value)
    _rect(parts, x, y, width, 82, PANEL_ALT)
    _text(parts, x + 15, y + 25, title.upper(), 11, MUTED, 700)
    _text(parts, x + 15, y + 58, f"{value:.3f}", 25, color, 700)


def _category_chart(parts, y, summary):
    categories = summary.get("by_category", {})
    _text(parts, 55, y, "CATEGORY BREAKDOWN", 16, TEXT, 750)
    _text(parts, 1145, y, "scene-group macro", 12, MUTED, 400, "end")
    y += 22
    _rect(parts, 40, y, 1120, max(90, len(categories) * 58 + 30), PANEL)
    bar_x = 310
    bar_width = 770
    for index, (category, values) in enumerate(sorted(categories.items())):
        row_y = y + 30 + index * 58
        _text(parts, 62, row_y + 15, category, 14, TEXT, 600)
        preservation = _score(values.get("preservation_axis"))
        consequence = _score(values.get("consequence_axis"))
        _rect(parts, bar_x, row_y, bar_width, 12, "#29374d", radius=6)
        _rect(parts, bar_x, row_y, bar_width * preservation, 12, PRESERVE, radius=6)
        _rect(parts, bar_x, row_y + 20, bar_width, 12, "#29374d", radius=6)
        _rect(parts, bar_x, row_y + 20, bar_width * consequence, 12, CONSEQUENCE, radius=6)
        _text(parts, 1135, row_y + 11, f"P {preservation:.3f}", 11, PRESERVE, 650, "end")
        _text(parts, 1135, row_y + 31, f"C {consequence:.3f}", 11, CONSEQUENCE, 650, "end")
    return y + max(90, len(categories) * 58 + 30)


def render_result_svg(
    output_path,
    *,
    run_name,
    mode,
    summary,
    summary_sha256,
    human_meta=None,
    vlm_summary=None,
    agreement=None,
):
    """Render one standalone result image and return its path."""
    if mode not in {"automatic", "human"}:
        raise ValueError(f"unsupported visualization mode: {mode}")
    human_meta = human_meta or {}
    categories = summary.get("by_category", {})
    comparison_height = 130 if mode == "human" and vlm_summary else 0
    height = 725 + max(90, len(categories) * 58 + 30) + comparison_height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}">',
        f'<metadata>{_escape(json.dumps({"run_name": run_name, "mode": mode, "summary_sha256": summary_sha256}, sort_keys=True))}</metadata>',
        f'<rect width="{WIDTH}" height="{height}" fill="{BG}"/>',
        '<g font-family="Inter,Segoe UI,Arial,sans-serif">',
    ]

    _text(parts, 42, 54, "CF-VEdit Benchmark", 28, TEXT, 760)
    _text(parts, 42, 84, run_name, 18, MUTED, 500)
    eligible = bool(summary.get("benchmark_eligible"))
    badge_color = PRESERVE if eligible else DANGER
    badge_text = "LEADERBOARD ELIGIBLE" if eligible else "DIAGNOSTIC ONLY"
    _rect(parts, 910, 28, 245, 38, badge_color, radius=19)
    _text(parts, 1032, 53, badge_text, 13, BG, 800, "middle")

    if mode == "automatic":
        mode_title = "AUTOMATIC DIAGNOSTIC / NOT HUMAN CONSENSUS"
        mode_detail = "Diagnostic VLM view; leaderboard eligibility intentionally suppressed"
        mode_color = CONSEQUENCE
    else:
        mode_title = "HUMAN CONSENSUS"
        mode_detail = f"{human_meta.get('num_raters', 0)} RATERS  |  PAIRWISE AGREEMENT {float(human_meta.get('pairwise_accuracy', 0.0)):.3f}"
        mode_color = PRESERVE
    _rect(parts, 40, 110, 1120, 68, PANEL)
    _text(parts, 62, 139, mode_title, 17, mode_color, 800)
    _text(parts, 62, 163, mode_detail, 13, MUTED, 500)
    _text(parts, 1138, 151, "NO COMBINED SCORE", 13, TEXT, 800, "end")

    _metric_card(
        parts, 40, 198, 545, "Preservation axis",
        summary.get("preservation_axis", 0), PRESERVE,
        "Fraction of contracted invariants preserved",
    )
    _metric_card(
        parts, 615, 198, 545, "Consequence axis",
        summary.get("consequence_axis", 0), CONSEQUENCE,
        "Fraction of downstream effects observed after target gate",
    )

    small_width = 204
    small_gap = 25
    small_metrics = (
        ("Edit success", summary.get("edit_success", 0), ACCENT),
        ("Physical effect", summary.get("physical_effect", 0), CONSEQUENCE),
        ("Quality", summary.get("quality", 0), PRESERVE),
        ("Failure rate", summary.get("failure_rate", 0), DANGER),
        ("Missing rate", summary.get("missing", 0) / max(1, summary.get("n", 0)), DANGER),
    )
    for index, (title, value, color) in enumerate(small_metrics):
        _small_metric(parts, 40 + index * (small_width + small_gap), 360, small_width, title, value, color)

    _rect(parts, 40, 462, 1120, 72, PANEL)
    _text(parts, 62, 489, f"{summary.get('n', 0)} tasks", 15, TEXT, 650)
    _text(parts, 210, 489, f"{summary.get('n_scene_groups', 0)} independent scene groups", 15, TEXT, 650)
    _text(parts, 510, 489, f"{summary.get('missing', 0)} missing", 15, TEXT, 650)
    _text(parts, 62, 518, "Primary aggregation: source_dataset + scene_group macro average", 12, MUTED)
    _text(parts, 1138, 504, f"mode: {summary.get('evaluation_mode', mode)}", 12, mode_color, 700, "end")

    y = 570
    if mode == "human" and vlm_summary:
        _text(parts, 55, y, "VLM COMPARISON", 16, TEXT, 750)
        y += 20
        _rect(parts, 40, y, 1120, 94, PANEL)
        comparison = (
            ("VLM preservation", vlm_summary.get("preservation_axis", 0), PRESERVE),
            ("VLM consequence", vlm_summary.get("consequence_axis", 0), CONSEQUENCE),
            ("VLM edit success", vlm_summary.get("edit_success", 0), ACCENT),
            ("Human-VLM accuracy", (agreement or {}).get("overall_accuracy", 0), TEXT),
        )
        for index, (label, value, color) in enumerate(comparison):
            x = 62 + index * 272
            _text(parts, x, y + 27, label.upper(), 10, MUTED, 700)
            _text(parts, x, y + 65, f"{_score(value):.3f}", 27, color, 750)
        y += 130

    chart_end = _category_chart(parts, y, summary)
    footer_y = chart_end + 35
    _text(parts, 42, footer_y, f"benchmark {summary.get('benchmark_version', '')}", 11, MUTED)
    _text(parts, 42, footer_y + 20, f"summary_sha256: {summary_sha256}", 10, MUTED)
    _text(parts, 1158, footer_y + 20, "Separate axes; no total score", 11, MUTED, 600, "end")
    parts.extend(["</g>", "</svg>"])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return output_path

"""Deterministic interface between benchmark contracts and versioned judge prompts."""

import rubric

__all__ = ["build_prompt_rows"]


def _prompt_for(row, contract):
    preserve = "\n".join(
        f"- {item['id']}: {item['description']}" for item in contract["preserve_items"]
    )
    effects = "\n".join(
        f"- {item['id']} ({item['kind']}): {item['description']}"
        for item in contract["effects"]
    )
    preserve_template = ", ".join(f'"{item["id"]}": 0' for item in contract["preserve_items"])
    effect_template = ", ".join(f'"{item["id"]}": 0' for item in contract["effects"])
    return f"""You are judging a CF-VEdit counterfactual video edit.

Inputs:
1. Original source video.
2. Edited candidate video.
3. Operation: {row['operation']}
4. Edit request: {row['instruction']}
5. Target: {row['target_ref']}

Score every item below on this 0-{rubric.MAX_LEVEL} scale:
{rubric.anchor_block()}

Preserve items (score how well each is left unchanged at object/identity level):
{preserve}

Required counterfactual effects (score how well each downstream consequence is realised):
{effects}

Judge only the final edited video. Do not use model internals. Evaluate every listed item independently.

Answer only JSON with exactly this shape:
{{
  "edit_score": 0,
  "preserve_scores": {{{preserve_template}}},
  "effect_scores": {{{effect_template}}},
  "temporal_consistency": 0,
  "artifact_freedom": 0,
  "short_reason": ""
}}

Rules:
- edit_score judges only whether the requested target itself was removed.
- Effects are downstream consequences, not a second vote on target placement.
- Judge each preserve item separately; do not require preservation again inside an effect.
- preserve_scores and effect_scores must contain exactly the listed IDs, every one of them, and no others.
- If edit_score is 0 the target is still present, so every effect score must be 0.
- Every field is scored so that {rubric.MAX_LEVEL} is best. artifact_freedom is {rubric.MAX_LEVEL} when the edit is clean and 0 when it is full of artifacts.
- Do not infer physical success from target placement alone.
- Penalize one-frame edits, unrelated scene changes, identity drift, and major artifacts.
"""


def build_prompt_rows(manifest_rows, load_contract, prompt_version):
    """Build canonical prompt rows; callers provide only contract lookup and version."""
    return [
        {
            "sample_id": row["sample_id"],
            "prompt_version": prompt_version,
            "prompt": _prompt_for(row, load_contract(row)),
        }
        for row in manifest_rows
    ]

#!/usr/bin/env python3
"""Regenerate versioned VLM prompts from manifest + atomic contracts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench import (  # noqa: E402
    PROMPT_VERSION,
    load_contract_for_manifest_row,
    load_manifest,
    write_jsonl,
)
from prompt_contract import build_prompt_rows  # noqa: E402


def main():
    prompts = build_prompt_rows(
        load_manifest(validate=False),
        load_contract_for_manifest_row,
        PROMPT_VERSION,
    )
    path = ROOT / "judges" / "vlm_prompts.jsonl"
    write_jsonl(path, prompts)
    print(f"wrote {len(prompts)} prompts: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Special-token registration helpers for the dual-fork E2W head."""
from __future__ import annotations

SEG_DIR = "[SEG_DIR]"
SEG_IND = "[SEG_IND]"
EDIT = "[EDIT]"
E2W_SPECIAL_TOKENS = (SEG_DIR, SEG_IND, EDIT)

# Registration order IS the id assignment order: the combined list MUST keep
# these five first and the three E2W tokens after.
SA2VA_SPECIAL_TOKENS = ("[SEG]", "<p>", "</p>", "<vp>", "</vp>")
ALL_SPECIAL_TOKENS = SA2VA_SPECIAL_TOKENS + E2W_SPECIAL_TOKENS


def single_token_id(tokenizer, token: str) -> int:
    ids = tokenizer(token, add_special_tokens=False).input_ids
    if len(ids) != 1:
        raise ValueError(
            f"{token!r} did not register as a single special token (got ids={ids}); "
            "add it to the config `special_tokens` and resize embeddings first.")
    return ids[0]


def resolve_e2w_token_ids(tokenizer) -> dict[str, int]:
    return {
        "seg_dir_idx": single_token_id(tokenizer, SEG_DIR),
        "seg_ind_idx": single_token_id(tokenizer, SEG_IND),
        "edit_token_idx": single_token_id(tokenizer, EDIT),
    }

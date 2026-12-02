"""Unit tests for the E2W token-id bookkeeping (model.tokens)."""
import sys
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from e2w_localization.model import tokens as tk  # noqa: E402


class _Ids:
    def __init__(self, ids):
        self.input_ids = ids


class _FakeTokenizer:
    """Maps registered special tokens to single ids; unregistered -> multi-id split."""
    def __init__(self, registered):
        self._vocab = {t: 1000 + i for i, t in enumerate(registered)}

    def __call__(self, text, add_special_tokens=True):
        if text in self._vocab:
            return _Ids([self._vocab[text]])
        return _Ids([ord(c) for c in text[:2]] or [0, 0])


class TokenResolutionTest(unittest.TestCase):
    def test_resolves_three_ids_when_registered(self):
        tok = _FakeTokenizer(list(tk.E2W_SPECIAL_TOKENS))
        ids = tk.resolve_e2w_token_ids(tok)
        self.assertEqual(set(ids), {"seg_dir_idx", "seg_ind_idx", "edit_token_idx"})
        self.assertEqual(len(set(ids.values())), 3)
        self.assertEqual(ids["seg_dir_idx"], tk.single_token_id(tok, tk.SEG_DIR))

    def test_unregistered_token_raises(self):
        tok = _FakeTokenizer([tk.SEG_DIR, tk.SEG_IND])  # EDIT not registered
        with self.assertRaises(ValueError):
            tk.resolve_e2w_token_ids(tok)

    def test_template_order_is_dir_then_ind_then_edit(self):
        self.assertEqual(tk.E2W_SPECIAL_TOKENS, (tk.SEG_DIR, tk.SEG_IND, tk.EDIT))


if __name__ == "__main__":
    unittest.main()

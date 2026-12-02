"""Unit tests for the data adapter (training.data), seg and cf modes."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from e2w_localization.training import data as adapter  # noqa: E402


def _write_clip(root: Path, seq: str, sample: str, *, frames: int, box, empty_frames=()):
    fdir = root / "frames" / seq
    fdir.mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    h, w = 64, 96
    mask = np.zeros((frames, h, w), dtype=bool)
    y0, x0, y1, x1 = box
    for t in range(frames):
        Image.fromarray(np.full((h, w, 3), 100, np.uint8)).save(fdir / f"{t:05d}.jpg")
        if t not in empty_frames:
            mask[t, y0:y1, x0:x1] = True
    np.save(root / "masks" / f"{sample}_direct.npy", mask)
    return {
        "sample_id": sample, "sequence": seq, "target_ref": "the box",
        "instruction": "remove the box", "operation": "remove",
        "frames_dir": f"frames/{seq}", "direct_mask_npy": f"masks/{sample}_direct.npy",
        "indirect_mask_npy": f"masks/{sample}_direct.npy",
        "label_quality": {"direct": "davis_gt"},
    }


class TrainingDataAdapterTest(unittest.TestCase):
    def _build(self, tmp, **kw):
        root = Path(tmp) / "out"
        (root).mkdir()
        rows = [
            _write_clip(root, "seqA", "seqA_obj000", frames=10, box=(10, 10, 40, 50),
                        empty_frames=(0,)),
            _write_clip(root, "seqB", "seqB_obj000", frames=10, box=(20, 30, 55, 80)),
        ]
        (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        dst = Path(tmp) / "dst"
        cfg = adapter.AdapterConfig(out_root=str(root), dst=str(dst), layer="direct",
                                    frame_stride=1, val_fraction=0.5, max_val_sequences=1, **kw)
        meta = adapter.build(cfg)
        return root, dst, meta

    def test_emits_wellformed_sa2va_items_and_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, dst, meta = self._build(tmp)
            items = json.loads((dst / "annotations.json").read_text())
            self.assertGreater(len(items), 0)
            it = items[0]
            self.assertEqual(set(it), {"image", "mask", "text"})
            self.assertEqual(it["text"], ["the box"])
            self.assertEqual(len(it["mask"]), 1)
            self.assertTrue((dst / "images" / it["image"]).exists())

    def test_val_split_is_by_sequence_no_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, dst, meta = self._build(tmp)
            val_seqs = set(meta["val_sequences"])
            self.assertEqual(len(val_seqs), 1)
            train_imgs = [i["image"] for i in json.loads((dst / "annotations.json").read_text())]
            for img in train_imgs:
                self.assertFalse(any(img.startswith(v) for v in val_seqs))
            val = [json.loads(l) for l in (dst / "val.jsonl").read_text().splitlines()]
            self.assertTrue(all(v["sequence"] in val_seqs for v in val))

    def test_empty_frame_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, dst, meta = self._build(tmp)
            self.assertGreaterEqual(meta["stats"]["skipped_empty_frames"], 0)
            for it in json.loads((dst / "annotations.json").read_text()):
                self.assertFalse(it["image"].endswith("_f00000.jpg")
                                 and it["image"].startswith("seqA"))

    def test_polygon_fidelity_high_for_solid_rectangle(self):
        mask = np.zeros((64, 96), bool)
        mask[10:40, 10:50] = True
        polys = adapter._mask_to_polygons(mask, min_area_px=4)
        self.assertTrue(polys)
        self.assertGreaterEqual(adapter._polygon_fidelity(polys, mask), 0.90)

    def test_single_sequence_trains_with_no_val_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"; root.mkdir()
            row = _write_clip(root, "solo", "solo_obj000", frames=8, box=(10, 10, 40, 50))
            (root / "manifest.jsonl").write_text(json.dumps(row))
            dst = Path(tmp) / "dst"
            meta = adapter.build(adapter.AdapterConfig(out_root=str(root), dst=str(dst),
                                                       frame_stride=1, val_fraction=0.5))
            self.assertEqual(meta["val_sequences"], [])
            self.assertGreater(meta["stats"]["train_images"], 0)
            self.assertGreater(len(json.loads((dst / "annotations.json").read_text())), 0)
            self.assertEqual((dst / "val.jsonl").read_text().strip(), "")

    def test_empty_trainset_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"; root.mkdir()
            row = _write_clip(root, "blank", "blank_obj000", frames=4,
                              box=(10, 10, 40, 50), empty_frames=(0, 1, 2, 3))
            (root / "manifest.jsonl").write_text(json.dumps(row))
            dst = Path(tmp) / "dst"
            with self.assertRaises(ValueError):
                adapter.build(adapter.AdapterConfig(out_root=str(root), dst=str(dst),
                                                    frame_stride=1, val_fraction=0.5))

    def test_fidelity_gate_drops_ring_mask(self):
        ring = np.zeros((64, 64), bool)
        ring[8:56, 8:56] = True
        ring[20:44, 20:44] = False
        polys = adapter._mask_to_polygons(ring, min_area_px=4)
        self.assertLess(adapter._polygon_fidelity(polys, ring), 0.85)


def _write_cf_clip(root: Path, seq: str, sample: str, *, frames=6, direct_box=(10, 10, 40, 50),
                   indirect_box=(0, 0, 5, 5), cot="the box is gone; shadow fades",
                   empty_indirect=False):
    fdir = root / "frames" / seq
    fdir.mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    h, w = 64, 96
    d = np.zeros((frames, h, w), bool); i = np.zeros((frames, h, w), bool)
    y0, x0, y1, x1 = direct_box; d[:, y0:y1, x0:x1] = True
    if not empty_indirect:
        y0, x0, y1, x1 = indirect_box; i[:, y0:y1, x0:x1] = True
    for t in range(frames):
        Image.fromarray(np.full((h, w, 3), 100, np.uint8)).save(fdir / f"{t:05d}.jpg")
    np.save(root / "masks" / f"{sample}_direct.npy", d)
    np.save(root / "masks" / f"{sample}_indirect.npy", i)
    return {
        "sample_id": sample, "sequence": seq, "operation": "remove",
        "instruction": "remove the box", "target_ref": "the box",
        "frames_dir": f"frames/{seq}",
        "direct_mask_npy": f"masks/{sample}_direct.npy",
        "indirect_mask_npy": f"masks/{sample}_indirect.npy",
        "post_removal_description": cot, "label_quality": {"direct": "davis_gt"},
    }


class CFAdapterTest(unittest.TestCase):
    def test_cf_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"; root.mkdir()
            rows = [_write_cf_clip(root, "seqA", "seqA_obj000"),
                    _write_cf_clip(root, "seqB", "seqB_obj000")]
            (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            dst = Path(tmp) / "dst"
            meta = adapter.build_cf(adapter.CFAdapterConfig(
                out_root=str(root), dst=str(dst), val_fraction=0.5, max_val_sequences=1,
                allow_unfiltered=True))
            train = [json.loads(l) for l in (dst / "cf_train.jsonl").read_text().splitlines()]
            val = [json.loads(l) for l in (dst / "cf_val.jsonl").read_text().splitlines()]
            self.assertEqual(len(train) + len(val), 2)
            self.assertEqual(len(val), 1)
            it = train[0]
            self.assertEqual(set(it) >= {"direct_mask_npy", "indirect_mask_npy", "cot",
                                         "instruction", "target_ref", "frames_dir"}, True)
            self.assertTrue(it["cot"])
            self.assertFalse(set(t["sequence"] for t in train) & set(v["sequence"] for v in val))

    def test_empty_direct_skipped_empty_indirect_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"; root.mkdir()
            rows = [
                _write_cf_clip(root, "seqA", "seqA_obj000", empty_indirect=True),
                _write_cf_clip(root, "seqB", "seqB_obj000"),
            ]
            bad = _write_cf_clip(root, "seqC", "seqC_obj000")
            np.save(root / "masks" / "seqC_obj000_direct.npy",
                    np.zeros((6, 64, 96), bool))
            rows.append(bad)
            (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            dst = Path(tmp) / "dst"
            meta = adapter.build_cf(adapter.CFAdapterConfig(
                out_root=str(root), dst=str(dst), val_fraction=0.34, max_val_sequences=1,
                allow_unfiltered=True))
            self.assertEqual(meta["stats"]["skipped_empty_direct"], 1)
            self.assertGreaterEqual(meta["stats"]["empty_indirect_clips"], 1)

    def test_cf_empty_trainset_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"; root.mkdir()
            row = _write_cf_clip(root, "solo", "solo_obj000")
            np.save(root / "masks" / "solo_obj000_direct.npy", np.zeros((6, 64, 96), bool))
            (root / "manifest.jsonl").write_text(json.dumps(row))
            dst = Path(tmp) / "dst"
            with self.assertRaises(ValueError):
                adapter.build_cf(adapter.CFAdapterConfig(out_root=str(root), dst=str(dst),
                                                         allow_unfiltered=True))

    def test_cf_requires_filtered_or_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"; root.mkdir()
            (root / "manifest.jsonl").write_text(json.dumps(
                _write_cf_clip(root, "seqA", "seqA_obj000")))
            dst = Path(tmp) / "dst"
            with self.assertRaises(ValueError) as ctx:
                adapter.build_cf(adapter.CFAdapterConfig(out_root=str(root), dst=str(dst)))
            self.assertIn("filtered.jsonl", str(ctx.exception))

    def test_cf_reads_filtered_and_prefers_cot_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"; root.mkdir()
            row = _write_cf_clip(root, "seqA", "seqA_obj000", cot="OLD SCENE CAPTION")
            row["cot_text"] = "STRUCTURED COT"; row["cot"] = {"referent": "r"}
            (root / "filtered.jsonl").write_text(json.dumps(row))
            (root / "manifest.jsonl").write_text(json.dumps(_write_cf_clip(root, "seqZ", "seqZ_obj000")))
            dst = Path(tmp) / "dst"
            adapter.build_cf(adapter.CFAdapterConfig(out_root=str(root), dst=str(dst), val_fraction=0.0))
            items = [json.loads(l) for l in (dst / "cf_train.jsonl").read_text().splitlines()]
            self.assertEqual([it["sequence"] for it in items], ["seqA"])
            self.assertEqual(items[0]["cot"], "STRUCTURED COT")


if __name__ == "__main__":
    unittest.main()

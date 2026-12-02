"""Build Sa2VA training data from a removal manifest."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AdapterConfig:
    out_root: str
    dst: str
    layer: str = "direct"
    frame_stride: int = 5
    min_area_px: int = 12
    val_fraction: float = 0.15
    max_val_sequences: int = 12
    require_nonempty: bool = True
    min_fidelity: float = 0.85


def _mask_to_polygons(mask_2d, min_area_px: int) -> list[list[float]]:
    """Binary (H,W) -> list of COCO polygons [x1,y1,x2,y2,...] (>=3 points)."""
    import cv2
    import numpy as np

    m = (np.asarray(mask_2d) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys: list[list[float]] = []
    for c in contours:
        if cv2.contourArea(c) < min_area_px:
            continue
        pts = c.reshape(-1, 2)
        if pts.shape[0] < 3:
            continue
        polys.append([float(v) for v in pts.flatten()])
    return polys


def _polygon_fidelity(polys: list[list[float]], mask_2d) -> float:
    """IoU of the polygons rasterized back (the way Sa2VA will) vs the source mask."""
    import numpy as np
    from pycocotools import mask as mask_utils

    gt = np.asarray(mask_2d) > 0
    h, w = gt.shape
    b = np.zeros((h, w), dtype=np.uint8)
    for seg in polys:
        b += mask_utils.decode(mask_utils.frPyObjects([seg], h, w)).squeeze().astype(np.uint8)
    b = b > 0
    union = (b | gt).sum()
    return float((b & gt).sum() / union) if union else 1.0


def _split_sequences(sequences: list[str], val_fraction: float, max_val: int) -> set[str]:
    """Deterministic held-out sequence set."""
    seqs = sorted(set(sequences))
    if len(seqs) < 2:
        return set()
    n_val = min(max_val, max(1, round(len(seqs) * val_fraction)))
    if n_val >= len(seqs):
        n_val = max(1, len(seqs) // 5)
    stride = max(1, len(seqs) // n_val)
    return set(seqs[::stride][:n_val])


def build(cfg: AdapterConfig) -> dict:
    import numpy as np
    from PIL import Image

    out_root = Path(cfg.out_root)
    dst = Path(cfg.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (out_root / "manifest.jsonl").read_text().splitlines() if l.strip()]

    mask_field = "direct_mask_npy" if cfg.layer == "direct" else "indirect_mask_npy"
    val_seqs = _split_sequences([r["sequence"] for r in rows], cfg.val_fraction, cfg.max_val_sequences)

    train_items: list[dict] = []
    val_records: list[dict] = []
    stats = {"train_images": 0, "val_clips": 0, "skipped_empty_frames": 0,
             "skipped_no_polygon": 0, "skipped_low_fidelity": 0, "rows": len(rows)}

    for r in rows:
        sid, seq, phrase = r["sample_id"], r["sequence"], r["target_ref"]
        if not phrase:
            continue
        mask = np.load(out_root / r[mask_field])          # (T,H,W) bool
        frame_paths = sorted((out_root / r["frames_dir"]).glob("*.jpg"))
        T = min(len(frame_paths), mask.shape[0])
        is_val = seq in val_seqs

        if is_val:
            val_records.append({"sample_id": sid, "sequence": seq, "target_ref": phrase,
                                "frames_dir": r["frames_dir"], "mask_npy": r[mask_field],
                                "num_frames": T})
            stats["val_clips"] += 1
            continue

        for t in range(0, T, cfg.frame_stride):
            m = mask[t]
            if cfg.require_nonempty and m.sum() == 0:
                stats["skipped_empty_frames"] += 1
                continue
            polys = _mask_to_polygons(m, cfg.min_area_px)
            if not polys:
                stats["skipped_no_polygon"] += 1
                continue
            if _polygon_fidelity(polys, m) < cfg.min_fidelity:
                stats["skipped_low_fidelity"] += 1
                continue
            img_name = f"{sid}_f{t:05d}.jpg"
            Image.open(frame_paths[t]).convert("RGB").save(dst / "images" / img_name)
            train_items.append({"image": img_name, "mask": [polys], "text": [phrase]})
            stats["train_images"] += 1

    if not train_items:
        raise ValueError(
            f"adapter produced 0 training frames from {stats['rows']} rows "
            f"(val_sequences={sorted(val_seqs)}, stats={stats}). Check that "
            f"'{mask_field}' masks are non-empty and pass the fidelity gate, and "
            "that the manifest has >=2 sequences if you want a held-out split.")

    (dst / "annotations.json").write_text(json.dumps(train_items))
    with (dst / "val.jsonl").open("w") as f:
        for v in val_records:
            f.write(json.dumps(v) + "\n")
    meta = {"config": asdict(cfg), "val_sequences": sorted(val_seqs), "stats": stats}
    (dst / "adapter_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


@dataclass(frozen=True)
class CFAdapterConfig:
    out_root: str
    dst: str
    val_fraction: float = 0.15
    max_val_sequences: int = 12
    require_direct_nonempty: bool = True
    allow_unfiltered: bool = False
    # an empty Ma (indirect) is KEPT


def build_cf(cfg: CFAdapterConfig) -> dict:
    """Emit cf_train.jsonl + cf_val.jsonl of clip pointers for the dual-fork trainer."""
    import numpy as np

    out_root = Path(cfg.out_root)
    dst = Path(cfg.dst)
    dst.mkdir(parents=True, exist_ok=True)
    filtered = out_root / "filtered.jsonl"
    if filtered.exists():
        src = filtered
    elif cfg.allow_unfiltered:
        src = out_root / "manifest.jsonl"
    else:
        raise ValueError(
            f"{filtered} not found; pass --allow-unfiltered to use manifest.jsonl")
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    val_seqs = _split_sequences([r["sequence"] for r in rows], cfg.val_fraction, cfg.max_val_sequences)

    train, val = [], []
    stats = {"rows": len(rows), "train_clips": 0, "val_clips": 0,
             "skipped_empty_direct": 0, "skipped_no_ref": 0, "empty_indirect_clips": 0,
             "missing_cot_clips": 0}

    for r in rows:
        if not r.get("target_ref") or not r.get("instruction"):
            stats["skipped_no_ref"] += 1
            continue
        direct = np.load(out_root / r["direct_mask_npy"], allow_pickle=False)
        if cfg.require_direct_nonempty and not direct.any():
            stats["skipped_empty_direct"] += 1
            continue
        indirect = np.load(out_root / r["indirect_mask_npy"], allow_pickle=False)
        cot = (r.get("cot_text") or r.get("post_removal_description") or "").strip()
        if not cot:
            stats["missing_cot_clips"] += 1
        if not indirect.any():
            stats["empty_indirect_clips"] += 1
        item = {
            "sample_id": r["sample_id"],
            "sequence": r["sequence"],
            "instruction": r["instruction"],
            "target_ref": r["target_ref"],
            "cot": cot,
            "cot_segments": r.get("cot"),
            "frames_dir": r["frames_dir"],
            "direct_mask_npy": r["direct_mask_npy"],     # (T,H,W) bool
            "indirect_mask_npy": r["indirect_mask_npy"], # (T,H,W) bool
            "num_frames": int(min(direct.shape[0], indirect.shape[0])),
            "label_quality": r.get("label_quality", {}),
        }
        if r["sequence"] in val_seqs:
            val.append(item); stats["val_clips"] += 1
        else:
            train.append(item); stats["train_clips"] += 1

    if not train:
        raise ValueError(f"CF adapter produced 0 training clips from {stats['rows']} rows "
                         f"(val_sequences={sorted(val_seqs)}, stats={stats}).")

    with (dst / "cf_train.jsonl").open("w") as f:
        for it in train:
            f.write(json.dumps(it) + "\n")
    with (dst / "cf_val.jsonl").open("w") as f:
        for it in val:
            f.write(json.dumps(it) + "\n")
    meta = {"mode": "cf", "val_sequences": sorted(val_seqs), "stats": stats}
    (dst / "cf_adapter_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="manifest -> Sa2VA finetune data")
    p.add_argument("--out-root", required=True, help="dir with manifest.jsonl")
    p.add_argument("--dst", required=True, help="destination dir")
    p.add_argument("--mode", default="seg", choices=["seg", "cf"],
                   help="seg = stock-[SEG] single-layer polygons; cf = dual-fork clip pointers")
    p.add_argument("--layer", default="direct", choices=["direct", "indirect"],
                   help="(seg mode only) which layer to rasterize")
    p.add_argument("--frame-stride", type=int, default=5, help="(seg mode only)")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--allow-unfiltered", action="store_true",
                   help="(cf mode) build from manifest.jsonl")
    args = p.parse_args(argv)

    if args.mode == "cf":
        meta = build_cf(CFAdapterConfig(out_root=args.out_root, dst=args.dst,
                                        val_fraction=args.val_fraction,
                                        allow_unfiltered=args.allow_unfiltered))
    else:
        meta = build(AdapterConfig(out_root=args.out_root, dst=args.dst, layer=args.layer,
                                   frame_stride=args.frame_stride, val_fraction=args.val_fraction))
    print(json.dumps(meta["stats"], indent=2))
    print("val sequences:", meta["val_sequences"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

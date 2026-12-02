"""Masked counterfactual gain for the paired-simulation track."""

import shutil
import subprocess

__all__ = ["Dinov2Space", "RgbSpace", "decode_video", "masked_gain", "preservation"]

# Kubric mask video: 0 = target only, 63 = target and changed,
# 127 = consequence (changed, not target), 255 = untouched background.
MASK_TARGET_LEVELS = (0, 63)
MASK_CONSEQUENCE_LEVELS = (127,)
MASK_TOLERANCE = 8


def decode_video(path, width, height, num_frames, *, gray=False):
    """Decode to a numpy array, asserting the exact expected payload size."""
    import numpy

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode simulation clips")
    pix_fmt = "gray" if gray else "rgb24"
    channels = 1 if gray else 3
    completed = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", f"scale={width}:{height}:flags=lanczos",
            "-frames:v", str(num_frames),
            "-f", "rawvideo", "-pix_fmt", pix_fmt, "-",
        ],
        check=True, capture_output=True,
    )
    expected = width * height * channels * num_frames
    if len(completed.stdout) != expected:
        raise RuntimeError(
            f"decoded payload mismatch for {path}: expected {expected}, got {len(completed.stdout)}"
        )
    shape = (num_frames, height, width) if gray else (num_frames, height, width, 3)
    return numpy.frombuffer(completed.stdout, dtype=numpy.uint8).reshape(shape)


def mask_from_levels(mask_frames, levels, tolerance=MASK_TOLERANCE):
    """Binary mask for the given grey levels, tolerant of codec wobble."""
    import numpy

    out = numpy.zeros(mask_frames.shape, dtype=bool)
    for level in levels:
        out |= numpy.abs(mask_frames.astype(numpy.int16) - level) <= tolerance
    return out


class RgbSpace:
    """Per-pixel mean absolute error in [0, 1]."""

    name = "rgb"

    def prepare(self):
        return None

    def distance_map(self, left, right):
        import numpy

        return numpy.abs(
            left.astype(numpy.float32) - right.astype(numpy.float32)
        ).mean(axis=-1) / 255.0

    def weight_map(self, mask):
        return mask.astype("float32")


class Dinov2Space:
    """Cosine distance between dense DINOv2 patch embeddings."""

    name = "dinov2"
    model_id = "facebook/dinov2-small"
    model_revision = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
    patch = 14

    def __init__(self, *, device=None, batch_size=8, grid=(60, 34), local_path=None):
        self.requested_device = device
        self.batch_size = batch_size
        self.grid_w, self.grid_h = grid
        self.width = self.grid_w * self.patch
        self.height = self.grid_h * self.patch
        self.local_path = local_path
        self._model = None

    def prepare(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        source = self.local_path or self.model_id
        kwargs = {} if self.local_path else {"revision": self.model_revision}
        processor = AutoImageProcessor.from_pretrained(
            source,
            do_center_crop=False,
            do_resize=True,
            size={"height": self.height, "width": self.width},
            **kwargs,
        )
        model = AutoModel.from_pretrained(source, **kwargs)
        device = self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self._processor = processor
        self._model = model.to(device).eval()
        self._device = device

    def _patches(self, frames):
        import numpy
        from PIL import Image

        torch = self._torch
        out = []
        for start in range(0, len(frames), self.batch_size):
            batch = [Image.fromarray(frame) for frame in frames[start:start + self.batch_size]]
            inputs = self._processor(images=batch, return_tensors="pt")
            inputs = {key: value.to(self._device) for key, value in inputs.items()}
            with torch.inference_mode():
                hidden = self._model(**inputs).last_hidden_state[:, 1:]
            out.append(hidden.cpu())
        stacked = torch.cat(out)
        return stacked.reshape(len(frames), self.grid_h, self.grid_w, -1).numpy()

    def distance_map(self, left, right):
        import numpy

        left_patches = self._patches(left)
        right_patches = self._patches(right)
        dot = (left_patches * right_patches).sum(axis=-1)
        norms = (
            numpy.linalg.norm(left_patches, axis=-1)
            * numpy.linalg.norm(right_patches, axis=-1)
        )
        return 1.0 - dot / numpy.clip(norms, 1e-8, None)

    def weight_map(self, mask):
        """Area-average the pixel mask onto the patch grid."""
        import numpy

        frames, height, width = mask.shape
        block_h = height // self.grid_h
        block_w = width // self.grid_w
        usable = mask[:, : block_h * self.grid_h, : block_w * self.grid_w].astype("float32")
        return usable.reshape(frames, self.grid_h, block_h, self.grid_w, block_w).mean(axis=(2, 4))


def _mass_weighted(distance, weight):
    """sum(w*d) / sum(w); returns (value, total_weight)."""
    total = float(weight.sum())
    if total <= 0:
        return None, 0.0
    return float((distance * weight).sum() / total), total


def masked_gain(space, factual, counterfactual, output, mask, *, epsilon):
    """Gain plus the diagnostics needed to tell "0" from "unmeasurable"."""
    weight = space.weight_map(mask)
    baseline, total_weight = _mass_weighted(space.distance_map(factual, counterfactual), weight)
    if baseline is None:
        return {"gain": None, "reason": "empty_mask", "n_effective": 0.0}
    achieved, _ = _mass_weighted(space.distance_map(output, counterfactual), weight)
    squared = float((weight ** 2).sum())
    n_effective = (total_weight ** 2) / squared if squared > 0 else 0.0
    return {
        "gain": 1.0 - achieved / (baseline + epsilon),
        "baseline_distance": baseline,
        "achieved_distance": achieved,
        "mask_weight": total_weight,
        "n_effective": n_effective,
        "reason": None,
    }


def preservation(space, factual, output, protected_mask):
    """Fidelity to the factual input OUTSIDE the dilated protected region."""
    import numpy

    outside = ~protected_mask
    weight = space.weight_map(outside)
    value, total = _mass_weighted(space.distance_map(factual, output), weight)
    if value is None:
        return {"preservation": None, "reason": "no_outside_region"}
    return {"preservation": max(0.0, 1.0 - value), "mask_weight": total, "reason": None}


def dilate(mask, radius):
    """Square dilation, per frame."""
    import numpy

    if radius <= 0:
        return mask
    out = mask.copy()
    for shift in range(1, radius + 1):
        out[:, shift:, :] |= mask[:, :-shift, :]
        out[:, :-shift, :] |= mask[:, shift:, :]
        out[:, :, shift:] |= mask[:, :, :-shift]
        out[:, :, :-shift] |= mask[:, :, shift:]
    return out

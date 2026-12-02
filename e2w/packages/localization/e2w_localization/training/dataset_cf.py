"""Dual-fork counterfactual video dataset for E2WSa2VAModel (Stage I)."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from projects.sa2va.datasets.base import Sa2VABaseDataset

from ..model.tokens import EDIT, SEG_DIR, SEG_IND


class Sa2VACounterfactualDataset(Sa2VABaseDataset):
    def __init__(self, cf_jsonl, image_folder, *, sampled_frames: int = 5,
                 edit_slots: int = 8, seg_question: str = "Remove {ref}.",
                 name: str = "CF", **base_kwargs):
        super().__init__(name=name, **base_kwargs)
        self.image_folder = image_folder
        self.sampled_frames = int(sampled_frames)
        self.edit_slots = int(edit_slots)
        self.seg_question = seg_question
        self.items = [json.loads(l) for l in open(cf_jsonl) if l.strip()]
        if not self.items:
            raise ValueError(f"no CF clips in {cf_jsonl}")

    def real_len(self):
        return len(self.items)

    def _answer(self, cot: str) -> str:
        prefix = (cot.strip() + " ") if cot.strip() else ""
        return f"{prefix}{SEG_DIR}{SEG_IND} " + (EDIT * self.edit_slots)

    def _sample_frame_indices(self, n: int) -> list[int]:
        k = min(self.sampled_frames, n)
        if n <= k:
            return list(range(n))
        idx = np.random.choice(n, k, replace=False)
        return sorted(int(i) for i in idx)

    def prepare_data(self, index):
        item = self.items[index % self.real_len()]
        frame_dir = os.path.join(self.image_folder, item["frames_dir"])
        frame_names = sorted(f for f in os.listdir(frame_dir) if f.endswith(".jpg"))
        Mo = np.load(os.path.join(self.image_folder, item["direct_mask_npy"]), allow_pickle=False)
        Ma = np.load(os.path.join(self.image_folder, item["indirect_mask_npy"]), allow_pickle=False)
        n = min(len(frame_names), Mo.shape[0], Ma.shape[0])
        if n == 0:
            return None
        sel = self._sample_frame_indices(n)

        try:
            images = []
            for i in sel:
                img = self._read_image(os.path.join(frame_dir, frame_names[i]))
                if img is None:
                    return None
                images.append(img)
            image_data = self._process_multiple_images(images)

            image_token_str = self._create_token_string(image_data["num_image_tokens"], len(images))
            question = item.get("instruction") or self.seg_question.format(ref=item["target_ref"])
            conversations = [
                {"from": "human", "value": "<image>\n" + question},
                {"from": "gpt", "value": self._answer(item.get("cot", ""))},
            ]
            conversations = self._process_conversations_for_encoding(
                conversations, image_token_str, is_video=True)
            if self.arch_type == "qwen" and "num_frame_tokens" in image_data:
                conversations = self._expand_video_tokens(
                    conversations, image_data["num_frame_tokens"], image_data["num_image_tokens"])
            token_dict = self.get_inputid_labels(conversations)
        except Exception as e:  # refetch on any processing failure
            print(f"[CF dataset] error on {item['sample_id']}: {e}", flush=True)
            return None

        # object-major (num_objs=1) -> (num_frames, H, W) uint8, one stack per layer
        masks_dir = torch.from_numpy(Mo[sel].astype(np.uint8))
        masks_ind = torch.from_numpy(Ma[sel].astype(np.uint8))

        out = {"type": "video", "masks_dir": masks_dir, "masks_ind": masks_ind}
        out.update(image_data)
        out.update(token_dict)
        return out


def e2w_cf_collate_fn(instances):
    """Wrap the vendored collate and add the two CF mask layers as per-sample lists."""
    from projects.sa2va.datasets import sa2va_collect_fn

    batched = sa2va_collect_fn(instances)
    data = batched["data"]
    data["masks_dir"] = [inst["masks_dir"] for inst in instances]
    data["masks_ind"] = [inst["masks_ind"] for inst in instances]
    return batched

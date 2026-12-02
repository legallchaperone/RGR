"""Trained dual-fork inference for E2WSa2VAModel."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .tokens import EDIT, SEG_DIR, SEG_IND


class TrainedDualForkPredictor:
    def __init__(self, cfg_path: str, checkpoint: str, device: str = "cuda:0",
                 dtype=torch.bfloat16):
        from mmengine.config import Config
        from xtuner.model.utils import guess_load_checkpoint
        from xtuner.registry import BUILDER

        cfg = Config.fromfile(cfg_path)
        self.model = BUILDER.build(cfg.model)
        if checkpoint:
            state = guess_load_checkpoint(checkpoint)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            bad = [k for k in missing if k.startswith(("fcs_", "decoder_", "edit_hidden_fcs"))]
            if bad:
                raise RuntimeError(f"finetuned checkpoint lacks fork weights: {bad[:6]}")
        self.model = self.model.to(device=device, dtype=dtype).eval()
        self.device, self.dtype = device, dtype
        self.edit_slots = int(cfg.edit_slots)
        self.mllm_frames = int(cfg.sampled_frames)
        # the xtuner-side processor lacks the chat template; keep the model's tokenizer
        from transformers import Qwen2_5_VLProcessor
        self.processor = Qwen2_5_VLProcessor.from_pretrained(cfg.path, trust_remote_code=True)
        self.processor.tokenizer = self.model.mllm.tokenizer
        self._resize = None

    def _mm_inputs(self, frames, question: str, forced_answer: str | None):
        from qwen_vl_utils import process_vision_info

        content = [{"type": "image", "image": f} for f in frames[: self.mllm_frames]]
        content.append({"type": "text", "text": question})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        if forced_answer is not None:
            text = text + forced_answer
        image_inputs, video_inputs = process_vision_info(messages)
        mm = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                            padding=True, return_tensors="pt",
                            min_pixels=512 * 28 * 28, max_pixels=2048 * 28 * 28)
        return mm.to(self.device)

    def _g_pixel_values(self, frames):
        if self._resize is None:
            from projects.sa2va.models import DirectResize
            self._resize = DirectResize(target_length=1024)
        g = [torch.from_numpy(self._resize.apply_image(np.array(f))).permute(2, 0, 1).contiguous()
             for f in frames]
        enc = self.model.grounding_encoder
        return torch.stack([enc.preprocess_image(p) for p in g]).to(self.device, self.dtype)

    def _hidden_from_generate(self, mm):
        out = self.model.mllm.model.generate(
            **mm, max_new_tokens=2048, do_sample=False,
            output_hidden_states=True, return_dict_in_generate=True)
        last = torch.cat([step[-1][0] for step in out.hidden_states], dim=0)
        gen_ids = out.sequences[0][:-1]  # hidden[t] predicts sequences[t+1]
        n_out = len(last)
        return last, gen_ids[-n_out:] if n_out else gen_ids[0:0], out.sequences[0]

    def _hidden_from_forward(self, mm):
        with torch.no_grad():
            out = self.model.mllm.model(**mm, output_hidden_states=True)
        return out.hidden_states[-1][0], mm["input_ids"][0], mm["input_ids"][0]

    def _decode(self, hidden_at_token, fcs, decoder, g_pixel_values, out_size):
        emb = fcs(hidden_at_token.unsqueeze(0))          # (1, D_out)
        num_frames = g_pixel_values.shape[0]
        language_embeddings = emb.repeat(num_frames, 1)[:, None]  # (T,1,D) obj-major
        sam_states = self.model.grounding_encoder.get_sam2_embeddings(
            g_pixel_values, expand_size=1)
        pred = self.model._inject_with_decoder(
            sam_states, language_embeddings, (num_frames, 1), decoder)  # (T,1,h,w)
        pred = pred.flatten(0, 1).unsqueeze(1).float()   # (T,1,h,w) logits
        h, w = out_size
        pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        return pred.sigmoid()

    @torch.no_grad()
    def predict(self, frames, question: str, *, forced_cot: str | None = None,
                mode: str = "generate", threshold: float = 0.5):
        """frames: list of PIL images; returns dict with soft+binary dual masks."""
        assert mode in ("generate", "forced"), mode
        w, h = frames[0].size
        if mode == "forced":
            cot = (forced_cot.strip() + " ") if (forced_cot or "").strip() else ""
            answer = f"{cot}{SEG_DIR}{SEG_IND} " + (EDIT * self.edit_slots)
            mm = self._mm_inputs(frames, question, answer)
            hidden, ids, full_ids = self._hidden_from_forward(mm)
        else:
            mm = self._mm_inputs(frames, question, None)
            hidden, ids, full_ids = self._hidden_from_generate(mm)

        text = self.processor.tokenizer.decode(full_ids, skip_special_tokens=False)
        g = self._g_pixel_values(frames)
        result = {"prediction": text, "soft": {}, "masks": {},
                  "missing_tokens": [], "edit_tokens": None}
        for name, idx, fcs, dec in (
                ("direct", self.model.seg_dir_idx, self.model.fcs_dir, self.model.decoder_dir),
                ("indirect", self.model.seg_ind_idx, self.model.fcs_ind, self.model.decoder_ind)):
            pos = (ids == idx).nonzero(as_tuple=True)[0]
            if len(pos) == 0:
                result["missing_tokens"].append(name)
                result["soft"][name] = torch.zeros(len(frames), h, w)
                result["masks"][name] = np.zeros((len(frames), h, w), dtype=bool)
                continue
            soft = self._decode(hidden[pos[0]], fcs, dec, g, (h, w)).cpu()
            result["soft"][name] = soft
            result["masks"][name] = (soft > threshold).numpy()

        epos = (ids == self.model.edit_token_idx).nonzero(as_tuple=True)[0]
        if len(epos):
            result["edit_tokens"] = self.model.edit_hidden_fcs(hidden[epos]).float().cpu().numpy()
        return result

"""E2WSa2VAModel: the dual-fork RGR reasoner over vendored Sa2VA."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from projects.sa2va.models.sa2va import Sa2VAModel

from .tokens import (SEG_DIR, SEG_IND, EDIT, E2W_SPECIAL_TOKENS,
                     SA2VA_SPECIAL_TOKENS, single_token_id)

# attn2's cross_attention_dim on the generation side must match this.
EDIT_COND_DIM = 4096


class E2WSa2VAModel(Sa2VAModel):
    def __init__(self, *args,
                 edit_token_slots: int = 8,
                 edit_cond_dim: int = EDIT_COND_DIM,
                 decoder_dir_frozen: bool = True,
                 indirect_loss_weight: float = 0.5,
                 guard_empty_indirect_dice: bool = True,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.edit_token_slots = int(edit_token_slots)
        self.indirect_loss_weight = float(indirect_loss_weight)
        self.guard_empty_indirect_dice = bool(guard_empty_indirect_dice)

        self.fcs_dir = copy.deepcopy(self.text_hidden_fcs)
        self.fcs_ind = copy.deepcopy(self.text_hidden_fcs)
        self.text_hidden_fcs.requires_grad_(False)

        base_decoder = self.grounding_encoder.sam2_model.sam_mask_decoder
        self.decoder_dir = copy.deepcopy(base_decoder)
        self.decoder_ind = copy.deepcopy(base_decoder)
        self.decoder_dir.requires_grad_(not decoder_dir_frozen)
        self.fcs_dir.requires_grad_(not decoder_dir_frozen)
        self.decoder_ind.requires_grad_(True)

        in_dim = self.mllm.get_embedding_size()
        self.edit_hidden_fcs = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.ReLU(inplace=True),
            nn.Linear(in_dim, edit_cond_dim),
        )
        nn.init.zeros_(self.edit_hidden_fcs[-1].weight)
        nn.init.zeros_(self.edit_hidden_fcs[-1].bias)

    def _add_special_tokens(self, tokenizer, special_tokens):
        # Registration order = id assignment order: Sa2VA's own five MUST come
        # first, the E2W three after.
        sa2va_first = [t for t in SA2VA_SPECIAL_TOKENS if t in special_tokens]
        e2w_last = [t for t in special_tokens if t not in SA2VA_SPECIAL_TOKENS]
        unknown = [t for t in e2w_last if t not in E2W_SPECIAL_TOKENS]
        if unknown:
            raise ValueError(f"unexpected special tokens {unknown}; canonical "
                             "order lives in model/tokens.py")
        self.mllm.add_special_tokens(tokenizer, sa2va_first + e2w_last)
        self.seg_token_idx = (single_token_id(tokenizer, "[SEG]")
                              if "[SEG]" in special_tokens else -1)
        self.seg_dir_idx = single_token_id(tokenizer, SEG_DIR)
        self.seg_ind_idx = single_token_id(tokenizer, SEG_IND)
        self.edit_token_idx = single_token_id(tokenizer, EDIT)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # Pad the incoming rows IN PLACE (the base __init__ re-reads this dict).
        own = dict(self.named_parameters())
        for key, incoming in list(state_dict.items()):
            if not (key.endswith("embed_tokens.weight") or key.endswith("lm_head.weight")):
                continue
            cur = own.get(key)
            if (cur is None or incoming.ndim != 2 or cur.ndim != 2
                    or incoming.shape[1] != cur.shape[1]
                    or incoming.shape[0] >= cur.shape[0]):
                continue
            n_missing = cur.shape[0] - incoming.shape[0]
            pad = incoming.float().mean(0, keepdim=True).to(incoming.dtype).repeat(n_missing, 1)
            state_dict[key] = torch.cat([incoming, pad], dim=0)
        return super().load_state_dict(state_dict, strict, assign)

    def state_dict(self, *args, **kwargs):
        prefix = kwargs.get("prefix", "")
        sd = super().state_dict(*args, **kwargs)
        for name, module in (("fcs_dir", self.fcs_dir), ("fcs_ind", self.fcs_ind),
                             ("edit_hidden_fcs", self.edit_hidden_fcs),
                             ("decoder_dir", self.decoder_dir),
                             ("decoder_ind", self.decoder_ind)):
            sd.update(module.state_dict(prefix=prefix + name + "."))
        # get_peft_model_state_dict DROPS the PEFT trainable-tokens deltas.
        for name, param in self.named_parameters():
            key = prefix + name
            if "trainable_tokens" in name and key not in sd:
                sd[key] = param.detach()
        return sd

    def forward(self, data, data_samples=None, mode="loss"):
        g_pixel_values = data.pop("g_pixel_values", None)
        masks_dir = data.pop("masks_dir", None)
        masks_ind = data.pop("masks_ind", None)
        frames_per_batch = data.pop("frames_per_batch", None)
        input_ids = data["input_ids"]

        output = self.mllm(data, data_samples, mode)
        hidden_last = output.hidden_states[-1]  # (B, L, D)

        seg_valid = masks_dir is not None
        if not seg_valid:
            return {"loss_mask_dir": hidden_last.sum() * 0.0,
                    "loss_dice_dir": hidden_last.sum() * 0.0,
                    "loss_mask_ind": hidden_last.sum() * 0.0,
                    "loss_dice_ind": hidden_last.sum() * 0.0,
                    "llm_loss": output.loss}

        g_pixel_values = torch.stack([
            self.grounding_encoder.preprocess_image(p) for p in g_pixel_values])

        loss_mask_dir, loss_dice_dir = self._layer_loss(
            hidden_last, input_ids, self.seg_dir_idx, self.fcs_dir,
            self.decoder_dir, masks_dir, g_pixel_values, frames_per_batch,
            guard_empty_dice=False)
        loss_mask_ind, loss_dice_ind = self._layer_loss(
            hidden_last, input_ids, self.seg_ind_idx, self.fcs_ind,
            self.decoder_ind, masks_ind, g_pixel_values, frames_per_batch,
            guard_empty_dice=self.guard_empty_indirect_dice)

        # Keep edit_hidden_fcs in the graph (0-coeff) for DDP.
        edit_mask = input_ids == self.edit_token_idx
        edit_tokens = self.edit_hidden_fcs(hidden_last)[edit_mask]  # (num_edit, edit_cond_dim)
        edit_placeholder = edit_tokens.sum() * 0.0

        w = self.indirect_loss_weight
        return {
            "loss_mask_dir": loss_mask_dir,
            "loss_dice_dir": loss_dice_dir,
            "loss_mask_ind": loss_mask_ind * w + edit_placeholder,
            "loss_dice_ind": loss_dice_ind * w,
            "llm_loss": output.loss,
        }

    def _layer_loss(self, hidden_last, input_ids, token_idx, fcs, decoder,
                    gt_masks, g_pixel_values, frames_per_batch, *, guard_empty_dice):
        """Mirror the stock Sa2VA seg branch for one fork."""
        hidden = fcs(hidden_last)                      # (B, L, out_dim)
        token_mask = input_ids == token_idx
        _zero = hidden.mean() * 0.0
        pred_embeddings = hidden[token_mask] + _zero

        counts = token_mask.int().sum(-1)
        splits = torch.split(pred_embeddings, counts.tolist(), dim=0)
        emb_list = [x for x in splits if len(x) != 0]

        emb_video = self.generate_video_pred_embeddings(emb_list, frames_per_batch)
        gt_video = self.process_video_gt_masks(gt_masks, frames_per_batch)
        emb_video, gt_video = self.check_obj_number(emb_video, gt_video)

        num_objs = emb_video[0].shape[0]
        num_frames = len(emb_video)
        language_embeddings = torch.cat(emb_video, dim=0)[:, None]
        sam_states = self.grounding_encoder.get_sam2_embeddings(
            g_pixel_values, expand_size=num_objs)
        pred_masks = self._inject_with_decoder(
            sam_states, language_embeddings, (num_frames, num_objs), decoder)

        gt = [F.interpolate(m.unsqueeze(0), size=pred_masks[0].shape[-2:],
                            mode="nearest").squeeze(0) for m in gt_video]
        gt = torch.cat(gt, dim=0)
        pred_masks = pred_masks.flatten(0, 1)
        if len(pred_masks) != len(gt):
            n = min(len(pred_masks), len(gt))
            pred_masks, gt = pred_masks[:n], gt[:n]

        return self._mask_dice_loss(pred_masks, gt, guard_empty_dice=guard_empty_dice)

    def _inject_with_decoder(self, sam_states, language_embeddings, nf_nobj, decoder):
        """Run SAM2 mask decoding through a forked decoder (temporarily rebound)."""
        sam2 = self.grounding_encoder.sam2_model
        saved = sam2.sam_mask_decoder
        sam2.sam_mask_decoder = decoder
        try:
            return self.grounding_encoder.inject_language_embd(
                sam_states, language_embeddings, nf_nobj=nf_nobj)
        finally:
            sam2.sam_mask_decoder = saved

    def _mask_dice_loss(self, pred_masks, gt_masks, *, guard_empty_dice):
        if self.loss_sample_points:
            keep = (gt_masks.flatten(1).any(1) if guard_empty_dice
                    else torch.ones(len(gt_masks), dtype=torch.bool, device=gt_masks.device))
            if keep.any():
                sp, sg = self.sample_points(pred_masks[keep], gt_masks[keep])
                loss_dice = self.loss_dice(sp, sg, avg_factor=(keep.sum() + 1e-4))
            else:
                loss_dice = pred_masks.sum() * 0.0
            sp_all, sg_all = self.sample_points(pred_masks, gt_masks)
            loss_mask = self.loss_mask(
                sp_all.reshape(-1), sg_all.reshape(-1),
                avg_factor=(pred_masks.shape[0] * sp_all.shape[1] + 1e-4))
        else:
            loss_mask = self.loss_mask(pred_masks, gt_masks)
            if guard_empty_dice and not gt_masks.flatten(1).any(1).any():
                loss_dice = pred_masks.sum() * 0.0
            else:
                loss_dice = self.loss_dice(pred_masks, gt_masks)
        return loss_mask, loss_dice

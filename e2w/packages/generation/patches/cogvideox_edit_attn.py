"""Zero-init IP-Adapter cross-attn for edit tokens on CogVideoX."""
from __future__ import annotations


def build_edit_attn(query_dim: int, edit_cond_dim: int, heads: int, dim_head: int):
    """Decoupled cross-attn: Q from image hidden, K/V from edit tokens; zero-init output."""
    import torch
    from diffusers.models.attention import Attention

    attn2 = Attention(
        query_dim=query_dim,
        cross_attention_dim=edit_cond_dim,
        heads=heads,
        dim_head=dim_head,
        bias=False,
        out_bias=True,
    )
    # zero-init -> attn2(...) == 0 at init
    torch.nn.init.zeros_(attn2.to_out[0].weight)
    if attn2.to_out[0].bias is not None:
        torch.nn.init.zeros_(attn2.to_out[0].bias)
    return attn2


def patch_block_forward(block, attn2, norm, holder):
    """Wrap one block: h = h + attn2(norm(h), key/value = holder["edit_tokens"])."""
    block.edit_attn2 = attn2
    block.edit_norm = norm
    original_forward = block.forward

    def wrapped_forward(hidden_states, encoder_hidden_states, *args, **kwargs):
        hidden_states, encoder_hidden_states = original_forward(
            hidden_states, encoder_hidden_states, *args, **kwargs)
        edit_tokens = holder.get("edit_tokens")
        if edit_tokens is not None:
            # attn2/norm are fp32; cast the residual back
            delta = block.edit_attn2(
                block.edit_norm(hidden_states.float()),
                encoder_hidden_states=edit_tokens.float())
            hidden_states = hidden_states + delta.to(hidden_states.dtype)
        return hidden_states, encoder_hidden_states

    block.forward = wrapped_forward
    return block


def patch_transformer(transformer, edit_cond_dim: int = 4096,
                      heads: int | None = None, dim_head: int | None = None):
    """Add a zero-init edit cross-attn to every block; returns (holder, new_params)."""
    import torch

    cfg = transformer.config
    heads = heads or cfg.num_attention_heads
    dim_head = dim_head or cfg.attention_head_dim
    query_dim = cfg.num_attention_heads * cfg.attention_head_dim
    holder = {"edit_tokens": None}
    new_params = []
    for block in transformer.transformer_blocks:
        attn2 = build_edit_attn(query_dim, edit_cond_dim, heads, dim_head)
        norm = torch.nn.LayerNorm(query_dim)
        patch_block_forward(block, attn2, norm, holder)
        new_params += list(attn2.parameters()) + list(norm.parameters())
    return holder, new_params

"""Continuous predicted-ADA prefix for the frozen XSum NCM generator."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ADASoftPrefix(nn.Module):
    def __init__(
        self,
        ada_dim: int = 1536,
        hidden_dim: int = 1536,
        prefix_tokens: int = 16,
        vq_dim: int = 384,
        prefix_len: int = 512,
    ) -> None:
        super().__init__()
        if not 0 < prefix_tokens <= prefix_len:
            raise ValueError("prefix_tokens must be in [1, prefix_len]")
        self.prefix_tokens = int(prefix_tokens)
        self.vq_dim = int(vq_dim)
        self.prefix_len = int(prefix_len)
        self.net = nn.Sequential(
            nn.LayerNorm(ada_dim),
            nn.Linear(ada_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, prefix_tokens * vq_dim),
        )
        self.null_tokens = nn.Parameter(torch.zeros(1, prefix_tokens, vq_dim))
        nn.init.normal_(self.null_tokens, std=0.02)

    def forward(
        self,
        ada: torch.Tensor,
        *,
        force_null: bool = False,
        dropout_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ada.ndim != 2 or ada.shape[-1] != self.net[0].normalized_shape[0]:
            raise ValueError(f"expected [B, 1536] ADA, got {tuple(ada.shape)}")
        normalized = F.normalize(ada.float(), dim=-1).to(ada.dtype)
        active = self.net(normalized).view(-1, self.prefix_tokens, self.vq_dim)
        null = self.null_tokens.expand(ada.shape[0], -1, -1).to(active.dtype)
        if force_null:
            active = null
        elif dropout_mask is not None:
            if dropout_mask.shape != (ada.shape[0],):
                raise ValueError("dropout_mask must have shape [B]")
            active = torch.where(dropout_mask[:, None, None], null, active)
        padding = active.new_zeros(
            ada.shape[0], self.prefix_len - self.prefix_tokens, self.vq_dim
        )
        full = torch.cat([active, padding], dim=1)
        pad_mask = torch.ones(
            ada.shape[0], self.prefix_len, dtype=torch.bool, device=ada.device
        )
        pad_mask[:, : self.prefix_tokens] = False
        return full, pad_mask


def teacher_forced_inputs(vqvae, token_ids: torch.Tensor, net) -> tuple[torch.Tensor, torch.Tensor]:
    """Return all-level NCM inputs and labels, including queried level zero."""
    with torch.no_grad():
        idx = vqvae.encode(token_ids)
        ncm_inputs = vqvae.vq.idx_to_ncm_input(idx)
        if net.query_level0:
            q0 = net.build_l0_query_input(token_ids.shape[0], ncm_inputs.dtype)
            ncm_inputs = torch.cat([q0, ncm_inputs], dim=1)
            labels = idx
        else:
            labels = idx[:, vqvae.vq.levels[0] :]
    return ncm_inputs, labels


def forward_with_soft_prefix(
    net,
    ncm_inputs: torch.Tensor,
    prefix_z: torch.Tensor,
    prefix_pad_mask: torch.Tensor,
) -> torch.Tensor:
    if prefix_z.shape[1] != net.prefix_len:
        raise ValueError("soft prefix length does not match NCM prefix_len")
    x_target = ncm_inputs
    if net.use_post_upsample_conv:
        x_target = net._apply_post_upsample_convs_multi(x_target)
    prefix_emb = net.transformer.wte(prefix_z)
    x = net.transformer.wte(x_target)
    if not net.use_rope:
        prefix_emb = prefix_emb + net.wpe(net.wp_prefix)
        x = x + net.wpe(net.wp_1L)
    if net.config.use_level_encoding:
        x = x + net.transformer.wle(net.lvl_1L)
    return net._run_stack(prefix_emb, x, prefix_pad_mask)


@torch.no_grad()
def generate_with_soft_prefix(
    net,
    prefix_z: torch.Tensor,
    prefix_pad_mask: torch.Tensor,
) -> torch.Tensor:
    """Greedy free generation from a soft prefix; target codes never enter."""
    if not net.query_level0:
        raise ValueError("initial BrainNCM path requires query_level0")
    if prefix_z.shape[:2] != prefix_pad_mask.shape:
        raise ValueError("prefix and pad-mask shapes disagree")
    if prefix_z.shape[1] != net.prefix_len:
        raise ValueError("soft prefix length does not match NCM prefix_len")
    net._cfg = None
    device = prefix_z.device
    batch = prefix_z.shape[0]
    vq = net.vqvae_local[0].vq
    prefix_emb = net.transformer.wte(prefix_z)
    if not net.use_rope:
        prefix_emb = prefix_emb + net.wpe(net.wp_prefix)

    if net.config.use_level_encoding:
        level_pos_embed = net.transformer.wle(net.lvl_1L)
    else:
        level_pos_embed = torch.zeros(
            1, net.L, net.config.n_embd, device=device, dtype=prefix_emb.dtype
        )
    if not net.use_rope:
        level_pos_embed = level_pos_embed + net.wpe(net.wp_1L)

    pad_bias = torch.zeros(batch, 1, 1, net.prefix_len, device=device)
    pad_bias[:, :, :, :] = torch.where(
        prefix_pad_mask[:, None, None, :],
        torch.tensor(float("-inf"), device=device),
        torch.tensor(0.0, device=device),
    )

    l0 = net.levels[0]
    q0 = net.build_l0_query_input(batch, prefix_emb.dtype)
    if net.use_post_upsample_conv:
        q0 = net._apply_post_upsample_conv_single(q0, 0)
    q = net.transformer.wte(q0)
    if not net.use_rope:
        q = q + net.wpe(net.wp_1L[:, :l0])
    if net.config.use_level_encoding:
        q = q + net.transformer.wle(net.lvl_1L[:, :l0])
    h = torch.cat([prefix_emb, q], dim=1)
    mask0 = torch.zeros(1, 1, net.prefix_len + l0, net.prefix_len + l0, device=device)
    mask0[:, :, : net.prefix_len, net.prefix_len :] = float("-inf")
    mask0 = mask0 + F.pad(pad_bias, (0, l0))
    rope0 = (net.rope_cos_gen_0, net.rope_sin_gen_0) if net.use_rope else None
    for block in net.transformer.blocks:
        h = block(h, attn_mask=mask0, rope_cos_sin=rope0)
    h = net.transformer.ln_f(h)
    idx_next = net.lm_heads[0](h[:, net.prefix_len :, :]).argmax(dim=-1)
    generated = [idx_next]

    z_hat = torch.zeros(batch, net.levels[-1], net.vqvae_local[0].embed_dim, device=device)
    level_accum = l0
    for level_idx in range(len(net.levels) - 1):
        z_q_level = vq.embeddings[level_idx](idx_next)
        z_hat, x = vq.get_next_autoregressive_input(level_idx, z_hat, z_q_level)
        if net.use_post_upsample_conv:
            x = net._apply_post_upsample_conv_single(x, level_idx + 1)
        current_len = net.levels[level_idx + 1]
        x = net.transformer.wte(x) + level_pos_embed[
            :, level_accum : level_accum + current_len, :
        ]
        head_idx = level_idx + 1
        logits = net._decode_level_logits(
            x, prefix_emb, level_idx, pad_bias, hidx=head_idx
        )
        idx_next = logits.argmax(dim=-1)
        generated.append(idx_next)
        level_accum += current_len
    return torch.cat(generated, dim=1)


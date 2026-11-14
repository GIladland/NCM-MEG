"""Classifier-free guidance decoding for the continuous soft-prefix interface."""

from __future__ import annotations

import torch

from .soft_prefix import generate_with_soft_prefix


def classifier_free_logits(
    conditional: torch.Tensor,
    unconditional: torch.Tensor,
    *,
    guidance_scale: float,
    level_index: int,
    number_of_levels: int,
) -> torch.Tensor:
    """Mirror NCM's level-annealed classifier-free guidance rule."""
    if conditional.shape != unconditional.shape:
        raise ValueError("conditional and unconditional logits must have equal shape")
    if guidance_scale < 0:
        raise ValueError("guidance scale must be nonnegative")
    if not 0 <= level_index < number_of_levels:
        raise ValueError("invalid guidance level")
    fraction = level_index / max(number_of_levels - 1, 1)
    strength = float(guidance_scale) * fraction
    return (1.0 + strength) * conditional - strength * unconditional


@torch.no_grad()
def generate_with_soft_prefix_cfg(
    net,
    conditional_prefix_z: torch.Tensor,
    conditional_prefix_pad_mask: torch.Tensor,
    unconditional_prefix_z: torch.Tensor,
    unconditional_prefix_pad_mask: torch.Tensor,
    *,
    guidance_scale: float,
) -> torch.Tensor:
    """Greedy generation with NCM-compatible CFG for continuous prefixes."""
    if guidance_scale == 0:
        return generate_with_soft_prefix(
            net, conditional_prefix_z, conditional_prefix_pad_mask
        )
    if not net.query_level0:
        raise ValueError("initial BrainNCM path requires query_level0")
    if conditional_prefix_z.shape != unconditional_prefix_z.shape:
        raise ValueError("conditional and unconditional prefixes must match")
    if conditional_prefix_pad_mask.shape != unconditional_prefix_pad_mask.shape:
        raise ValueError("conditional and unconditional masks must match")
    if conditional_prefix_z.shape[:2] != conditional_prefix_pad_mask.shape:
        raise ValueError("prefix and pad-mask shapes disagree")
    if conditional_prefix_z.shape[1] != net.prefix_len:
        raise ValueError("soft prefix length does not match NCM prefix_len")

    net._cfg = None
    device = conditional_prefix_z.device
    batch = conditional_prefix_z.shape[0]
    levels = len(net.levels)
    vq = net.vqvae_local[0].vq
    prefix_z = torch.cat([conditional_prefix_z, unconditional_prefix_z], dim=0)
    prefix_mask = torch.cat(
        [conditional_prefix_pad_mask, unconditional_prefix_pad_mask], dim=0
    )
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

    pad_bias = torch.zeros(2 * batch, 1, 1, net.prefix_len, device=device)
    pad_bias[:, :, :, :] = torch.where(
        prefix_mask[:, None, None, :],
        torch.tensor(float("-inf"), device=device),
        torch.tensor(0.0, device=device),
    )

    l0 = net.levels[0]
    q0 = net.build_l0_query_input(2 * batch, prefix_emb.dtype)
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
    mask0 = mask0 + torch.nn.functional.pad(pad_bias, (0, l0))
    rope0 = (net.rope_cos_gen_0, net.rope_sin_gen_0) if net.use_rope else None
    for block in net.transformer.blocks:
        h = block(h, attn_mask=mask0, rope_cos_sin=rope0)
    h = net.transformer.ln_f(h)
    logits = net.lm_heads[0](h[:, net.prefix_len :, :])
    guided = classifier_free_logits(
        logits[:batch], logits[batch:], guidance_scale=guidance_scale,
        level_index=0, number_of_levels=levels,
    )
    idx_next = guided.argmax(dim=-1)
    generated = [idx_next]

    z_hat = torch.zeros(batch, net.levels[-1], net.vqvae_local[0].embed_dim, device=device)
    level_accum = l0
    for level_index in range(levels - 1):
        z_q_level = vq.embeddings[level_index](idx_next)
        z_hat, x = vq.get_next_autoregressive_input(level_index, z_hat, z_q_level)
        if net.use_post_upsample_conv:
            x = net._apply_post_upsample_conv_single(x, level_index + 1)
        current_len = net.levels[level_index + 1]
        x = net.transformer.wte(x) + level_pos_embed[
            :, level_accum : level_accum + current_len, :
        ]
        x = torch.cat([x, x], dim=0)
        head_index = level_index + 1
        logits = net._decode_level_logits(
            x, prefix_emb, level_index, pad_bias, hidx=head_index
        )
        guided = classifier_free_logits(
            logits[:batch], logits[batch:], guidance_scale=guidance_scale,
            level_index=head_index, number_of_levels=levels,
        )
        idx_next = guided.argmax(dim=-1)
        generated.append(idx_next)
        level_accum += current_len
    return torch.cat(generated, dim=1)

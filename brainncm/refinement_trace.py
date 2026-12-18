"""Frozen, model-code-only cumulative reconstruction and lexical turnover."""
from collections import Counter

LEVELS = (4, 6, 10, 14, 20, 26, 32, 40, 48)


def cumulative_reconstructions(vq, generated_codes):
    """Snapshot each generated residual sum at the fixed final spatial length.

    Do not use idx_to_zhats' z_hats list: its entries alias an in-place sum.
    No text, teacher codes, target lengths or later-level padding enter here.
    """
    import torch
    if tuple(vq.levels) != LEVELS or generated_codes.ndim != 2:
        raise ValueError('Unexpected registered code schedule/shape')
    if generated_codes.shape[1] != sum(LEVELS) or generated_codes.dtype != torch.long:
        raise ValueError('All200 model-generated integer codes required')
    z = torch.zeros(len(generated_codes), LEVELS[-1], vq.embed_dim,
                    device=generated_codes.device)
    offset = 0
    snapshots = []
    with torch.inference_mode():
        for level, width in enumerate(LEVELS):
            ids = generated_codes[:, offset:offset + width]
            embedding = vq.embeddings[level]
            if bool(((ids < 0) | (ids >= embedding.num_embeddings)).any()):
                raise ValueError('Generated ID outside its own level codebook')
            z, _ = vq.get_next_autoregressive_input(level, z, embedding(ids))
            if z.shape != (len(generated_codes), 48, vq.embed_dim) or not torch.isfinite(z).all():
                raise ValueError('Invalid cumulative reconstruction')
            snapshots.append(z.clone())
            offset += width
    return snapshots


def decode_refinements(tokenizer, generated_codes):
    """Decode all nine generated cumulative sums with unchanged EOS/PAD rules."""
    import torch
    outputs = []
    with torch.inference_mode():
        for z in cumulative_reconstructions(tokenizer.vqvae.vq, generated_codes):
            ids = tokenizer.vqvae.decoder(z).argmax(dim=-1).tolist()
            eos, pad = tokenizer.pre_tokenizer.eos_token_id, tokenizer.pre_tokenizer.pad_token_id
            texts = []
            for row in ids:
                if eos in row:
                    row = row[:row.index(eos)]
                texts.append(tokenizer.pre_tokenizer.decode(
                    [i for i in row if i not in (eos, pad)], skip_special_tokens=True))
            outputs.append(texts)
    return outputs


def correct_token_counters(outputs, references):
    from .strict_content_words import strict_content_tokens
    if len(outputs) != len(references):
        raise ValueError('Scorer row alignment changed')
    return [Counter(strict_content_tokens(g)) & Counter(strict_content_tokens(t))
            for g, t in zip(outputs, references)]


def counter_totals(counters):
    words = sum(counters, Counter())
    return {'tokens': sum(words.values()), 'types': len(words),
            'rows': sum(bool(c) for c in counters), 'words': dict(sorted(words.items()))}


def lexical_turnover(level_outputs, references):
    """Scorer-only row/word multiset retention; never a generation selector."""
    if len(level_outputs) != 9 or any(len(v) != len(references) for v in level_outputs):
        raise ValueError('All nine complete aligned levels required')
    hits = [correct_token_counters(v, references) for v in level_outputs]
    transitions = []
    for k in range(1, 9):
        before, after = hits[k-1], hits[k]
        transitions.append({'from_level': k, 'to_level': k+1,
            'retained': counter_totals([a & b for a, b in zip(before, after)]),
            'lost': counter_totals([a - b for a, b in zip(before, after)]),
            'gained': counter_totals([b - a for a, b in zip(before, after)])})
    ever = [Counter() for _ in references]
    for counters in hits:
        ever = [a | b for a, b in zip(ever, counters)]
    rows = []
    for i in range(len(references)):
        rows.append({'row': i, 'correct_words_by_level': [dict(h[i]) for h in hits],
            'first_content_hit_level': next((k+1 for k in range(9) if hits[k][i]), None),
            'earlier_correct_words_missing_at_final': dict(ever[i] - hits[-1][i]),
            'final_correct_words': dict(hits[-1][i])})
    return {'transitions': transitions, 'correct_by_level': [counter_totals(h) for h in hits],
        'ever_correct_diagnostic_only': counter_totals(ever),
        'ever_correct_missing_at_final': counter_totals([a-b for a,b in zip(ever,hits[-1])]),
        'rows': rows,
        'interpretation': 'Earlier/ever hits are descriptive availability, not deployable output, a selected best level, or causal proof of information loss.'}

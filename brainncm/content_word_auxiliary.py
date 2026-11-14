"""Training-only strict lexical supervision; never a generation interface."""
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from .strict_content_words import strict_content_tokens

def build_vocabulary(training_sentences, minimum_document_frequency=2):
    counts = Counter(word for text in training_sentences for word in set(strict_content_tokens(text)))
    return sorted(word for word, count in counts.items() if count >= minimum_document_frequency)

def word_targets(training_sentences, vocabulary):
    lookup = {word: i for i, word in enumerate(vocabulary)}
    if len(lookup) != len(vocabulary) or not vocabulary:
        raise ValueError('empty or duplicate vocabulary')
    labels = torch.zeros(len(training_sentences), len(vocabulary))
    for row, text in enumerate(training_sentences):
        for word in set(strict_content_tokens(text)):
            if word in lookup: labels[row, lookup[word]] = 1
    return labels

class ContentWordHead(nn.Module):
    def __init__(self, vocabulary_size, seed=10082, width=384):
        super().__init__()
        generator = torch.Generator(device='cpu').manual_seed(seed)
        self.weight = nn.Parameter(torch.empty(vocabulary_size, width).normal_(0, .02, generator=generator))
        self.bias = nn.Parameter(torch.zeros(vocabulary_size))

    def forward(self, meg_prefix):
        # Only the existing active prefix tokens, before any code/text decoder.
        return F.linear(meg_prefix[:, :16].mean(dim=1), self.weight, self.bias)

def balanced_presence_loss(logits, targets, keep):
    """Equal positive/negative mass per eligible non-dropped training row."""
    if logits.shape != targets.shape or keep.shape != logits.shape[:1]:
        raise ValueError('lexical label shape mismatch')
    positives = targets.sum(dim=1)
    negatives = (1 - targets).sum(dim=1)
    eligible = keep.bool() & (positives > 0) & (negatives > 0)
    if not eligible.any(): return logits.sum() * 0
    positive = (F.softplus(-logits) * targets).sum(dim=1) / positives.clamp_min(1)
    negative = (F.softplus(logits) * (1 - targets)).sum(dim=1) / negatives.clamp_min(1)
    return (.5 * (positive + negative))[eligible].mean()

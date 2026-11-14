import torch
from brainncm.content_word_auxiliary import (
    ContentWordHead, balanced_presence_loss, build_vocabulary, word_targets)

def test_vocabulary_uses_strict_document_frequency_and_training_text_only():
    train = ['The letter letter was red', 'The letter was sealed', 'A rare unicorn']
    vocabulary = build_vocabulary(train)
    assert vocabulary == ['letter']
    assert word_targets(train, vocabulary).tolist() == [[1.], [1.], [0.]]

def test_head_does_not_consume_global_rng_and_gradients_reach_meg_prefix():
    torch.manual_seed(82)
    before = torch.get_rng_state().clone()
    head = ContentWordHead(3)
    assert torch.equal(before, torch.get_rng_state())
    prefix = torch.randn(2, 512, 384, requires_grad=True)
    targets = torch.tensor([[1.,0.,0.], [0.,1.,0.]])
    loss = balanced_presence_loss(head(prefix), targets, torch.tensor([True, True]))
    loss.backward()
    assert torch.isfinite(loss) and head.weight.grad.norm() > 0
    assert prefix.grad[:, :16].norm() > 0
    assert prefix.grad[:, 16:].count_nonzero() == 0

def test_dropout_and_no_positive_rows_do_not_train_dataset_prior():
    logits = torch.randn(3, 4, requires_grad=True)
    targets = torch.tensor([[1.,0.,0.,0.], [0.,1.,0.,0.], [0.,0.,0.,0.]])
    loss = balanced_presence_loss(logits, targets, torch.tensor([True, False, True]))
    loss.backward()
    assert logits.grad[0].norm() > 0
    assert logits.grad[1:].count_nonzero() == 0

def test_balanced_loss_is_not_diluted_by_negative_vocabulary_size():
    for size in (2, 100):
        logits = torch.zeros(1, size)
        labels = torch.zeros_like(logits); labels[0,0] = 1
        loss = balanced_presence_loss(logits, labels, torch.tensor([True]))
        assert torch.allclose(loss, torch.log(torch.tensor(2.)))

def test_empty_eligible_batch_has_finite_zero_loss():
    logits = torch.randn(2, 3, requires_grad=True)
    loss = balanced_presence_loss(logits, torch.zeros_like(logits), torch.tensor([False, True]))
    loss.backward()
    assert loss.item() == 0 and torch.isfinite(logits.grad).all()

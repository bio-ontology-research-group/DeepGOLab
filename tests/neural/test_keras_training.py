"""Checks against the update and initialisation equations of TensorFlow 1.12."""
import math

import numpy as np
import pytest
import torch
from deepgolab.nn.data import EpochBatches
from deepgolab.nn.encoders import DeepGOCNN
from deepgolab.nn.trainer import TrainerConfig, make_optimizer


def test_keras_adam_matches_uncorrected_denominator():
    p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    cfg = TrainerConfig(optimizer="keras_adam", lr=3e-4, eps=1e-7)
    opt = make_optimizer([p], cfg)
    expected = 1.0
    m = v = 0.0
    for t, g in enumerate([1e-7, -2e-7, 2e-5, 0.0, 4e-8], 1):
        p.grad = torch.full_like(p, g)
        opt.step()
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        lr = cfg.lr * math.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        expected -= lr * m / (math.sqrt(v) + cfg.eps)
        assert p.item() == pytest.approx(expected, abs=1e-12)
        assert opt.param_groups[0]["eps"] == cfg.eps


def test_keras_glorot_truncation():
    torch.manual_seed(27)
    conv = DeepGOCNN((21, 32), max_kernel=9, init="keras_glorot_normal").convs[0]
    std = math.sqrt(2 / (8 * (21 + 512)))
    assert conv.weight.std().item() == pytest.approx(std, rel=0.02)
    assert conv.weight.abs().max().item() <= 2 * std / 0.87962566
    assert torch.count_nonzero(conv.bias) == 0


def test_fixed_batches_include_short_final_batch():
    assert TrainerConfig().shuffle
    cfg = TrainerConfig(shuffle=False)
    batches = EpochBatches(7, 3, cfg.shuffle, 0)
    for epoch in (0, 1, 5):
        batches.set_epoch(epoch)
        assert [len(b) for b in batches] == [3, 3, 1]
        np.testing.assert_array_equal(np.concatenate(list(batches)), np.arange(7))

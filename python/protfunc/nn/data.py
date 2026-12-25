"""Batches for training: features come from a view, dense label batches are cut from the sparse matrix."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


def dense_rows(m: sp.csr_matrix, idx: np.ndarray) -> np.ndarray:
    """Dense float32 [len(idx), n_terms] from selected CSR rows."""
    return np.asarray(m[idx].todense(), dtype=np.float32)


class BatchDataset(Dataset):
    """Item = an index array (one batch). ``view.get(ids)`` gives the features of the batch."""

    def __init__(self, view, ids: Sequence[str], labels: sp.csr_matrix | None):
        self.view, self.ids, self.labels = view, np.asarray(ids, dtype=object), labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        x = torch.from_numpy(np.ascontiguousarray(self.view.get(self.ids[idx].tolist())))
        if self.labels is None:
            return x
        return x, torch.from_numpy(dense_rows(self.labels, idx))


class EpochBatches(Sampler):
    """Yields index arrays; shuffles with a RandomState seeded by (seed, epoch) -> deterministic."""

    def __init__(self, n: int, batch_size: int, shuffle: bool, seed: int = 0):
        self.n, self.batch_size, self.shuffle, self.seed, self.epoch = n, batch_size, shuffle, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = np.arange(self.n)
        if self.shuffle:
            order = np.random.RandomState([self.seed, self.epoch]).permutation(self.n)
        for lo in range(0, self.n, self.batch_size):
            yield order[lo:lo + self.batch_size]


def make_loader(view, ids, labels, batch_size: int, shuffle: bool, seed: int = 0, num_workers: int = 0,
                pin_memory: bool = False) -> tuple[DataLoader, EpochBatches]:
    ds = BatchDataset(view, ids, labels)
    sampler = EpochBatches(len(ds), batch_size, shuffle, seed)
    dl = DataLoader(ds, batch_size=None, sampler=sampler, num_workers=num_workers, pin_memory=pin_memory,
                    persistent_workers=False)
    return dl, sampler

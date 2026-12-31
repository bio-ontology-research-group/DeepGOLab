"""Opt-in CUDA graph implementation for fixed-feature, flat BCE classifiers."""

import numpy as np
import torch


def stage(loader, device):
    ds = loader.dataset
    ids = np.arange(len(ds))
    q, z = ds[ids[:1]]
    x = torch.empty((len(ds), *q.shape[1:]), device=device, dtype=torch.float32)
    y = torch.empty((len(ds), *z.shape[1:]), device=device, dtype=z.dtype)
    for first in range(0, len(ds), 2048):
        u, v = ds[ids[first : first + 2048]]
        x[first : first + len(u)].copy_(u)
        y[first : first + len(v)].copy_(v)
    return x, y


class DenseGraph:
    """Keep rows on device, using the original sampler and its last partial batch."""

    def __init__(self, net, loss_fn, opt, train, valid, device, batch_size):
        self.device, self.batch_size = device, batch_size
        self.net, self.loss_fn, self.opt = net, loss_fn, opt
        self.x, self.y = stage(train, device)
        if valid is not None:
            self.vx, self.vy = stage(valid, device)
        self.static = torch.empty(batch_size, dtype=torch.long, device=device)
        self.graph = None

    def step(self, ids):
        self.opt.zero_grad(set_to_none=True)
        loss = self.loss_fn(self.net(self.x.index_select(0, ids)).float(), self.y.index_select(0, ids))
        loss.backward()
        self.opt.step()
        return loss.detach()

    def epoch(self, sampler):
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        indices = torch.as_tensor(np.concatenate(list(sampler)), device=self.device)
        for batch, ids in enumerate(indices.split(self.batch_size)):
            if len(ids) != self.batch_size or (self.graph is None and batch < 5):
                loss = self.step(ids)
            else:
                self.static.copy_(ids)
                if self.graph is None:
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                        self.recorded = self.step(self.static)
                self.graph.replay()
                loss = self.recorded
            total.add_(loss, alpha=len(ids))
        return total.item() / len(indices)

    @torch.no_grad()
    def validation(self):
        self.net.eval()
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        for x, y in zip(self.vx.split(self.batch_size), self.vy.split(self.batch_size), strict=True):
            total.add_(self.loss_fn(self.net(x).float(), y), alpha=len(y))
        return total.item() / len(self.vy)

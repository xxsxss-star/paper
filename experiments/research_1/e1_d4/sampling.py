"""Epoch schedules. Only training labels and packet counts enter this module."""
import numpy as np
import torch

from ..e1_d2.diagnostics import BOT, NORMAL

ARMS = ("S0", "S1", "S2", "S3")


class Schedule:
    def __init__(self, y, short, batch, seed):
        self.batch = batch
        self.seed = seed
        self.n = len(y)
        self.bot = y == BOT
        self.target = self.bot & short
        self.normal_ids = np.flatnonzero(y == NORMAL)
        self.bot_ids = np.flatnonzero(self.bot)
        self.short_ids = np.flatnonzero(self.target)
        self.count = (self.n + batch - 1) // batch
        if self.n % batch == 1:
            self.count -= 1  # same singleton handling as E1
        self.extra = self.count - len(self.short_ids)
        if not len(self.short_ids) or not 0 < self.extra <= len(self.normal_ids):
            raise ValueError("Expected 0 < short Bot count < batch count with enough Normal rows")
        self.generator = torch.Generator().manual_seed(seed)

    def order(self, arm, epoch):
        if arm not in ARMS:
            raise ValueError(arm)
        if arm == "S0":
            # Call once per epoch, in sequence, to reconstruct E1's CPU shuffle.
            return torch.randperm(self.n, generator=self.generator).numpy()
        rng = np.random.default_rng([self.seed, epoch])
        removed = rng.choice(self.normal_ids, self.extra, replace=False)
        keep = np.ones(self.n, dtype=bool)
        keep[removed] = False
        # Distribute repeats as evenly as possible over eligible rows. Each full
        # cycle visits every eligible row once. Only the final cycle is partial.
        pool = self.bot_ids if arm == "S1" else self.short_ids
        # Keep the base permutation and replacement positions identical for
        # S1 and S2 even though their oversampling pools differ in size.
        pool_rng = np.random.default_rng([self.seed, epoch, 1])
        repeat = np.resize(pool_rng.permutation(pool), self.extra)
        ids = np.concatenate((np.flatnonzero(keep), repeat))
        rng.shuffle(ids)
        if arm == "S3":
            # Only swap surplus targets into empty batches. Other rows keep
            # their exact S2 positions, including the partially filled batch.
            starts = np.arange(self.count) * self.batch
            ends = np.r_[starts[1:], self.n]
            positions = rng.permutation(np.flatnonzero(self.target[ids]))
            batches = np.minimum(positions // self.batch, self.count-1)
            occupied, first = np.unique(batches, return_index=True)
            empty = np.ones(self.count, dtype=bool)
            empty[occupied] = False
            slots = rng.integers(starts[empty], ends[empty])
            surplus = np.delete(positions, first)
            ids[slots], ids[surplus] = ids[surplus], ids[slots]
        return ids

    def audit(self, ids):
        counts = np.add.reduceat(self.target[ids].astype(np.int32),
                                 np.arange(self.count) * self.batch)
        return dict(draws=len(ids), batches=self.count, bot_draws=int(self.bot[ids].sum()),
                    short_bot_draws=int(counts.sum()), empty_batches=int((counts == 0).sum()),
                    max_short_per_batch=int(counts.max()))

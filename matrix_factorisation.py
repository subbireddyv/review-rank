"""Learn a vector for every user and product from who liked what (implicit ALS)."""

import numpy as np
import torch

# Numbers in the matrices solved at once. This many take about 160 MB.
SOLVER_VALUES = 40_000_000


class MatrixFactorisation:
    """Alternating least squares.

    A liked product should score 1. All other products should score 0, but count much less,
    because not reviewing a product does not mean disliking it.
    """

    def __init__(self, size=64, unseen_weight=0.01, regularisation=0.02, rounds=8, seed=42,
                 device="cpu"):
        self.size, self.unseen_weight, self.rounds = size, unseen_weight, rounds
        self.regularisation, self.seed, self.device = regularisation, seed, device

    def fit(self, users, products, n_users, n_products):
        """`users` and `products` are equally long index arrays, one entry per liked product."""
        rng = torch.Generator().manual_seed(self.seed)
        self.user_vectors = torch.zeros(n_users, self.size, device=self.device)
        start = torch.randn(n_products, self.size, generator=rng) / self.size**0.5
        self.product_vectors = start.to(self.device)
        # Every row needs a square matrix, so larger vectors allow fewer rows at once.
        most_rows = SOLVER_VALUES // self.size**2
        by_user = _group(users, products, n_users, most_rows)
        by_product = _group(products, users, n_products, most_rows)
        for _ in range(self.rounds):
            self._solve(by_user, self.user_vectors, self.product_vectors)
            self._solve(by_product, self.product_vectors, self.user_vectors)
        return self

    def _solve(self, groups, target, fixed):
        """Best vectors for one side while the other side stays fixed."""
        everything = self.unseen_weight * fixed.T @ fixed
        identity = torch.eye(self.size, device=self.device)
        for group in groups:
            rows, neighbours, mask = (part.to(self.device) for part in group)
            vectors = fixed[neighbours] * mask.unsqueeze(-1)
            strength = self.regularisation * (mask.sum(dim=1) + self.unseen_weight * len(fixed))
            left = vectors.transpose(1, 2) @ vectors + everything + strength[:, None, None] * identity
            target[rows] = torch.linalg.solve(left, vectors.sum(dim=1))

    def scores(self, users):
        return self.user_vectors[users] @ self.product_vectors.T


def _group(owners, neighbours, n_owners, most_rows, cells=200_000):
    """Batches of owners with a similar number of neighbours, padded to the same length."""
    order = np.argsort(owners, kind="stable")
    neighbours = np.asarray(neighbours)[order]
    counts = np.bincount(owners, minlength=n_owners)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    by_count = [o for o in np.argsort(counts, kind="stable") if counts[o] > 0]
    groups, position = [], 0
    while position < len(by_count):
        end = position + 1
        while (end < len(by_count) and end - position < most_rows
               and (end + 1 - position) * counts[by_count[end]] <= cells):
            end += 1
        rows = np.array(by_count[position:end])
        width = counts[rows].max()
        spots = starts[rows][:, None] + np.minimum(np.arange(width), counts[rows][:, None] - 1)
        mask = np.arange(width) < counts[rows][:, None]
        groups.append((torch.tensor(rows), torch.tensor(neighbours[spots]), torch.tensor(mask).float()))
        position = end
    return groups

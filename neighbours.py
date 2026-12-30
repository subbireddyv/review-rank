"""Recommend from similar products or similar users, without training a model."""

import numpy as np
import torch
from scipy import sparse


class NearestNeighbours:
    """Cosine similarity between products (`by="product"`) or users (`by="user"`).

    `shrink` lowers the similarity of pairs that share few likes. `rare_first` gives more weight to likes
    that say more: a user with few likes, or a product that few users like.
    """

    def __init__(self, by="product", neighbours=100, shrink=10, rare_first=False):
        self.by, self.neighbours, self.shrink, self.rare_first = by, neighbours, shrink, rare_first

    def fit(self, users, products, n_users, n_products):
        """`users` and `products` are equally long index arrays, one entry per liked product."""
        ones = np.ones(len(users), dtype=np.float32)
        self.likes = sparse.csr_matrix((ones, (users, products)), shape=(n_users, n_products))
        self.likes.data[:] = 1
        if self.by == "product":
            vectors = self._weigh(self.likes.T.tocsr())
            self.similar = self._closest(vectors, vectors)
        else:
            self.vectors = self._weigh(self.likes)
        return self

    def _weigh(self, rows):
        if not self.rare_first:
            return rows
        in_rows = np.maximum(np.bincount(rows.indices, minlength=rows.shape[1]), 1)
        return (rows @ sparse.diags(np.log(rows.shape[0] / in_rows).astype(np.float32))).tocsr()

    def _closest(self, some, everyone, batch=2000):
        """For each row of `some`, its most similar rows of `everyone`."""
        length = np.sqrt(np.asarray(everyone.multiply(everyone).sum(axis=1)).ravel())
        own_length = np.sqrt(np.asarray(some.multiply(some).sum(axis=1)).ravel())
        parts = []
        for start in range(0, some.shape[0], batch):
            block = (some[start : start + batch] @ everyone.T).tocsr()
            rows = np.repeat(np.arange(block.shape[0]), np.diff(block.indptr))
            block.data /= own_length[start + rows] * length[block.indices] + self.shrink
            parts.append(_keep_largest(block, self.neighbours))
        return sparse.vstack(parts).tocsr()

    def scores(self, users):
        if self.by == "product":
            result = self.likes[users] @ self.similar.T
        else:
            similar = self._closest(self.vectors[users], self.vectors)
            result = similar @ self.likes
        return torch.from_numpy(result.toarray())


def _keep_largest(block, count):
    """Set everything but the `count` largest values of each row to zero."""
    rows = np.repeat(np.arange(block.shape[0]), np.diff(block.indptr))
    order = np.lexsort((-block.data, rows))
    place = np.arange(len(order)) - block.indptr[:-1][rows]
    keep = order[place < count]
    return sparse.csr_matrix((block.data[keep], (rows[keep], block.indices[keep])), shape=block.shape)

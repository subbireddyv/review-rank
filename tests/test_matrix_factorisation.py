import numpy as np

from matrix_factorisation import MatrixFactorisation, _group


def test_groups_hold_every_pair_once():
    rng = np.random.default_rng(0)
    pairs = np.unique(rng.integers(0, 30, (200, 2)), axis=0)
    seen = set()
    for rows, neighbours, mask in _group(pairs[:, 0], pairs[:, 1], 30, most_rows=3, cells=40):
        assert len(rows) <= 3
        for i, owner in enumerate(rows.tolist()):
            seen |= {(owner, n) for n, used in zip(neighbours[i].tolist(), mask[i].tolist()) if used}
    assert seen == set(map(tuple, pairs.tolist()))


def test_users_get_products_that_similar_users_liked():
    """Even users like even products and odd users like odd products."""
    rng = np.random.default_rng(0)
    pairs = [(u, p) for u in range(40) for p in range(20) if u % 2 == p % 2 and rng.random() < 0.6]
    users, products = np.array(pairs).T
    model = MatrixFactorisation(size=4, rounds=5).fit(users, products, 40, 20)
    scores = model.scores(np.arange(40)).numpy()
    scores[users, products] = -np.inf
    for user, best in enumerate(scores.argmax(axis=1)):
        if np.isfinite(scores[user, best]) and (scores[user, user % 2 :: 2] > -np.inf).any():
            assert best % 2 == user % 2

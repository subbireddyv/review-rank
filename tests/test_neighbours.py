import numpy as np
import pytest

from neighbours import NearestNeighbours

# Users 0-3 like products 0-2, users 4-7 like products 3-5. User 0 has not seen product 2 yet.
LIKES = [(0, 0), (0, 1)] + [(u, p) for u in (1, 2, 3) for p in (0, 1, 2)]
LIKES += [(u, p) for u in (4, 5, 6, 7) for p in (3, 4, 5)]


@pytest.mark.parametrize("by", ["product", "user"])
@pytest.mark.parametrize("rare_first", [False, True])
def test_recommends_what_similar_users_like(by, rare_first):
    users, products = np.array(LIKES).T
    model = NearestNeighbours(by, neighbours=3, shrink=1, rare_first=rare_first).fit(users, products, 8, 6)
    scores = model.scores(np.array([0]))[0]
    assert scores[2] > 0
    assert scores[3:].max() == 0


def test_similarity_shrinks_when_few_likes_are_shared():
    users, products = np.array(LIKES).T
    loose = NearestNeighbours("product", 6, shrink=0).fit(users, products, 8, 6).similar.toarray()
    strict = NearestNeighbours("product", 6, shrink=5).fit(users, products, 8, 6).similar.toarray()
    # Products 0 and 1 are liked by the same four users: 4 / (2 * 2 + shrink).
    assert loose[0, 1] == pytest.approx(1)
    assert strict[0, 1] == pytest.approx(4 / 9)
    assert (np.count_nonzero(NearestNeighbours("product", 2, 0).fit(users, products, 8, 6).similar.toarray(),
                             axis=1) <= 2).all()

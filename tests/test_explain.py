import numpy as np

from explain import check_explanations, word_importance


def counts_bad_words(texts):
    """A stand-in model that only looks at the word 'broken'."""
    negative = np.array([0.9 if "broken" in text.split() else 0.1 for text in texts])
    return np.column_stack([negative, np.zeros(len(texts)), 1 - negative])


def test_the_word_that_decides_gets_the_importance():
    predicted, importance = word_importance("it came broken and late".split(), counts_bad_words)
    assert predicted == 0
    assert importance.argmax() == 2
    assert np.allclose(np.delete(importance, 2), 0)


def test_removing_important_words_changes_more_than_random_words():
    texts = [f"it came broken on day {i} and i sent it back to the shop" for i in range(30)]
    result, answers_changed = check_explanations(texts, counts_bad_words)
    assert result["answers_changed_without_important_words"] == 1.0
    assert result["answers_changed_without_random_words"] < 0.5
    assert answers_changed["important_words"].all()

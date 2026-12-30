import numpy as np

from review_search import KeywordSearch, places, rank_of, review_id, summary

TEXTS = ["the battery died after two weeks", "sharp screen and good sound", "battery lasts all day",
         "cable is too short"]


def test_keyword_search_prefers_reviews_with_the_rarer_word():
    scores = KeywordSearch(TEXTS).scores(["battery died"])[0]
    assert scores.argmax() == 0
    assert scores[2] > scores[1] == 0


def test_ties_count_against_the_search():
    assert rank_of(np.array([1.0, 1.0, 0.0]), 0) == 2
    assert rank_of(np.zeros(4), 1) == 4


def test_summary_uses_the_place_of_the_right_review():
    questions = [{"question": "short cable", "review": review_id(TEXTS[3])}]
    positions = {review_id(text): i for i, text in enumerate(TEXTS)}
    assert summary(places(KeywordSearch(TEXTS), questions, positions))["found_in_top_1"] == 1.0

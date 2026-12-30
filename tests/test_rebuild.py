import rebuild


def test_numbers_are_aligned_to_the_right():
    text = rebuild.table("Title", ["Name", "Score"], [["first", "0.5"], ["second", "0.7"]])
    assert text.splitlines()[2:] == ["| Name | Score |", "|---|---:|", "| first | 0.5 |", "| second | 0.7 |"]


def test_range_keeps_its_sign():
    assert rebuild.with_range({"95_percent_range": [-0.0123, 0.004]}) == "-0.012 to 0.004"

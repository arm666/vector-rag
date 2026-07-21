from app.ingestion.cleaning import clean_text


def test_dehyphenates_line_break_words():
    assert clean_text("infor-\nmation") == "information"


def test_collapses_excess_blank_lines():
    assert clean_text("a\n\n\n\n\nb") == "a\n\nb"


def test_strips_control_characters():
    assert clean_text("hello\x00world") == "helloworld"


def test_collapses_repeated_spaces():
    assert clean_text("a    b") == "a b"

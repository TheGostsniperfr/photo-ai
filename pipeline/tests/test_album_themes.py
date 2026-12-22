import pytest

from photo_ai.album_engine import match_themes


@pytest.mark.parametrize("caption", [
    "A nice location with a delicate carpet",
    "The person holds a device in an office",
])
def test_words_containing_a_keyword_do_not_match_a_theme(caption: str) -> None:
    assert match_themes(caption) == []


@pytest.mark.parametrize(("caption", "theme"), [
    ("Two cats sleep on a sofa", "Animaux"),
    ("A horse in an arena", "Animaux"),
    ("People relax on beaches", "Vacances - Plage"),
])
def test_singular_and_plural_keywords_match_their_theme(caption: str, theme: str) -> None:
    assert match_themes(caption) == [theme]

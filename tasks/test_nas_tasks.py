import json
import re
from pathlib import Path
from xml.etree import ElementTree

import pytest

from nas_tasks import damage, media_files, parse_answer, sidecar_of, without_description, write_sidecar


def test_damage_is_reported_for_an_empty_file(tmp_path: Path) -> None:
    image = tmp_path / "a.jpg"
    image.touch()

    assert damage(image) == "empty"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (bytes(100_000), "starts with zeros"),
        (b"\xff\xd8" + b"x" * 40_000 + bytes(60_000), "zeros at 50%"),
        (b"PNG" + b"x" * 50_000, "not a JPEG"),
        (b"\xff\xd8" + b"x" * 100_000, None),
        (b"\xff\xd8small", None),
    ],
)
def test_damage_depends_on_the_content(tmp_path: Path, content: bytes, expected: str | None) -> None:
    image = tmp_path / "a.JPG"
    image.write_bytes(content)

    assert damage(image) == expected


def test_media_files_never_enter_the_secrets_or_trash_folders(tmp_path: Path) -> None:
    for folder in ("secrets", ".trash", "photos"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.jpg").touch()

    assert list(media_files([tmp_path], {".jpg"})) == [tmp_path / "photos" / "a.jpg"]


def test_images_with_a_sidecar_empty_or_skipped_are_left_out(tmp_path: Path) -> None:
    for name in ("new.jpg", "done.jpg", "done.jpg.xmp", "timelapse.jpg"):
        (tmp_path / name).write_text("x")
    (tmp_path / "empty.jpg").touch()

    assert without_description([tmp_path], re.compile("timelapse")) == [tmp_path / "new.jpg"]


def test_a_sidecar_is_valid_xml_and_never_replaced(tmp_path: Path) -> None:
    image = tmp_path / "a.jpg"
    write_sidecar(image, "Un cheval & son cavalier", ["cheval"])

    with pytest.raises(FileExistsError):
        write_sidecar(image, "Autre", [])

    assert "Un cheval & son cavalier" in "".join(ElementTree.parse(sidecar_of(image)).getroot().itertext())


def test_an_english_answer_is_refused() -> None:
    with pytest.raises(ValueError, match="not French"):
        parse_answer(json.dumps({"description": "A horse with the rider", "mots": []}))


def test_tags_are_lowercased_and_deduplicated() -> None:
    answer = json.dumps({"description": "un cheval au galop", "mots": ["Cheval", "cheval ", "x", "galop"]})

    assert parse_answer(answer) == ("Un cheval au galop", ["cheval", "galop"])

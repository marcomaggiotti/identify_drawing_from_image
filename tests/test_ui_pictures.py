"""The Steps notebook in the web UI links to picture files instead of carrying the pictures."""

import numpy as np

from drawing_identifier import ui_pictures
from drawing_identifier.export.steps import steps_html


def _cell(img):
    return {"agent": "shapes", "summary": "found", "image": img, "cards": [{"title": "D1", "image": img, "sections": []}]}


def test_each_picture_is_written_once_and_linked(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_pictures, "ROOT", tmp_path)
    pics = ui_pictures.pictures_of("run-a")
    img = np.full((40, 60, 3), 200, np.uint8)
    first, again = pics(img), pics(img)
    assert first == again and first.startswith("gradio_api/file=")
    assert len(list((tmp_path / "run-a").glob("*.jpg"))) == 1
    assert pics(img.copy()) != first  # another picture, another file


def test_the_notebook_sent_again_stays_small(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_pictures, "ROOT", tmp_path)
    rng = np.random.default_rng(0)
    cells = [_cell(rng.integers(0, 255, (600, 900, 3), dtype=np.uint8)) for _ in range(5)]
    inline = steps_html(cells, "x", running="vlm_analyst")
    linked = steps_html(cells, "x", running="vlm_analyst", pictures=ui_pictures.pictures_of("run-b"))
    assert "data:image/jpeg;base64," in inline and "data:image" not in linked
    assert len(linked) * 100 < len(inline)


def test_older_runs_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_pictures, "ROOT", tmp_path)
    monkeypatch.setattr(ui_pictures, "_RUNS", type(ui_pictures._RUNS)())
    img = np.zeros((10, 10, 3), np.uint8)
    for n in range(ui_pictures.KEPT_RUNS + 2):
        ui_pictures.pictures_of(f"r{n}")(img)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"r{n}" for n in range(2, ui_pictures.KEPT_RUNS + 2)]
    assert ui_pictures.pictures_of("r2") is ui_pictures.pictures_of("r2")

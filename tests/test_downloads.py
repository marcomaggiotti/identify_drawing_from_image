"""Pictures downloaded in the format chosen (ui_downloads)."""

import numpy as np
from PIL import Image

from drawing_identifier.ui_downloads import CORNER, diagram_name, safe, saved


def test_a_picture_is_written_as_png_and_as_jpg(monkeypatch, tmp_path):
    monkeypatch.setattr("drawing_identifier.ui_downloads.FOLDER", tmp_path)
    rgb = np.zeros((20, 30, 3), np.uint8)
    rgb[:, :, 0] = 200  # red, as Gradio holds it (RGB)
    png, jpg = saved(rgb, "page 1/D3", "png"), saved(rgb, "page 1/D3", "jpg")
    assert png.name == "page_1_D3.png" and jpg.name == "page_1_D3.jpg"
    assert Image.open(png).format == "PNG" and Image.open(jpg).format == "JPEG"
    assert Image.open(png).getpixel((0, 0)) == (200, 0, 0)  # the colours stay the right way round
    assert saved(None, "x", "png") is None
    assert safe("") == "picture" and "share" not in CORNER and "download" not in CORNER


def test_the_files_are_named_after_the_page_and_the_diagram():
    from types import SimpleNamespace

    shown = SimpleNamespace(page_path="/scans/logic III.jpg", graph=SimpleNamespace(diagrams=[{"id": "D1"}, {"id": "D2"}]))
    assert diagram_name(shown, {"diagram": 1}) == "logic_III_D2"  # the file name it is saved under
    assert diagram_name(None, None, "_x") == "page_diagram_x"

"""A picture uploaded again never replaces the file that the browser may be fetching (Windows)."""

import pytest

from drawing_identifier.ui_uploads import keep_uploaded_files


def test_an_upload_whose_file_is_there_is_dropped(tmp_path, monkeypatch):
    routes = pytest.importorskip("gradio.routes")
    placed = []
    monkeypatch.setattr(routes, "move_uploaded_files_to_cache", lambda files, places: placed.append((files, places)), raising=False)
    keep_uploaded_files()
    keep_uploaded_files()  # the app built twice: wrapped once
    there, new, upload = tmp_path / "there.png", tmp_path / "new.png", tmp_path / "upload"

    there.write_bytes(b"the picture")
    upload.write_bytes(b"the picture")
    routes.move_uploaded_files_to_cache([str(upload)], [str(there)])
    assert placed == [] and not upload.exists() and there.read_bytes() == b"the picture"

    upload.write_bytes(b"the picture")
    routes.move_uploaded_files_to_cache([str(upload)], [str(new)])  # not there yet: Gradio puts it in place
    there.write_bytes(b"the pic")  # there, but cut short: Gradio replaces it
    routes.move_uploaded_files_to_cache([str(upload)], [str(there)])
    assert placed == [([str(upload)], [str(new)]), ([str(upload)], [str(there)])]


def test_another_gradio_is_left_as_it_is(monkeypatch):
    routes = pytest.importorskip("gradio.routes")
    monkeypatch.delattr(routes, "move_uploaded_files_to_cache", raising=False)
    keep_uploaded_files()
    assert not hasattr(routes, "move_uploaded_files_to_cache")

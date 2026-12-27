"""Pictures uploaded again: the file that is already there is left alone.

Gradio keeps an upload in a folder named after its content, so the same picture uploaded twice leads
to the same file. It puts the upload there by renaming it. Windows refuses to rename onto a file that
exists; Gradio then answers the browser first and copies the upload over that file afterwards, while
the browser is already fetching it: "Permission denied" or "Too little data for declared
Content-Length" in the console, and a broken picture on the page. Since the folder stands for the
content, the file that is there is already the right one and nothing has to be copied.
"""

from __future__ import annotations

import os


def keep_uploaded_files() -> None:
    """Make Gradio drop an upload whose file is already there, instead of copying it over that file.
    Does nothing when this version of Gradio puts its uploads in place in another way."""
    from gradio import routes

    put_in_place = getattr(routes, "move_uploaded_files_to_cache", None)
    if put_in_place is None or getattr(put_in_place, "keeps_uploaded_files", False):
        return

    def put_missing_in_place(files: list[str], destinations: list[str]) -> None:
        """Put each upload in its place, unless it is there already."""
        for file, destination in zip(files, destinations):
            if _is_there(file, destination):
                os.unlink(file)
            else:
                put_in_place([file], [destination])

    put_missing_in_place.keeps_uploaded_files = True
    routes.move_uploaded_files_to_cache = put_missing_in_place


def _is_there(file: str, destination: str) -> bool:
    """Whether the whole upload is already at its destination (a copy cut short has another size)."""
    try:
        return os.path.getsize(destination) == os.path.getsize(file)
    except OSError:
        return False

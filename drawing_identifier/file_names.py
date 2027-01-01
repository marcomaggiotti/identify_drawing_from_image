"""How the app names the files it writes for the person (downloads, training samples, run folders).

One rule, so a diagram downloaded as a picture and saved as a training sample gets the same name:
the analysed file's stem, then the diagram's id, with only letters, digits, dot, dash and underscore.
"""

from __future__ import annotations

import re
from pathlib import Path

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_file_name(name: str | None, default: str = "file") -> str:
    """``name`` with every run of other characters replaced by ``_`` and no leading or trailing dot
    or underscore (so never a hidden file or ``..``); ``default`` when nothing is left."""
    return _UNSAFE.sub("_", name or "").strip("._") or default


def page_stem(page_path: str | None) -> str:
    """The analysed file's name without its folder and extension; ``page`` when there is no file."""
    return Path(page_path).stem if page_path else "page"


def diagram_file_name(page_path: str | None, diagram_id: str | None, suffix: str = "") -> str:
    """``<page>_<diagram><suffix>``, safe as a file name: the name of anything saved for one diagram."""
    return safe_file_name(f"{page_stem(page_path)}_{diagram_id or 'diagram'}{suffix}", "diagram")

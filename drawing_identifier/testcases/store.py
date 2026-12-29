"""The test cases on disk: one folder per case under the store's root, with the page image and
``case.json``. A plain folder of JSON and images on purpose: cases can be committed with the code,
shared, and edited by hand; nothing else in the app depends on them.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..config import AppConfig
from .model import ExpectedDiagram, ExpectedLine, ExpectedOval, ExpectedText, TestCase, box_iou, clip_box, safe_name
from .view import quarter_turn


CASE_FILE = "case.json"


def _now() -> str:
    """The current UTC time as ISO text, for the created/updated stamps."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TestCaseStore:
    """Reads and writes the case folders under ``root``.

    A plain folder of JSON and images on purpose: cases can be committed with the code, shared, and
    edited by hand; nothing else in the app depends on them.
    """

    __test__ = False

    def __init__(self, root: str | Path):
        """Keep the root folder; it is created when the first case is saved."""
        self.root = Path(root)

    def names(self) -> list[str]:
        """Every case name, sorted."""
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / CASE_FILE).is_file())

    def folder(self, name: str) -> Path:
        """The folder of one case."""
        return self.root / safe_name(name)

    def load(self, name: str) -> TestCase:
        """One case, read from its ``case.json``."""
        return TestCase.model_validate_json((self.folder(name) / CASE_FILE).read_text(encoding="utf-8"))

    def all(self) -> list[TestCase]:
        """Every case."""
        return [self.load(n) for n in self.names()]

    def image_path(self, case: TestCase) -> Path:
        """Where the case's page image is."""
        return self.folder(case.name) / case.image

    def create(self, name: str, image_path: str | Path, notes: str = "") -> TestCase:
        """A new case: copy the page into its folder and record its size. Refuses an existing name."""
        from ..vision.image_utils import load_image

        name = safe_name(name)
        folder = self.folder(name)
        if (folder / CASE_FILE).exists():
            raise FileExistsError(f"test case {name!r} already exists")
        folder.mkdir(parents=True, exist_ok=True)
        src = Path(image_path)
        image = "image" + (src.suffix.lower() or ".png")
        shutil.copyfile(src, folder / image)
        h, w = load_image(str(folder / image)).shape[:2]
        case = TestCase(name=name, image=image, width=w, height=h, notes=notes, created=_now())
        return self.save(case)

    def save(self, case: TestCase) -> TestCase:
        """Write ``case.json`` (stamping ``updated``) and return the case."""
        case.updated = _now()
        folder = self.folder(case.name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CASE_FILE).write_text(case.model_dump_json(indent=2), encoding="utf-8")
        return case

    def delete(self, name: str) -> None:
        """Remove a case folder with its image."""
        shutil.rmtree(self.folder(name), ignore_errors=True)

    def add_diagram(self, name: str, diagram: ExpectedDiagram) -> TestCase:
        """Mark one more diagram on a case: its box put in order and clipped to the image, its EGIF
        and words trimmed, and its label the next free one (D1, D2…) when it has none. Refuses a
        label the case already has."""
        case = self.load(name)
        label = diagram.label.strip() or case.next_label()
        if any(d.label == label for d in case.diagrams):
            raise ValueError(f"{case.name} already has a diagram called {label}")
        case.diagrams.append(diagram.model_copy(deep=True, update={
            "label": label, "bbox": clip_box(diagram.bbox, case.width, case.height),
            "egif": diagram.egif.strip(), "text": diagram.text.strip(),
        }))
        return self.save(case)

    def update_diagram(
        self, name: str, label: str, *, egif: str | None = None, text: str | None = None,
        lines: Iterable[ExpectedLine] | None = None, ovals: Iterable[ExpectedOval] | None = None,
        texts: Iterable[ExpectedText] | None = None,
    ) -> TestCase:
        """Change what a marked diagram is expected to say; a value left ``None`` stays as it is."""
        case = self.load(name)
        d = self._diagram(case, label)
        if egif is not None:
            d.egif = egif.strip()
        if text is not None:
            d.text = text.strip()
        if lines is not None:
            d.lines = list(lines)
        if ovals is not None:
            d.ovals = list(ovals)
        if texts is not None:
            d.texts = list(texts)
        return self.save(case)

    def add_oval(self, name: str, label: str, a: Iterable[float], b: Iterable[float]) -> TestCase:
        """Add one expected oval to a marked diagram: the box with opposite corners ``a`` and ``b``."""
        case = self.load(name)
        self._diagram(case, label).ovals.append(ExpectedOval(bbox=clip_box([*a, *b], case.width, case.height)))
        return self.save(case)

    def add_line(self, name: str, label: str, a: Iterable[float], b: Iterable[float], heavy: bool | None = None) -> TestCase:
        """Add one expected line, drawn from end ``a`` to end ``b``, to a marked diagram."""
        case = self.load(name)
        self._diagram(case, label).lines.append(ExpectedLine(a=[round(float(v), 1) for v in a], b=[round(float(v), 1) for v in b], heavy=heavy))
        return self.save(case)

    def put_diagram(self, name: str, diagram: ExpectedDiagram) -> tuple[TestCase, str]:
        """Mark a diagram, or replace the marked one at the same place (IoU of 0.5 or more), whose
        label it keeps when it has none of its own.

        What the Diagrams tab uses: adding the same diagram of the app twice corrects the mark
        instead of making a second one. Returns the case and the label the diagram ended with.
        """
        case = self.load(name)
        box = clip_box(diagram.bbox, case.width, case.height)
        same = max(case.diagrams, key=lambda d: box_iou(d.bbox, box), default=None)
        if same is not None and box_iou(same.bbox, box) >= 0.5:
            diagram = diagram.model_copy(update={"label": diagram.label.strip() or same.label})
            case.diagrams.remove(same)
            self.save(case)
        case = self.add_diagram(name, diagram.model_copy(update={"bbox": box}))
        return case, case.diagrams[-1].label

    @staticmethod
    def _diagram(case: TestCase, label: str) -> ExpectedDiagram:
        """The marked diagram called ``label``; ``ValueError`` when there is none."""
        for d in case.diagrams:
            if d.label == label:
                return d
        raise ValueError(f"{case.name} has no diagram called {label}")

    def set_rotation(self, name: str, rotation: int) -> TestCase:
        """Remember how the case's page is shown upright (clockwise degrees, rounded to a quarter turn).

        Only the pictures turn: every box and line end stays in the image file's pixels, so turning a
        case never changes what it expects."""
        case = self.load(name)
        case.rotation = quarter_turn(rotation)
        return self.save(case)

    def remove_diagram(self, name: str, label: str) -> TestCase:
        """Unmark one diagram of a case."""
        case = self.load(name)
        case.diagrams = [d for d in case.diagrams if d.label != label]
        return self.save(case)


def store_for(config: AppConfig) -> TestCaseStore:
    """The store at the config's ``testcases.root``."""
    return TestCaseStore(config.testcases.root)

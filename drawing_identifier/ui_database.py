"""Database tab: browse the stored files, select a text zone on a page and read it, and compare
the interpretations of each diagram until the tools (or you) agree.

All the work is done by :class:`drawing_identifier.db.DrawingDB`; this module only turns its
documents into pictures and tables, and the user's clicks into calls.
"""

from __future__ import annotations

import html
from typing import Any

import cv2
import numpy as np

from .config import load_config
from .db import DrawingDB, NoEngineAvailable
from .db.documents import DiagramDoc, TextZoneDoc
from .ui_components import Components

STATUS_COLOURS = {  # BGR: confirmed / consensus green, weak orange, none grey
    "confirmed": (60, 150, 40),
    "consensus": (60, 170, 60),
    "best_effort": (0, 140, 255),
    "single": (0, 165, 255),
    "disputed": (0, 90, 230),
    "no_answer": (150, 80, 160),  # purple: not read yet
}
DIAGRAM_COLOUR = (200, 110, 30)  # BGR blue
SELECTION_COLOUR = (0, 0, 230)  # BGR red
GALLERY_COLUMNS = 4  # diagram previews per row in the Database tab
GALLERY_HEIGHT = 300  # px: about two rows of previews before the gallery scrolls
MAX_ERROR_CHARS = 120  # a failed tool's error, cut to keep the table readable
PAGE_PX_PER_LINE_PX = 900  # pages are drawn with 1 px of line width per 900 px of page side
STATUS_TEXT = {
    "confirmed": "✅ confirmed by a person",
    "consensus": "✅ consensus",
    "best_effort": "⚠️ best effort (not enough agreement)",
    "single": "⚠️ one tool only",
    "disputed": "⚠️ disputed",
    "no_answer": "— no answer yet",
}


def open_db(config_path: str | None = None) -> DrawingDB:
    """The database named in the config (opened per call: cheap, and safe across the UI's threads)."""
    return DrawingDB.open(load_config(config_path))


def file_choices(db: DrawingDB) -> list[tuple[str, str]]:
    """Dropdown entries for the files: "name · status · date" -> file id."""
    return [(f"{f.name} · {f.status} · {f.updatedAt[:16].replace('T', ' ')}", f.id) for f in db.list_files()]


def zone_label(z: TextZoneDoc) -> str:
    """How a text zone is listed: its consensus text (or "?"), where it is and who made it."""
    text = z.consensus.value or "?"
    return f"{text[:30]} · {z.kind}{' (yours)' if z.origin == 'user' else ''} · {int(z.bbox[0])},{int(z.bbox[1])}"


def render_page(db: DrawingDB, file_id: str | None, pending: list | None = None, box: list | None = None, focus: str | None = None) -> np.ndarray | None:
    """The page image (RGB) with diagrams in blue, text zones coloured by consensus status, the selection in red.

    ``pending`` is the first corner of a selection in progress, ``box`` a finished selection,
    ``focus`` the id of the zone or diagram to draw thicker.
    """
    f = db.get_file(file_id) if file_id else None
    if f is None:
        return None
    img = db.page_image(f).copy()
    width = _line_width(img)
    _draw_diagrams(img, db.diagrams(file_id), focus, width)
    _draw_zones(img, db.zones(file_id), focus, width)
    _draw_selection(img, pending, box, width)
    return img[:, :, ::-1]


def _line_width(img: np.ndarray) -> int:
    """Line width that stays visible once a big page is shrunk on screen: 1 px per 900 px of page."""
    return max(1, round(max(img.shape[:2]) / PAGE_PX_PER_LINE_PX))


def _outline(item_id: str, focus: str | None, width: int) -> int:
    """Outline thickness: the focused zone or diagram is drawn thicker than the others."""
    return 3 * width if item_id == focus else 2 * width


def _corners(bbox) -> tuple[tuple[int, int], tuple[int, int]]:
    """A box's two corners in whole pixels, as OpenCV draws them."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    return (x0, y0), (x1, y1)


def _draw_diagrams(img: np.ndarray, diagrams: list[DiagramDoc], focus: str | None, width: int) -> None:
    """Each diagram's box in blue, labelled with its name ("D" when it has none)."""
    for d in diagrams:
        top_left, bottom_right = _corners(d.bbox)
        cv2.rectangle(img, top_left, bottom_right, DIAGRAM_COLOUR, _outline(d.id, focus, width))
        label_at = (top_left[0] + 3, max(12, top_left[1] - 4))
        cv2.putText(img, d.label or "D", label_at, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * width, DIAGRAM_COLOUR, width)


def _draw_zones(img: np.ndarray, zones: list[TextZoneDoc], focus: str | None, width: int) -> None:
    """Each text zone's box, coloured by how far its readings agree."""
    for z in zones:
        colour = STATUS_COLOURS.get(z.consensus.status, STATUS_COLOURS["no_answer"])
        cv2.rectangle(img, *_corners(z.bbox), colour, _outline(z.id, focus, width))


def _draw_selection(img: np.ndarray, pending: list | None, box: list | None, width: int) -> None:
    """The user's selection in red: the finished box, or a dot on the first corner clicked."""
    if box:
        cv2.rectangle(img, *_corners(box), SELECTION_COLOUR, 2 * width)
    if pending:
        cv2.circle(img, (int(pending[0][0]), int(pending[0][1])), 4 * width, SELECTION_COLOUR, -1)


def click(points: list, xy: tuple[float, float]) -> tuple[list, list | None]:
    """Two clicks make a zone: the first is kept as a corner, the second closes the box."""
    if not points:
        return [list(xy)], None
    (x0, y0), (x1, y1) = points[0], xy
    return [], [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _code(text: str | None, empty: str = "—") -> str:
    """Text shown as code inside a Markdown table cell.

    Code spans show their content literally, so the text is not HTML-escaped (that turned quotes
    into ``&quot;``). Only the two characters that would break the table are changed: ``|`` is
    escaped (it would start a new column) and a backtick, which would close the span, becomes ``'``.
    """
    if not text:
        return empty
    return "`" + text.replace("`", "'").replace("|", "\\|") + "`"


def _cell(text: str | None) -> str:
    """Plain text inside a Markdown table cell: HTML-escaped, with ``|`` escaped and line breaks
    turned into spaces so a long note or error stays in its own cell."""
    return html.escape(" ".join((text or "").split())).replace("|", "\\|")


def zone_markdown(z: TextZoneDoc | None) -> str:
    """A zone's consensus and every reading, as Markdown."""
    if z is None:
        return "Select a zone on the page (two clicks) or pick one in the list."
    c = z.consensus
    lines = [
        f"**Consensus:** {_status(c)} — {_code(c.value, '(none)')} {_agreement(c)}",
        f"Zone `{z.id}` · {z.kind} · box {[int(v) for v in z.bbox]} on the page, {[int(v) for v in (z.bboxOriginal or [])]} on the original scan"
        + (" · part of a diagram" if z.diagramId else ""),
        "",
        "| tool | reading | confidence | origin | agrees |",
        "|---|---|---|---|---|",
    ]
    lines += [_reading_row(r, c.supporters) for r in z.readings] or ["| — | not read yet | | | |"]
    return "\n".join(lines)


def _status(c) -> str:
    """A consensus status in words, with its icon."""
    return STATUS_TEXT.get(c.status, c.status)


def _agreement(c) -> str:
    """"(agreement 67%, supported by a, b)": how much the tools agree, and which ones do."""
    supported = f", supported by {', '.join(c.supporters)}" if c.supporters else ""
    return f"(agreement {c.agreement:.0%}{supported})"


def _reading_row(r, supporters: list[str]) -> str:
    """One engine's reading of a zone as a table row (its error instead, when it failed)."""
    text = f"⚠️ {_cell(r.error)}" if r.error else _code(r.text, "(empty)")
    conf = "" if r.confidence is None else f"{r.confidence:.2f}"
    return f"| {r.tool} | {text} | {conf} | {r.origin} | {'✓' if r.tool in supporters else ''} |"


def diagram_markdown(db: DrawingDB, d: DiagramDoc | None) -> str:
    """A diagram's consensus, its own text zones and every tool's interpretation, as Markdown."""
    if d is None:
        return "No diagram on this file yet: analyse it in the Analyse tab (with 'Crop each diagram')."
    c = d.consensus
    zones = [db.get_zone(d.fileId, zid) for zid in d.textZoneIds if db.store.read(zid, d.fileId)]
    lines = [
        f"**Consensus:** {_status(c)} {_agreement(c)}",
        f"\n```\n{c.value or '(no interpretation)'}\n```",
    ]
    if c.details.get("fol"):
        lines.append(f"First-order logic: `{c.details['fol']}`")
    lines.append(f"\n**Its text** ({len(zones)} zone(s)): " + (", ".join(f"`{z.consensus.value or '?'}`" for z in zones) or "none"))
    lines += ["", "| tool | EGIF | structure | found | note |", "|---|---|---|---|---|"]
    lines += [_interpretation_row(i, c.supporters) for i in d.interpretations]
    return "\n".join(lines)


def _interpretation_row(i, supporters: list[str]) -> str:
    """One tool's interpretation of a diagram as a table row (its error instead, when it failed)."""
    if i.error:
        return f"| {i.tool} | ⚠️ {_cell(i.error[:MAX_ERROR_CHARS])} | | | |"
    found = ", ".join(f"{v} {k}" for k, v in i.counts.items() if v)
    mark = " ✓" if i.tool in supporters else ""
    return f"| {i.tool}{mark} | {_code(i.egif)} | {_code(i.structure)} | {found} | {_cell(i.note)} |"


def engine_choices(db: DrawingDB) -> list[str]:
    """Ids of the transcription engines available now (shown in the engine picker)."""
    from .transcription import select_engines

    return [e.id for e in select_engines(db.config, "auto").engines]


def vlm_choices(db: DrawingDB) -> list[str]:
    """VLM profiles that can be reached now (for "Interpret with this VLM")."""
    from .vlm.registry import VLMRegistry

    return [r["name"] for r in VLMRegistry(db.config).describe() if str(r.get("available")).lower() in ("true", "yes", "✓", "1")]


def build_database_tab(gr, config_path: str | None = None) -> Any:
    """The Database tab. Returns the tab so the app can refresh the file list when it is opened."""
    db = open_db(config_path)
    with gr.Tab("Database") as tab:
        gr.Markdown(_intro(db))
        ui = _database_layout(gr, db)
        _DatabaseActions(gr, config_path, ui).connect(tab)
    return tab


def _intro(db: DrawingDB) -> str:
    """The tab's heading: where the documents live and how they fit together."""
    return (
        "### Drawings database\n"
        f"Every analysed page is stored here (`{html.escape(db.config.database.url)}`, images in `{html.escape(db.config.database.blobs)}`) "
        "with its **diagrams** and **text zones**. Each diagram keeps the interpretation of every tool and each zone the "
        "reading of every engine; the **consensus** is recomputed whenever one is added. The documents are shaped for "
        "**Azure Cosmos DB** (partition key `/fileId`): `drawid db push` copies them there."
    )


def _database_layout(gr, db: DrawingDB) -> Components:
    """Lay out the tab: files on the left, the page in the middle, the zone and the diagram below.

    The four ``State`` values remember the chosen file, the corners clicked so far, the
    selected box and the zone being shown, between one click and the next.
    """
    ui = Components(file_id=gr.State(None), points=gr.State([]), box=gr.State(None), zone_id=gr.State(None))
    with gr.Row():
        with gr.Column(scale=1):
            _files_column(gr, db, ui)
        with gr.Column(scale=3):
            _page_column(gr, db, ui)
    with gr.Row():
        with gr.Column():
            _zone_column(gr, ui)
        with gr.Column():
            _diagram_column(gr, db, ui)
    return ui


def _files_column(gr, db: DrawingDB, ui: Components) -> None:
    """The file list, the upload of a new page, the counts and the export button."""
    ui.files_dd = gr.Dropdown(file_choices(db), label="File", value=None)
    ui.refresh = gr.Button("↻ Refresh the list")
    ui.add = gr.File(label="Add a page (stored without analysis; use the Analyse tab to find its diagrams)", file_types=["image"], type="filepath")
    ui.info = gr.Markdown(f"{db.stats()}")
    ui.export = gr.Button("Export for Azure Cosmos DB (JSONL)")
    ui.export_file = gr.File(label="Export", interactive=False, visible=False)


def _page_column(gr, db: DrawingDB, ui: Components) -> None:
    """The clickable page, the selection message and the engines that read a selected zone."""
    ui.page = gr.Image(label="Page: click two opposite corners to select a text zone", interactive=False, height=560)
    ui.sel = gr.Markdown("No zone selected.")
    with gr.Row():
        ui.engines = gr.Dropdown(engine_choices(db), multiselect=True, label="Engines (empty = consensus.engines from the config)", scale=3)
        ui.read_all = gr.Checkbox(label="Ask every engine (no early stop)", value=False, scale=1)
        ui.process = gr.Button("Process the selected text", variant="primary", scale=1)


def _zone_column(gr, ui: Components) -> None:
    """The chosen text zone: its crop, its readings, the person's reading, re-read and delete."""
    gr.Markdown("#### Text zone")
    ui.zones_dd = gr.Dropdown([], label="Text zones of this file")
    ui.zone_img = gr.Image(label="Zone", interactive=False, height=110)
    ui.zone_md = gr.Markdown(zone_markdown(None))
    with gr.Row():
        ui.correction = gr.Textbox(label="Your reading of this zone", scale=3)
        ui.save_corr = gr.Button("Save my reading", scale=1)
    with gr.Row():
        ui.reread = gr.Button("Read this zone again")
        ui.delete_zone = gr.Button("Delete this zone", variant="stop")


def _diagram_column(gr, db: DrawingDB, ui: Components) -> None:
    """The chosen diagram: its crop, its interpretations, a VLM to ask and the person's own EGIF."""
    gr.Markdown("#### Diagram")
    # the gallery shows every diagram of the file as a preview; the hidden list holds the one picked
    ui.diag_dd = gr.Dropdown([], label="Diagrams of this file", visible=False)
    ui.diag_gallery = gr.Gallery(
        label="Diagrams of this file (click one to see its text and interpretations)",
        columns=GALLERY_COLUMNS, height=GALLERY_HEIGHT, object_fit="contain", allow_preview=True, interactive=False,
    )
    ui.diag_md = gr.Markdown(diagram_markdown(db, None))
    with gr.Row():
        ui.vlm_dd = gr.Dropdown(vlm_choices(db), label="VLM", scale=2)
        ui.interpret = gr.Button("Interpret the diagram with this VLM", scale=2)
    with gr.Row():
        ui.human = gr.Textbox(label="Your interpretation (EGIF), e.g. ~[ (man x) ~[ (mortal x) ] ]", scale=3)
        ui.save_human = gr.Button("Save my interpretation", scale=1)


class _DatabaseActions:
    """What the tab's buttons, lists and clicks do.

    Each handler opens the database itself (cheap, and safe across Gradio's worker threads),
    does one thing through :class:`DrawingDB` and returns the refreshed views. ``VIEWS`` are the
    components that show one file; :meth:`views` returns their values in that order.
    """

    VIEWS = ("page", "zones_dd", "zone_img", "zone_md", "diag_dd", "diag_gallery", "diag_md")

    def __init__(self, gr, config_path: str | None, ui: Components):
        """Keep Gradio, the config to open the database with, and the tab's components."""
        self.gr, self.config_path, self.ui = gr, config_path, ui

    def connect(self, tab) -> None:
        """Wire every event of the tab to its handler."""
        ui, views = self.ui, self.ui.pick(*self.VIEWS)
        ui.files_dd.change(self.on_file, ui.files_dd, [ui.file_id, ui.points, ui.box, ui.zone_id, *views, ui.sel])
        ui.refresh.click(self.on_refresh, None, [ui.files_dd, ui.info])
        tab.select(self.on_refresh, None, [ui.files_dd, ui.info])
        ui.add.upload(self.on_add, ui.add, [ui.files_dd, ui.file_id, ui.info])
        ui.page.select(self._click_handler(), [ui.file_id, ui.points, ui.diag_dd], [ui.points, ui.box, ui.page, ui.sel])
        reading = [ui.engines, ui.read_all, ui.diag_dd]
        ui.process.click(self._process_handler(), [ui.file_id, ui.box, *reading], [ui.zone_id, ui.points, ui.box, *views, ui.sel])
        ui.zones_dd.input(self.on_zone, [ui.file_id, ui.zones_dd, ui.diag_dd], [ui.zone_id, *views])
        ui.reread.click(self.on_reread, [ui.file_id, ui.zone_id, *reading], views)
        ui.save_corr.click(self.on_correct, [ui.file_id, ui.zone_id, ui.correction, ui.diag_dd], [*views, ui.correction])
        ui.delete_zone.click(self.on_delete_zone, [ui.file_id, ui.zone_id], [ui.zone_id, *views])
        ui.diag_dd.input(self.on_diagram, [ui.file_id, ui.diag_dd, ui.zone_id], views)
        not_gallery = [v for v in views if v is not ui.diag_gallery]  # refilling the gallery would close its preview
        ui.diag_gallery.select(self._gallery_handler(), [ui.file_id, ui.zone_id], not_gallery)
        ui.interpret.click(self._interpret_handler(), [ui.file_id, ui.diag_dd, ui.vlm_dd, ui.zone_id], views)
        ui.save_human.click(self.on_human, [ui.file_id, ui.diag_dd, ui.human, ui.zone_id], [*views, ui.human])
        ui.export.click(self.on_export, None, ui.export_file)

    # ------------------------------------------------------------ Gradio-specific wrappers
    def _click_handler(self):
        """``on_click`` with the click position: Gradio passes it to an argument annotated ``SelectData``."""
        def handler(fid, pts, did, evt):
            return self.on_click(fid, pts, did, (float(evt.index[0]), float(evt.index[1])))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    def _gallery_handler(self):
        """``on_gallery`` with the index of the clicked preview (from ``SelectData``)."""
        def handler(fid, zid, evt):
            return self.on_gallery(fid, zid, int(evt.index))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    def _process_handler(self):
        """``on_process`` with a progress bar (Gradio fills an argument whose default is ``gr.Progress()``)."""
        def handler(fid, bx, eng, every, did, progress=self.gr.Progress()):
            return self.on_process(fid, bx, eng, every, did, progress)

        return handler

    def _interpret_handler(self):
        """``on_interpret`` with a progress bar."""
        def handler(fid, did, vlm_name, zid, progress=self.gr.Progress()):
            return self.on_interpret(fid, did, vlm_name, zid, progress)

        return handler

    # ------------------------------------------------------------ views
    def views(self, fid, zid=None, did=None, pts=None, bx=None) -> tuple:
        """Everything that shows one file: page, zone list, zone details, diagram list and details.

        The zone ``zid`` and diagram ``did`` are the ones shown (the first diagram when ``did`` is
        not on the file); the page is drawn with the selection ``pts``/``bx`` and the shown
        zone, or else the shown diagram, in focus.
        """
        db = self._db()
        zs = db.zones(fid) if fid else []
        ds = db.diagrams(fid) if fid else []
        z = next((x for x in zs if x.id == zid), None)
        d = next((x for x in ds if x.id == did), None) or (ds[0] if ds else None)
        return (
            render_page(db, fid, pts, bx, _id_of(z) or _id_of(d)),
            self.gr.update(choices=[(zone_label(x), x.id) for x in zs], value=_id_of(z)),
            _crop(db, z),
            zone_markdown(z),
            self.gr.update(choices=[(x.label or x.id, x.id) for x in ds], value=_id_of(d)),
            _gallery(db, ds),
            diagram_markdown(db, d),  # no file shown: no diagram either
        )

    def _hint(self, message: str, n_outputs: int) -> tuple:
        """Tell the user what to do (a pop-up warning) and leave the ``n_outputs`` views as they are.

        Raising ``gr.Error`` instead would mark every output of the event with an "Error" badge,
        which looks like the tab is broken when only a selection is missing.
        """
        self.gr.Warning(message)
        return tuple(self.gr.update() for _ in range(n_outputs))

    def _db(self) -> DrawingDB:
        """The database, opened for this one call."""
        return open_db(self.config_path)

    # ------------------------------------------------------------ files
    def on_file(self, fid):
        """A file was picked: show it, clear any selection."""
        return (fid, [], None, None, *self.views(fid), "No zone selected.")

    def on_refresh(self):
        """Re-read the file list and the counts (after an analysis in the Analyse tab)."""
        db = self._db()
        return self.gr.update(choices=file_choices(db)), f"{db.stats()}"

    def on_add(self, path):
        """Store an uploaded page and select it."""
        db = self._db()
        if not path:
            return self.gr.update(), None, f"{db.stats()}"
        f = db.add_file(path)
        return self.gr.update(choices=file_choices(db), value=f.id), f.id, f"{db.stats()}"

    def on_export(self):
        """Write every document to a JSONL file (Cosmos DB import format) and offer it for download."""
        import tempfile
        from pathlib import Path

        from .db import export_jsonl

        p = Path(tempfile.gettempdir()) / "drawings_cosmos_export.jsonl"
        n = export_jsonl(self._db().store, p)
        return self.gr.update(value=str(p), visible=True, label=f"Export: {n} document(s)")

    # ------------------------------------------------------------ text zones
    def on_click(self, fid, pts, did, xy: tuple[float, float]):
        """A click on the page: first corner, or second corner (the zone is then selected)."""
        if not fid:
            return pts, None, self.gr.update(), "Pick a file first."
        pts, bx = click(pts, xy)
        if bx is None:
            msg = "First corner set: click the opposite corner."
        else:
            msg = f"Selected zone {[int(v) for v in bx]}: press **Process the selected text**."
        return pts, bx, render_page(self._db(), fid, pts, bx, did), msg

    def on_process(self, fid, bx, eng, every, did, progress):
        """Store the selected zone and read it with the engines (local-first cascade)."""
        if not fid or not bx:
            # a hint, not a failure: leave every view as it is instead of marking them all "Error"
            hint = "Select a zone first: click two opposite corners on the page."
            return (*self._hint(hint, 3 + len(self.VIEWS)), hint)
        db = self._db()
        zone = db.add_text_zone(fid, bx)
        progress(0.2, desc="Reading the zone")
        try:
            zone = db.process_text_zone(fid, zone.id, selection=eng or None, read_all=bool(every))
            msg = _reading_message(zone)
        except NoEngineAvailable as e:
            msg = f"Zone stored but not read: {e}. Install Tesseract or start a VLM, then press 'Read this zone again'."
        return (zone.id, [], None, *self.views(fid, zone.id, did), msg)

    def on_zone(self, fid, zid, did):
        """A zone was picked in the list: show it (the diagram shown stays the same)."""
        return (zid, *self.views(fid, zid, did))

    def on_reread(self, fid, zid, eng, every, did):
        """Read the chosen zone again (e.g. after installing another engine)."""
        if not zid:
            return self._hint("Pick a text zone first.", len(self.VIEWS))
        try:
            self._db().process_text_zone(fid, zid, selection=eng or None, read_all=bool(every))
        except NoEngineAvailable as e:
            return self._hint(str(e), len(self.VIEWS))
        return self.views(fid, zid, did)

    def on_correct(self, fid, zid, text, did):
        """Save a person's reading: it confirms the zone's consensus."""
        if not zid or not text.strip():
            return self._hint("Pick a zone and type what it says.", len(self.VIEWS) + 1)
        self._db().correct_text(fid, zid, text)
        return (*self.views(fid, zid, did), "")

    def on_delete_zone(self, fid, zid):
        """Delete the chosen zone."""
        if zid:
            self._db().delete_zone(fid, zid)
        return (None, *self.views(fid))

    # ------------------------------------------------------------ diagrams
    def on_diagram(self, fid, did, zid):
        """A diagram was picked: show its crop, text and interpretations (the zone shown stays)."""
        return self.views(fid, zid, did)

    def on_gallery(self, fid, zid, index):
        """A preview in the gallery was clicked: show that diagram, leaving the gallery as it is."""
        shown = _with_crop(self._db().diagrams(fid) if fid else [])
        did = shown[index].id if 0 <= index < len(shown) else None
        views = self.views(fid, zid, did)
        return tuple(v for name, v in zip(self.VIEWS, views) if name != "diag_gallery")

    def on_interpret(self, fid, did, vlm_name, zid, progress):
        """Ask the chosen VLM to interpret the diagram's crop and update the consensus."""
        from .vlm.registry import VLMRegistry

        if not did or not vlm_name:
            return self._hint("Pick a diagram and a VLM.", len(self.VIEWS))
        db = self._db()
        vlm = VLMRegistry(db.config).get(vlm_name)
        if vlm is None:
            return self._hint(f"{vlm_name} is not available", len(self.VIEWS))
        progress(0.2, desc=f"Asking {vlm_name}")
        db.interpret_diagram_with_vlm(fid, did, vlm)
        return self.views(fid, zid, did)

    def on_human(self, fid, did, egif, zid):
        """Save a person's interpretation of the diagram: it confirms the consensus."""
        if not did or not egif.strip():
            return self._hint("Pick a diagram and type its interpretation in EGIF.", len(self.VIEWS) + 1)
        self._db().add_human_interpretation(fid, did, egif)
        return (*self.views(fid, zid, did), "")


def _crop(db: DrawingDB, doc: TextZoneDoc | DiagramDoc | None) -> np.ndarray | None:
    """A zone's or diagram's stored crop as RGB, or None when there is nothing to show."""
    if doc is None or doc.crop is None:
        return None
    return db.blobs.get_image(doc.crop.blob)[:, :, ::-1]


def _with_crop(diagrams: list[DiagramDoc]) -> list[DiagramDoc]:
    """The diagrams that have a stored crop, in file order: the ones the gallery shows."""
    return [d for d in diagrams if d.crop is not None]


def _gallery(db: DrawingDB, diagrams: list[DiagramDoc]) -> list[tuple[np.ndarray, str]]:
    """The gallery's previews: one (crop, caption) per diagram. Nothing is pre-selected, so the
    gallery opens as a grid of previews; clicking one enlarges it and shows its details below."""
    return [(_crop(db, d), _caption(d)) for d in _with_crop(diagrams)]


def _caption(d: DiagramDoc) -> str:
    """A preview's caption: the diagram's label and how far the tools agree on it."""
    status = STATUS_TEXT.get(d.consensus.status, d.consensus.status) if d.consensus.status else ""
    return f"{d.label or d.id}" + (f" · {status}" if status else "")


def _reading_message(zone: TextZoneDoc) -> str:
    """What to tell the user once a zone has been read."""
    if zone.consensus.status == "no_answer":
        return f"Zone stored and read by {len(zone.readings)} engine(s), but none returned any text: type it below, or try other engines."
    return f"Zone read: {STATUS_TEXT.get(zone.consensus.status, zone.consensus.status)} `{zone.consensus.value}`"


def _id_of(doc) -> str | None:
    """A document's id, or None when there is no document."""
    return doc.id if doc else None

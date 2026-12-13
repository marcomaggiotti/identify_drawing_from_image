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

STATUS_COLOURS = {  # BGR: confirmed / consensus green, weak orange, none grey
    "confirmed": (60, 150, 40),
    "consensus": (60, 170, 60),
    "best_effort": (0, 140, 255),
    "single": (0, 165, 255),
    "disputed": (0, 90, 230),
    "no_answer": (150, 80, 160),  # purple: not read yet
}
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
    if not file_id:
        return None
    f = db.get_file(file_id)
    if f is None:
        return None
    img = db.page_image(f).copy()
    t = max(1, round(max(img.shape[:2]) / 900))
    for d in db.diagrams(file_id):
        x0, y0, x1, y1 = (int(v) for v in d.bbox)
        cv2.rectangle(img, (x0, y0), (x1, y1), (200, 110, 30), 3 * t if d.id == focus else 2 * t)
        cv2.putText(img, d.label or "D", (x0 + 3, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (200, 110, 30), t)
    for z in db.zones(file_id):
        x0, y0, x1, y1 = (int(v) for v in z.bbox)
        cv2.rectangle(img, (x0, y0), (x1, y1), STATUS_COLOURS.get(z.consensus.status, (150, 80, 160)), 3 * t if z.id == focus else 2 * t)
    if box:
        x0, y0, x1, y1 = (int(v) for v in box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 230), 2 * t)
    if pending:
        cv2.circle(img, (int(pending[0][0]), int(pending[0][1])), 4 * t, (0, 0, 230), -1)
    return img[:, :, ::-1]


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
        f"**Consensus:** {STATUS_TEXT.get(c.status, c.status)} — {_code(c.value, '(none)')} (agreement {c.agreement:.0%}"
        + (f", supported by {', '.join(c.supporters)}" if c.supporters else "") + ")",
        f"Zone `{z.id}` · {z.kind} · box {[int(v) for v in z.bbox]} on the page, {[int(v) for v in (z.bboxOriginal or [])]} on the original scan"
        + (" · part of a diagram" if z.diagramId else ""),
        "",
        "| tool | reading | confidence | origin | agrees |",
        "|---|---|---|---|---|",
    ]
    for r in z.readings:
        text = f"⚠️ {_cell(r.error)}" if r.error else _code(r.text, "(empty)")
        conf = "" if r.confidence is None else f"{r.confidence:.2f}"
        lines.append(f"| {r.tool} | {text} | {conf} | {r.origin} | {'✓' if r.tool in c.supporters else ''} |")
    if not z.readings:
        lines.append("| — | not read yet | | | |")
    return "\n".join(lines)


def diagram_markdown(db: DrawingDB, d: DiagramDoc | None) -> str:
    """A diagram's consensus, its own text zones and every tool's interpretation, as Markdown."""
    if d is None:
        return "No diagram on this file yet: analyse it in the Analyse tab (with 'Crop each diagram')."
    c = d.consensus
    zones = [db.get_zone(d.fileId, zid) for zid in d.textZoneIds if db.store.read(zid, d.fileId)]
    lines = [
        f"**Consensus:** {STATUS_TEXT.get(c.status, c.status)} (agreement {c.agreement:.0%}"
        + (f", supported by {', '.join(c.supporters)}" if c.supporters else "") + ")",
        f"\n```\n{c.value or '(no interpretation)'}\n```",
    ]
    if c.details.get("fol"):
        lines.append(f"First-order logic: `{c.details['fol']}`")
    lines.append(f"\n**Its text** ({len(zones)} zone(s)): " + (", ".join(f"`{z.consensus.value or '?'}`" for z in zones) or "none"))
    lines += ["", "| tool | EGIF | structure | found | note |", "|---|---|---|---|---|"]
    for i in d.interpretations:
        if i.error:
            lines.append(f"| {i.tool} | ⚠️ {_cell(i.error[:120])} | | | |")
            continue
        found = ", ".join(f"{v} {k}" for k, v in i.counts.items() if v)
        mark = " ✓" if i.tool in c.supporters else ""
        lines.append(f"| {i.tool}{mark} | {_code(i.egif)} | {_code(i.structure)} | {found} | {_cell(i.note)} |")
    return "\n".join(lines)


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
    db0 = open_db(config_path)
    url = db0.config.database.url
    with gr.Tab("Database") as tab:
        gr.Markdown(
            "### Drawings database\n"
            f"Every analysed page is stored here (`{html.escape(url)}`, images in `{html.escape(db0.config.database.blobs)}`) "
            "with its **diagrams** and **text zones**. Each diagram keeps the interpretation of every tool and each zone the "
            "reading of every engine; the **consensus** is recomputed whenever one is added. The documents are shaped for "
            "**Azure Cosmos DB** (partition key `/fileId`): `drawid db push` copies them there."
        )
        file_id = gr.State(None)
        points = gr.State([])
        box = gr.State(None)
        zone_id = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                files_dd = gr.Dropdown(file_choices(db0), label="File", value=None)
                refresh = gr.Button("↻ Refresh the list")
                add = gr.File(label="Add a page (stored without analysis; use the Analyse tab to find its diagrams)", file_types=["image"], type="filepath")
                info = gr.Markdown(f"{db0.stats()}")
                export = gr.Button("Export for Azure Cosmos DB (JSONL)")
                export_file = gr.File(label="Export", interactive=False, visible=False)
            with gr.Column(scale=3):
                page = gr.Image(label="Page: click two opposite corners to select a text zone", interactive=False, height=560)
                sel = gr.Markdown("No zone selected.")
                with gr.Row():
                    engines = gr.Dropdown(engine_choices(db0), multiselect=True, label="Engines (empty = consensus.engines from the config)", scale=3)
                    read_all = gr.Checkbox(label="Ask every engine (no early stop)", value=False, scale=1)
                    process = gr.Button("Process the selected text", variant="primary", scale=1)
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Text zone")
                zones_dd = gr.Dropdown([], label="Text zones of this file")
                zone_img = gr.Image(label="Zone", interactive=False, height=110)
                zone_md = gr.Markdown(zone_markdown(None))
                with gr.Row():
                    correction = gr.Textbox(label="Your reading of this zone", scale=3)
                    save_corr = gr.Button("Save my reading", scale=1)
                with gr.Row():
                    reread = gr.Button("Read this zone again")
                    delete_zone = gr.Button("Delete this zone", variant="stop")
            with gr.Column():
                gr.Markdown("#### Diagram")
                diag_dd = gr.Dropdown([], label="Diagrams of this file")
                diag_img = gr.Image(label="Diagram", interactive=False, height=240)
                diag_md = gr.Markdown(diagram_markdown(db0, None))
                with gr.Row():
                    vlm_dd = gr.Dropdown(vlm_choices(db0), label="VLM", scale=2)
                    interpret = gr.Button("Interpret the diagram with this VLM", scale=2)
                with gr.Row():
                    human = gr.Textbox(label="Your interpretation (EGIF), e.g. ~[ (man x) ~[ (mortal x) ] ]", scale=3)
                    save_human = gr.Button("Save my interpretation", scale=1)

        # ---------------------------------------------------------------- handlers
        def views(fid, zid=None, did=None, pts=None, bx=None):
            """Everything that shows one file: page, zone list, zone details, diagram list and details."""
            db = open_db(config_path)
            zs = db.zones(fid) if fid else []
            ds = db.diagrams(fid) if fid else []
            z = next((x for x in zs if x.id == zid), None)
            d = next((x for x in ds if x.id == did), None) or (ds[0] if ds else None)
            return (
                render_page(db, fid, pts, bx, (z.id if z else None) or (d.id if d else None)),
                gr.update(choices=[(zone_label(x), x.id) for x in zs], value=z.id if z else None),
                None if z is None or z.crop is None else db.blobs.get_image(z.crop.blob)[:, :, ::-1],
                zone_markdown(z),
                gr.update(choices=[(x.label or x.id, x.id) for x in ds], value=d.id if d else None),
                None if d is None or d.crop is None else db.blobs.get_image(d.crop.blob)[:, :, ::-1],
                diagram_markdown(db, d) if fid else diagram_markdown(db, None),
            )

        view_out = [page, zones_dd, zone_img, zone_md, diag_dd, diag_img, diag_md]

        def on_file(fid):
            """A file was picked: show it, clear any selection."""
            return (fid, [], None, None, *views(fid), "No zone selected.")

        def on_refresh():
            """Re-read the file list and the counts (after an analysis in the Analyse tab)."""
            db = open_db(config_path)
            return gr.update(choices=file_choices(db)), f"{db.stats()}"

        def on_add(path):
            """Store an uploaded page and select it."""
            if not path:
                return gr.update(), None, f"{open_db(config_path).stats()}"
            db = open_db(config_path)
            f = db.add_file(path)
            return gr.update(choices=file_choices(db), value=f.id), f.id, f"{db.stats()}"

        def on_click(fid, pts, did, evt: gr.SelectData):
            """A click on the page: first corner, or second corner (the zone is then selected)."""
            if not fid:
                return pts, None, gr.update(), "Pick a file first."
            pts, bx = click(pts, (float(evt.index[0]), float(evt.index[1])))
            db = open_db(config_path)
            msg = "First corner set: click the opposite corner." if bx is None else f"Selected zone {[int(v) for v in bx]}: press **Process the selected text**."
            return pts, bx, render_page(db, fid, pts, bx, did), msg

        def on_process(fid, bx, eng, every, did, progress=gr.Progress()):
            """Store the selected zone and read it with the engines (local-first cascade)."""
            if not fid or not bx:
                raise gr.Error("Select a zone first: click two opposite corners on the page.")
            db = open_db(config_path)
            zone = db.add_text_zone(fid, bx)
            progress(0.2, desc="Reading the zone")
            try:
                zone = db.process_text_zone(fid, zone.id, selection=eng or None, read_all=bool(every))
                if zone.consensus.status == "no_answer":
                    msg = f"Zone stored and read by {len(zone.readings)} engine(s), but none returned any text: type it below, or try other engines."
                else:
                    msg = f"Zone read: {STATUS_TEXT.get(zone.consensus.status, zone.consensus.status)} `{zone.consensus.value}`"
            except NoEngineAvailable as e:
                msg = f"Zone stored but not read: {e}. Install Tesseract or start a VLM, then press 'Read this zone again'."
            return (zone.id, [], None, *views(fid, zone.id, did), msg)

        def on_zone(fid, zid, did):
            """A zone was picked in the list: show it (the diagram shown stays the same)."""
            return (zid, *views(fid, zid, did))

        def on_reread(fid, zid, eng, every, did):
            """Read the chosen zone again (e.g. after installing another engine)."""
            if not zid:
                raise gr.Error("Pick a text zone first.")
            db = open_db(config_path)
            try:
                db.process_text_zone(fid, zid, selection=eng or None, read_all=bool(every))
            except NoEngineAvailable as e:
                raise gr.Error(str(e))
            return views(fid, zid, did)

        def on_correct(fid, zid, text, did):
            """Save a person's reading: it confirms the zone's consensus."""
            if not zid or not text.strip():
                raise gr.Error("Pick a zone and type what it says.")
            open_db(config_path).correct_text(fid, zid, text)
            return (*views(fid, zid, did), "")

        def on_delete_zone(fid, zid):
            """Delete the chosen zone."""
            if zid:
                open_db(config_path).delete_zone(fid, zid)
            return (None, *views(fid))

        def on_diagram(fid, did, zid):
            """A diagram was picked: show its crop, text and interpretations (the zone shown stays)."""
            return views(fid, zid, did)

        def on_interpret(fid, did, vlm_name, zid, progress=gr.Progress()):
            """Ask the chosen VLM to interpret the diagram's crop and update the consensus."""
            from .vlm.registry import VLMRegistry

            if not did or not vlm_name:
                raise gr.Error("Pick a diagram and a VLM.")
            db = open_db(config_path)
            vlm = VLMRegistry(db.config).get(vlm_name)
            if vlm is None:
                raise gr.Error(f"{vlm_name} is not available")
            progress(0.2, desc=f"Asking {vlm_name}")
            db.interpret_diagram_with_vlm(fid, did, vlm)
            return views(fid, zid, did)

        def on_human(fid, did, egif, zid):
            """Save a person's interpretation of the diagram: it confirms the consensus."""
            if not did or not egif.strip():
                raise gr.Error("Pick a diagram and type its interpretation in EGIF.")
            open_db(config_path).add_human_interpretation(fid, did, egif)
            return (*views(fid, zid, did), "")

        def on_export():
            """Write every document to a JSONL file (Cosmos DB import format) and offer it for download."""
            import tempfile
            from pathlib import Path

            from .db import export_jsonl

            p = Path(tempfile.gettempdir()) / "drawings_cosmos_export.jsonl"
            n = export_jsonl(open_db(config_path).store, p)
            return gr.update(value=str(p), visible=True, label=f"Export: {n} document(s)")

        on_click.__annotations__["evt"] = gr.SelectData  # gradio finds the click data by this annotation
        files_dd.change(on_file, files_dd, [file_id, points, box, zone_id, *view_out, sel])
        refresh.click(on_refresh, None, [files_dd, info])
        tab.select(on_refresh, None, [files_dd, info])
        add.upload(on_add, add, [files_dd, file_id, info])
        page.select(on_click, [file_id, points, diag_dd], [points, box, page, sel])
        process.click(on_process, [file_id, box, engines, read_all, diag_dd], [zone_id, points, box, *view_out, sel])
        zones_dd.input(on_zone, [file_id, zones_dd, diag_dd], [zone_id, *view_out])
        reread.click(on_reread, [file_id, zone_id, engines, read_all, diag_dd], view_out)
        save_corr.click(on_correct, [file_id, zone_id, correction, diag_dd], [*view_out, correction])
        delete_zone.click(on_delete_zone, [file_id, zone_id], [zone_id, *view_out])
        diag_dd.input(on_diagram, [file_id, diag_dd, zone_id], view_out)
        interpret.click(on_interpret, [file_id, diag_dd, vlm_dd, zone_id], view_out)
        save_human.click(on_human, [file_id, diag_dd, human, zone_id], [*view_out, human])
        export.click(on_export, None, export_file)
    return tab

"""Benchmark tab: pick a segment of a page, transcribe it with every available engine
(VLMs, local OCRs, image variants), check the readings against a reference and
compare them all in one view; or run the local-first consensus cascade.

The callbacks are plain functions (RGB numpy in, data out) so they can be tested
without a browser; :func:`build_benchmark_tab` wires them into Gradio.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import html
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import AppConfig, ConsensusConfig, load_config
from .transcription import TIER_NAMES, VARIANTS, all_engines, crop_segment, make_variants, select_engines
from .transcription.bench import (
    COLUMNS,
    BenchRow,
    consensus_of_rows,
    rows_to_csv,
    rows_to_json,
    run_segment_benchmark,
    score_rows,
    sort_rows,
)
from .transcription.consensus import ConsensusCascade, ConsensusResult, rank_engines
from .transcription.corrections import load_manifest, save_correction
from .transcription.metrics import cer, diff_html
from .ui_components import Components

Box = tuple[float, float, float, float]
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "images"


# ----------------------------------------------------------------- page / segment
def full_box(rgb: np.ndarray | None) -> Box:
    """The box covering the whole image (all zeros when there is no image)."""
    if rgb is None:
        return (0, 0, 0, 0)
    h, w = rgb.shape[:2]
    return (0, 0, w, h)


def clean_box(rgb: np.ndarray | None, box) -> Box | None:
    """``box`` as floats, ordered and clipped to the image; None when it is missing or under 2 px wide or tall.

    The coordinates come from number fields the user may have left empty or half typed, so
    anything that is not a number makes the whole box missing rather than an error.
    """
    if rgb is None or box is None:
        return None
    try:
        x0, y0, x1, y1 = (float(v or 0) for v in box)
    except (TypeError, ValueError):
        return None
    h, w = rgb.shape[:2]
    x0, x1 = sorted((min(max(0, x0), w), min(max(0, x1), w)))
    y0, y1 = sorted((min(max(0, y0), h), min(max(0, y1), h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return (x0, y0, x1, y1)


def render_page(rgb: np.ndarray | None, box: Box | None, regions: dict | None = None, pending: tuple | None = None) -> np.ndarray | None:
    """The page with detected regions (thin green), the selected segment (thick red) and a pending first click."""
    if rgb is None:
        return None
    out = np.ascontiguousarray(rgb.copy())
    t = max(2, int(round(max(out.shape[:2]) / 500)))
    for r in (regions or {}).values():
        x0, y0, x1, y1 = (int(round(v)) for v in r["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), (40, 160, 40), max(1, t - 1))
    if box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (230, 30, 30), t + 1)
    if pending is not None:
        cv2.drawMarker(out, (int(pending[0]), int(pending[1])), (230, 30, 30), cv2.MARKER_CROSS, 8 * t, t + 1)
    return out


def segment(rgb: np.ndarray | None, box: Box | None, rotation: int = 0, pad: int = 4) -> np.ndarray | None:
    """Cropped (and rotated) segment, RGB."""
    if rgb is None:
        return None
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    return crop_segment(bgr, box, int(pad or 0), int(rotation or 0))[:, :, ::-1]


def variant_gallery(seg_rgb: np.ndarray | None) -> list[tuple[np.ndarray, str]]:
    """Every image variant of the segment (original, binarised, ...) with its name, for the gallery."""
    if seg_rgb is None:
        return []
    v = make_variants(np.ascontiguousarray(seg_rgb[:, :, ::-1]))
    return [(img[:, :, ::-1], name) for name, img in v.items()]


def click(rgb: np.ndarray | None, points: list, xy: tuple[float, float]) -> tuple[list, Box | None]:
    """Two clicks define a box; a third click starts a new one."""
    pts = list(points or [])
    if len(pts) >= 2:
        pts = []
    pts.append((float(xy[0]), float(xy[1])))
    if len(pts) == 2:
        (ax, ay), (bx, by) = pts
        return pts, clean_box(rgb, (ax, ay, bx, by))
    return pts, None


def detect_regions(rgb: np.ndarray | None, config_path: str | None = None) -> tuple[dict[str, dict], int]:
    """Text regions found by the classical pipeline, in the uploaded image's coordinates."""
    if rgb is None:
        return {}, 0
    from .agents import Orchestrator
    from .evaluation import map_to_original

    cfg = load_config(config_path, {"default_vlm": "none", "verifier": {"enabled": False}, "vlm_analyst": {"enabled": False}, "text": {"ocr": "none"}})
    res = Orchestrator(cfg).analyze(np.ascontiguousarray(rgb[:, :, ::-1]), source="benchmark")
    g = map_to_original(res.graph)
    rot = int(res.graph.image.rotation or 0)
    out: dict[str, dict] = {}
    for t in g.texts:
        x0, y0, x1, y1 = t.bbox.xyxy
        where = f"inside {t.inside_shape_id}" if t.inside_shape_id else (f"near {t.near_shape_ids[0]}" if t.near_shape_ids else t.placement.value)
        label = f"{t.id} · {where} · {int(x1 - x0)}×{int(y1 - y0)} px"
        out[label] = {"box": (x0, y0, x1, y1), "rotation": rot, "text_id": t.id}
    return out, rot


# ----------------------------------------------------------------- engines
def engine_catalogue(config: AppConfig, custom_specs: str = "") -> list[dict[str, Any]]:
    """Every configured engine (plus the extra VLM specs typed by the user), ranked local -> cloud."""
    specs = [s.strip() for s in (custom_specs or "").split(",") if s.strip()]
    return [e.info() for e in rank_engines(all_engines(config, extra_specs=specs))]


def engine_choices(infos: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Checkbox entries for the engines that can run (ready now, or after downloading weights)."""
    out = []
    for i in infos:
        if not i["available"]:
            continue
        mark = "✓" if i["ready"] else "↓"
        note = "" if i["ready"] else " (downloads weights)"
        out.append((f"{mark} {i['id']} · {TIER_NAMES[i['tier']]}{note}", i["id"]))
    return out


def unavailable_markdown(infos: list[dict[str, Any]]) -> str:
    """A table of the engines that cannot run here, with how to enable each one."""
    rows = [i for i in infos if not i["available"]]
    if not rows:
        return "Every configured engine is available."
    lines = ["| engine | tier | how to enable |", "|---|---|---|"]
    lines += [f"| `{i['id']}` | {TIER_NAMES[i['tier']]} | {html.escape(i['status'])} |" for i in rows]
    return "\n".join(lines)


def preset(infos: list[dict[str, Any]], which: str) -> list[str]:
    """Engine ids for a preset button: "ready", "local" (ready and on this machine), "all" available, or none."""
    if which == "ready":
        return [i["id"] for i in infos if i["ready"]]
    if which == "local":
        return [i["id"] for i in infos if i["ready"] and i["local"]]
    if which == "all":
        return [i["id"] for i in infos if i["available"]]
    return []


def resolve(config: AppConfig, engine_ids: list[str], custom_specs: str = ""):
    """The engines to run: the ticked ones plus one VLM engine per extra spec typed by the user."""
    specs = [s.strip() for s in (custom_specs or "").split(",") if s.strip()]
    wanted = list(engine_ids or []) + [f"vlm:{s}" for s in specs]
    return select_engines(config, wanted, extra_specs=specs)


def consensus_params(min_agree=2, agreement=0.6, similarity=0.85, case_sensitive=True, allow_remote=True, per_engine=False) -> ConsensusConfig:
    """The consensus settings from the tab's sliders and checkboxes, converted to their proper types."""
    return ConsensusConfig(
        min_agree=int(min_agree),
        agreement=float(agreement),
        similarity=float(similarity),
        case_sensitive=bool(case_sensitive),
        allow_remote=bool(allow_remote),
        per_engine=bool(per_engine),
    )


# ----------------------------------------------------------------- runs
def compare(config: AppConfig, seg_rgb: np.ndarray, engine_ids: list[str], custom_specs: str, variants: list[str], reference: str, params: ConsensusConfig):
    """Run every chosen engine on every image variant of the segment; score the readings and vote.

    Returns ``(rows, consensus, selection)``; rows and consensus are empty when no engine can run.
    """
    sel = resolve(config, engine_ids, custom_specs)
    if not sel.engines:
        return [], None, sel
    bgr = np.ascontiguousarray(seg_rgb[:, :, ::-1])
    rows = run_segment_benchmark(bgr, sel.engines, variants or ["original"], reference or None, case_sensitive=params.case_sensitive)
    rows = score_rows(rows, reference or None, params.case_sensitive, params)
    return rows, consensus_of_rows(rows, params), sel


def cascade(config: AppConfig, seg_rgb: np.ndarray, engine_ids: list[str], custom_specs: str, params: ConsensusConfig):
    """Run the local-first consensus cascade on the segment.

    Returns ``(result, selection, plan)``: the plan lists the engines in the order they would be asked.
    """
    sel = resolve(config, engine_ids, custom_specs)
    if not sel.engines:
        return None, sel, []
    casc = ConsensusCascade(sel.engines, params)
    return casc.run(np.ascontiguousarray(seg_rgb[:, :, ::-1])), sel, casc.describe()


def rows_from_cascade(res: ConsensusResult, reference: str | None, params: ConsensusConfig) -> list[BenchRow]:
    """The cascade's votes as benchmark rows, scored against the reference, for the shared table views."""
    rows = [
        BenchRow(v.engine_id, v.label, "vlm" if v.engine_id.startswith("vlm:") else "ocr", v.local, v.tier, v.weight, v.variant, v.text, v.confidence, v.crossed_out, v.seconds, v.error)
        for v in res.votes
    ]
    return score_rows(rows, reference or None, params.case_sensitive, params)


# ----------------------------------------------------------------- presentation
def table(rows: list[BenchRow], sort_by: str = "auto") -> list[list]:
    """The rows as plain lists for the raw-table view, in the chosen order."""
    return [r.as_row() for r in sort_rows(rows, sort_by)]


def summary_markdown(rows: list[BenchRow], cons: ConsensusResult | None, reference: str | None, sel=None) -> str:
    """A few lines on a comparison: how many readings, the best one against the reference, the consensus."""
    if not rows:
        return _nothing_ran(sel)
    ok = [r for r in rows if r.error is None]
    lines = [f"**{len(rows)} reading(s)** from {len({r.engine_id for r in rows})} engine(s), {len(rows) - len(ok)} failed."]
    if reference:
        lines += _best_reading(ok)
    if cons is not None and cons.status != "no_answer":
        lines += _consensus_lines(cons, reference)
    if sel is not None and sel.unavailable:
        lines.append("Skipped (not available): " + ", ".join(f"`{k}` ({v})" for k, v in sel.unavailable.items()))
    return "\n\n".join(lines)


def _nothing_ran(sel) -> str:
    """Why no engine could run: the unavailable ones with their reason, and any unknown ids."""
    msg = "No engine could run."
    if sel is not None and (sel.unavailable or sel.unknown):
        msg += " " + "; ".join(f"`{k}`: {v}" for k, v in sel.unavailable.items())
        if sel.unknown:
            msg += f"; unknown: {sel.unknown}"
    return msg


def _best_reading(ok: list[BenchRow]) -> list[str]:
    """The reading closest to the reference (lowest CER), and how many matched it exactly."""
    best = min((r for r in ok if r.cer is not None), key=lambda r: r.cer, default=None)
    if best is None:
        return []
    exact = [r for r in ok if r.exact]
    return [f"Best against the reference: **{best.engine_id}** ({best.variant}) with CER {best.cer:.3f}" + (f"; {len(exact)} exact match(es)." if exact else ".")]


def _consensus_lines(cons: ConsensusResult, reference: str | None) -> list[str]:
    """The engines' consensus, how strongly they agree and, with a reference, its error rate."""
    tag = "✅ consensus" if cons.status == "consensus" else "⚠️ best effort (engines disagree)"
    lines = [f"{tag}: **{html.escape(cons.text)}** — agreement {cons.agreement:.0%}, {cons.independent} independent engine(s)."]
    if reference:
        lines.append(f"Consensus vs reference: CER {cer(reference, cons.text):.3f}")
    return lines


TH_STYLE = "padding:4px 8px;text-align:left;border-bottom:2px solid #ccc;white-space:nowrap"
TD_STYLE = "padding:4px 8px;border-bottom:1px solid #eee;vertical-align:top"
DIFF_COLUMNS = ["engine", "tier", "variant", "reading", "CER", "agree", "conf", "sec"]


def diff_panel(rows: list[BenchRow], target: str, label: str, sort_by: str = "auto") -> str:
    """One table with every reading: diff-highlighted against the target, scores, status."""
    if not rows:
        return ""
    head = (
        f"<p style='margin:6px 0'>Readings compared with the <b>{html.escape(label)}</b> "
        f"<code style='font-size:15px'>{html.escape(target) or '(empty)'}</code> — "
        "<del style='background:#fdd;color:#a00'>missing</del> <ins style='background:#dfd;color:#060;text-decoration:none'>extra</ins>; "
        "green rows support the consensus.</p>"
    )
    trs = [_diff_row(r, target) for r in sort_rows(rows, sort_by)]
    header = "".join(f"<th style='{TH_STYLE}'>{c}</th>" for c in DIFF_COLUMNS)
    return head + f"<div style='overflow-x:auto'><table style='border-collapse:collapse;width:100%'><tr>{header}</tr>{''.join(trs)}</table></div>"


def _diff_row(r: BenchRow, target: str) -> str:
    """One reading as an HTML table row: green when it supports the consensus."""
    td = TD_STYLE
    bg = "#eef8ee" if r.in_consensus else "transparent"
    where = "🖥" if r.local else "☁"
    return (
        f"<tr style='background:{bg}'>"
        f"<td style='{td};white-space:nowrap'><code>{html.escape(r.engine_id)}</code></td>"
        f"<td style='{td};white-space:nowrap'>{where} {TIER_NAMES[r.tier]}</td>"
        f"<td style='{td}'>{html.escape(r.variant)}</td>"
        f"<td style='{td};font-family:monospace;font-size:15px'>{_diff_body(r, target)}</td>"
        f"<td style='{td}'>{_number(r.cer, 3)}</td><td style='{td}'>{_number(r.agreement)}</td>"
        f"<td style='{td}'>{_number(r.confidence)}</td><td style='{td}'>{_number(r.seconds, 1)}</td></tr>"
    )


def _diff_body(r: BenchRow, target: str) -> str:
    """The reading itself: its error, its differences from the target, or the plain text."""
    if r.error:
        return f"<span style='color:#a00'>error: {html.escape(r.error)}</span>"
    if target:
        return diff_html(target, r.text)
    return html.escape(r.text) or "<span style='color:#888'>(empty)</span>"


def _number(v: float | None, digits: int = 2) -> str:
    """A score with a fixed number of decimals, or nothing when it is unknown."""
    return "" if v is None else f"{v:.{digits}f}"


CASCADE_STATUS = {"consensus": "✅ consensus", "best_effort": "⚠️ best effort", "no_answer": "❌ no answer"}
MAX_CASCADE_READING_CHARS = 80


def cascade_markdown(res: ConsensusResult | None, plan_lines: list[str], sel=None) -> str:
    """The cascade's answer, its escalation plan (ticking the engines it asked) and one row per vote."""
    if res is None:
        return _no_engine_note(sel)
    tag = CASCADE_STATUS[res.status]
    asked = [v.engine_id for v in res.votes]
    out = [
        f"### Consensus cascade: {tag}",
        f"**{html.escape(res.text) or '(empty)'}** — agreement {res.agreement:.0%}, {res.independent} independent engine(s) agree; "
        f"{res.calls} call(s) ({res.remote_calls} remote), {len(res.skipped)} engine(s) not needed, {res.seconds:.1f} s.",
        "",
        "Escalation plan (local first, then by size and price):",
        "",
        *[f"{'✔' if any(e in ln for e in asked) else '·'} {ln}" for ln in plan_lines],
        "",
        "| step | engine | tier | reading | conf | agrees | s |",
        "|---|---|---|---|---|---|---|",
    ]
    out += [_vote_row(i, v) for i, v in enumerate(res.votes, 1)]
    if res.skipped:
        out += ["", "Not needed: " + ", ".join(f"`{s}`" for s in res.skipped)]
    return "\n".join(out)


def _no_engine_note(sel) -> str:
    """Why the cascade has no answer: no engine could run, and why each one asked for could not."""
    extra = ""
    if sel is not None and sel.unavailable:
        extra = " " + "; ".join(f"`{k}`: {v}" for k, v in sel.unavailable.items())
    return "No engine could run." + extra


def _vote_row(step: int, v) -> str:
    """One step of the cascade as a table row: the engine, its reading (or error) and whether it agrees."""
    reading = f"error: {v.error}" if v.error else (v.text or "(empty)")
    return (
        f"| {step} | `{v.engine_id}` | {TIER_NAMES[v.tier]} | {html.escape(reading)[:MAX_CASCADE_READING_CHARS]} "
        f"| {_number(v.confidence)} | {'✔' if v.agrees else ''} | {v.seconds:.2f} |"
    )


def export(rows: list[BenchRow], cons: ConsensusResult | None, casc: ConsensusResult | None, reference: str | None, box) -> list[str]:
    """Write the readings as JSON (with the votes and the segment's box) and CSV; returns both paths."""
    d = Path(tempfile.mkdtemp(prefix="drawid_bench_"))
    (d / "transcriptions.json").write_text(rows_to_json(rows, cons, casc, reference, list(box) if box else None), encoding="utf-8")
    (d / "transcriptions.csv").write_text(rows_to_csv(rows), encoding="utf-8")
    return [str(d / "transcriptions.json"), str(d / "transcriptions.csv")]


def load_synthetic_sample(dataset_dir: str, split: str = "val", index: int = 0) -> tuple[np.ndarray | None, str, str]:
    """(RGB crop, reference text, message) from the OCR crops of ``drawid synth``."""
    tsv = Path(dataset_dir) / "ocr" / f"{split}.tsv"
    if not tsv.exists():
        return None, "", f"not found: {tsv} (generate one with `drawid synth --out {dataset_dir}`)"
    rows = [ln.rstrip("\n").split("\t") for ln in tsv.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    if not rows:
        return None, "", f"{tsv} is empty"
    i = int(index or 0) % len(rows)
    img = cv2.imread(str(Path(dataset_dir) / "ocr" / rows[i][0]))
    if img is None:
        return None, "", f"cannot read {rows[i][0]}"
    return img[:, :, ::-1].copy(), rows[i][1], f"sample {i + 1}/{len(rows)}: `{rows[i][0]}`"


def list_examples() -> list[str]:
    """The example pages shipped with the project (file names)."""
    if not EXAMPLES_DIR.is_dir():
        return []
    return sorted(p.name for p in EXAMPLES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


def load_example(name: str) -> np.ndarray | None:
    """An example page as RGB, read like any upload (EXIF rotation applied)."""
    if not name:
        return None
    from .vision.image_utils import load_image

    return load_image(str(EXAMPLES_DIR / name))[:, :, ::-1].copy()


# ----------------------------------------------------------------- gradio wiring
INTRO = (
    "### Transcription benchmark\n"
    "Select a segment of a page, transcribe it with every engine you tick (VLMs, local OCR, image variants), "
    "check the readings against a reference and compare them all here. "
    "**Consensus cascade** runs the engines from local/small to cloud/expensive and stops as soon as they agree."
)
DEFAULT_PAD = 4
SEGMENT_INPUTS = ("orig", "x0", "y0", "x1", "y1", "rot", "pad")
CONSENSUS_INPUTS = ("min_agree", "agreement", "simil", "case_cb", "remote_cb", "per_engine_cb")
COORDS = ("x0", "y0", "x1", "y1")
PAGE_VIEWS = ("page", "seg_view", "gal")
RESULT_VIEWS = ("result_table", "summary", "diff_view", "rows_state", "files")


@dataclass
class _Segment:
    """The page and the part of it the user selected: the box's corners, the turn and the padding.

    The corners are the raw values of the four number fields, so they may be missing or
    reversed; :attr:`box` cleans them up.
    """

    image: np.ndarray | None
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    rotation: int = 0
    pad: int = DEFAULT_PAD

    @property
    def box(self) -> Box | None:
        """The selected box, ordered and clipped to the page; None when nothing usable is selected."""
        return clean_box(self.image, (self.x0, self.y0, self.x1, self.y1))

    @property
    def corners(self) -> tuple:
        """The four corner fields, in the order the number boxes show them."""
        return self.x0, self.y0, self.x1, self.y1

    def crop(self) -> tuple[Box, np.ndarray]:
        """The selected box (whole image when unset) and its upright, padded crop."""
        box = self.box or full_box(self.image)
        return box, segment(self.image, box, self.rotation, self.pad)

    def view(self, regions: dict | None, points: list | None = None) -> tuple:
        """The page with the selection drawn on it, the selected crop and its image variants."""
        box = self.box
        pending = points[0] if points and len(points) == 1 else None
        crop = segment(self.image, box, self.rotation, self.pad) if self.image is not None else None
        return render_page(self.image, box, regions, pending), crop, variant_gallery(crop)


class _Form:
    """One event's input values, read by component name instead of by position.

    Gradio passes the values of a *set* of input components as one dict keyed by component;
    this looks them up through the tab's component bag, so a handler can ask for
    ``form["reference"]`` or ``form.segment()`` instead of taking nineteen arguments.
    """

    def __init__(self, ui: Components, values: dict):
        """Keep the tab's components and the values Gradio sent."""
        self._ui, self._values = ui, values

    def __getitem__(self, name: str):
        """The value of the component called ``name`` (None when it was not an input of this event)."""
        return self._values.get(getattr(self._ui, name))

    def segment(self) -> _Segment:
        """The page and the selection made on it."""
        return _Segment(*(self[n] for n in SEGMENT_INPUTS))

    def consensus(self) -> ConsensusConfig:
        """The consensus settings chosen in the tab."""
        return consensus_params(*(self[n] for n in CONSENSUS_INPUTS))


@contextmanager
def _tracking(bar, label: str, total: int | None):
    """Progress bar for the engines / VLMs of one benchmark run (no bar outside the UI)."""
    if bar is None:
        yield
        return
    from .progress import listening
    from .ui_progress import ProgressTracker

    tracker = ProgressTracker(bar, label, total or None)
    with tracker, listening(tracker):
        yield


def _preset_of(which: str):
    """The handler of one preset button: tick the engines of that preset."""
    return lambda infos: preset(infos, which)


def _compared_with(reference: str | None, answer: str, answer_label: str) -> tuple[str, str]:
    """What the readings are diffed against: the reference when typed, else the engines' own answer."""
    return (reference, "reference") if reference else (answer, answer_label)


def _rows_state(rows: list[BenchRow]) -> list[dict]:
    """The rows as plain dicts, kept in the tab's state for re-scoring and saving corrections."""
    return [r.__dict__ for r in rows]


def build_benchmark_tab(gr, config_path: str | None = None) -> None:
    """Create the Benchmark tab inside the current ``gr.Blocks`` context."""
    base_cfg = load_config(config_path)
    infos = engine_catalogue(base_cfg)
    with gr.Tab("Benchmark"):
        gr.Markdown(INTRO)
        ui = Components(orig=gr.State(None), points=gr.State([]), regions=gr.State({}), rows_state=gr.State([]), infos=gr.State(infos), last=gr.State({}))
        with gr.Row():
            with gr.Column(scale=1, min_width=360):
                _source_inputs(gr, ui)
                _segment_inputs(gr, ui)
                _engine_inputs(gr, ui, infos)
                _reference_inputs(gr, ui, base_cfg.consensus)
                _run_buttons(gr, ui)
            with gr.Column(scale=2):
                _bench_views(gr, ui)
        BenchCallbacks(gr, config_path, ui).connect()


def _source_inputs(gr, ui: Components) -> None:
    """Step 1: the page, from an upload, an example or a synthetic sample with known text."""
    ui.src = gr.Image(type="numpy", label="1. Page or segment image", sources=["upload", "clipboard"], height=220)
    ui.example = gr.Dropdown(list_examples(), value=None, label="…or an example page")
    with gr.Accordion("…or a synthetic sample with known text", open=False):
        ui.ds_dir = gr.Textbox(value="data/synth", label="dataset folder (from `drawid synth`)")
        with gr.Row():
            ui.ds_split = gr.Radio(["val", "train"], value="val", label="split")
            ui.ds_index = gr.Number(value=0, precision=0, label="sample #", minimum=0)
        ui.ds_btn = gr.Button("Load sample")
        ui.ds_msg = gr.Markdown()


def _segment_inputs(gr, ui: Components) -> None:
    """Step 2: the segment, as corners, a turn and padding, or a detected text region."""
    gr.Markdown("**2. Segment** — click two corners on the page (right), pick a detected region, or type coordinates.")
    with gr.Row():
        for name in COORDS:
            setattr(ui, name, gr.Number(label=name, precision=0, min_width=60))
    with gr.Row():
        ui.rot = gr.Radio([0, 90, 180, 270], value=0, label="rotate segment (clockwise)")
        ui.pad = gr.Slider(0, 40, value=DEFAULT_PAD, step=1, label="padding (px)")
    with gr.Row():
        ui.whole_btn = gr.Button("Whole image", size="sm")
        ui.detect_btn = gr.Button("Detect text regions", size="sm")
    ui.region_dd = gr.Dropdown([], label="detected text regions", allow_custom_value=False)


def _engine_inputs(gr, ui: Components, infos: list[dict[str, Any]]) -> None:
    """Step 3: the engines to run, the preset buttons, extra VLM specs and the image variants."""
    gr.Markdown("**3. Engines** — ordered local → cloud, small → large. ✓ ready · ↓ downloads weights on first use")
    ui.engines_cb = gr.CheckboxGroup(engine_choices(infos), value=preset(infos, "ready"), label="engines")
    with gr.Accordion("Engines not available here (how to enable them)", open=False):
        ui.unavail_md = gr.Markdown(unavailable_markdown(infos))
    with gr.Row():
        ui.b_ready = gr.Button("ready", size="sm")
        ui.b_local = gr.Button("local only", size="sm")
        ui.b_all = gr.Button("everything available", size="sm")
        ui.b_none = gr.Button("none", size="sm")
        ui.b_refresh = gr.Button("↻ refresh", size="sm")
    ui.custom = gr.Textbox(label="extra VLMs (specs, comma separated)", placeholder="ollama:minicpm-v, openai_compatible:Qwen/Qwen2.5-VL-7B-Instruct@http://localhost:8000/v1")
    ui.variants_cb = gr.CheckboxGroup(list(VARIANTS), value=["original"], label="image variants (every engine runs on each)")


def _reference_inputs(gr, ui: Components, consensus: ConsensusConfig) -> None:
    """Step 4: the reference text, and the consensus settings (starting from the config's)."""
    ui.reference = gr.Textbox(label="4. Reference transcription (optional ground truth)", placeholder="what is really written")
    with gr.Accordion("Consensus settings", open=False):
        ui.min_agree = gr.Slider(1, 4, value=consensus.min_agree, step=1, label="independent engines that must agree")
        ui.agreement = gr.Slider(0.3, 1.0, value=consensus.agreement, step=0.05, label="weighted agreement needed")
        ui.simil = gr.Slider(0.5, 1.0, value=consensus.similarity, step=0.01, label="similarity for two readings to agree")
        ui.case_cb = gr.Checkbox(value=consensus.case_sensitive, label="case sensitive")
        ui.remote_cb = gr.Checkbox(value=consensus.allow_remote, label="allow escalation to cloud models")
        ui.per_engine_cb = gr.Checkbox(value=consensus.per_engine, label="escalate one engine at a time")


def _run_buttons(gr, ui: Components) -> None:
    """The run buttons, the sort order, re-scoring and saving the reference as a correction."""
    with gr.Row():
        ui.run_all = gr.Button("Compare all selected engines", variant="primary")
        ui.run_casc = gr.Button("Consensus cascade (local → cloud)", variant="secondary")
    with gr.Row():
        ui.sort_dd = gr.Dropdown(["auto", "cer", "agreement", "engine"], value="auto", label="sort by", scale=1)
        ui.rescore_btn = gr.Button("Re-score with reference", scale=1)
    with gr.Row():
        ui.corr_dir = gr.Textbox(value="data/corrections", label="corrections folder", scale=2)
        ui.save_btn = gr.Button("Save as correction", scale=1)
    ui.corr_msg = gr.Markdown("The reference becomes ground truth for fine-tuning local readers (`drawid ocr-dataset`, `finetune-tesseract`, `finetune-ocr`).")


def _bench_views(gr, ui: Components) -> None:
    """The right column: the clickable page, the segment and its variants, and the results."""
    ui.page = gr.Image(label="Page — click two corners to select the segment", interactive=False, height=460)
    with gr.Row():
        ui.seg_view = gr.Image(label="Selected segment", interactive=False, height=170)
        ui.gal = gr.Gallery(label="Image variants", columns=3, height=170, object_fit="contain")
    ui.summary = gr.Markdown()
    ui.diff_view = gr.HTML()
    ui.casc_md = gr.Markdown()
    with gr.Accordion("Raw table (copy / sort)", open=False):
        ui.result_table = gr.Dataframe(headers=COLUMNS, value=[], interactive=False, wrap=True, label="All readings")
    ui.files = gr.File(label="Download results", file_count="multiple")


class BenchCallbacks:
    """Event handlers of the Benchmark tab; thin wrappers around the functions above.

    Handlers with many inputs receive them as a :class:`_Form` (see :meth:`_inputs`); those
    with one to four inputs take them as plain arguments.
    """

    def __init__(self, gr, config_path: str | None, ui: Components):
        """Keep Gradio, the config path (re-read on every run) and the tab's components."""
        self.gr, self.config_path, self.ui = gr, config_path, ui

    def connect(self) -> None:
        """Wire every event of the tab to its handler."""
        ui = self.ui
        coords, views, results = ui.pick(*COORDS), ui.pick(*PAGE_VIEWS), ui.pick(*RESULT_VIEWS)
        ui.src.change(self.on_image, [ui.src], [ui.orig, ui.points, ui.regions, ui.region_dd, *coords, ui.rot, *views])
        ui.example.change(self.on_example, [ui.example], [ui.src])
        ui.ds_btn.click(self.on_sample, [ui.ds_dir, ui.ds_split, ui.ds_index], [ui.src, ui.reference, ui.ds_msg])
        ui.page.select(self._click_handler(), self._inputs(*SEGMENT_INPUTS, "points", "regions"), [ui.points, *coords, *views])
        on_box, box_inputs = self._form_handler(self.on_box), self._inputs(*SEGMENT_INPUTS, "regions")
        for comp in (*coords, ui.rot):
            comp.input(on_box, box_inputs, views)
        ui.pad.release(on_box, box_inputs, views)
        ui.whole_btn.click(self._form_handler(self.on_whole), self._inputs("orig", "rot", "pad", "regions"), [*coords, *views])
        ui.detect_btn.click(self.on_detect, [ui.orig], [ui.regions, ui.region_dd, ui.page, ui.summary])
        ui.region_dd.input(self.on_region, [ui.region_dd, ui.orig, ui.regions, ui.pad], [*coords, ui.rot, *views])
        for button, which in ((ui.b_ready, "ready"), (ui.b_local, "local"), (ui.b_all, "all"), (ui.b_none, "none")):
            button.click(_preset_of(which), [ui.infos], [ui.engines_cb])
        ui.b_refresh.click(self.on_refresh, [ui.custom], [ui.infos, ui.engines_cb, ui.unavail_md])
        run_inputs = (*SEGMENT_INPUTS, "engines_cb", "custom", "reference", *CONSENSUS_INPUTS, "sort_dd")
        ui.run_all.click(self._progress_handler(self.on_compare), self._inputs(*run_inputs, "variants_cb"), [*results, ui.last], show_progress_on=[ui.page])
        ui.run_casc.click(self._progress_handler(self.on_cascade), self._inputs(*run_inputs), [ui.casc_md, *results], show_progress_on=[ui.page])
        ui.save_btn.click(self._form_handler(self.on_save), self._inputs(*SEGMENT_INPUTS, "reference", "corr_dir", "rows_state"), [ui.corr_msg])
        on_rescore, rescore_inputs = self._form_handler(self.on_rescore), self._inputs("rows_state", "reference", *CONSENSUS_INPUTS, "sort_dd", "last")
        ui.rescore_btn.click(on_rescore, rescore_inputs, results)
        ui.sort_dd.input(on_rescore, rescore_inputs, results)

    # ------------------------------------------------------------ Gradio-specific wrappers
    def _inputs(self, *names: str) -> set:
        """The named components as a set: Gradio then passes their values as one dict."""
        return set(self.ui.pick(*names))

    def _form_handler(self, method):
        """A handler that receives the inputs' dict and passes ``method`` a :class:`_Form`."""
        def handler(values):
            return method(_Form(self.ui, values))

        return handler

    def _progress_handler(self, method):
        """Like :meth:`_form_handler`, with a progress bar (Gradio fills a ``gr.Progress()`` default)."""
        def handler(values, progress=self.gr.Progress()):
            return method(_Form(self.ui, values), progress)

        return handler

    def _click_handler(self):
        """``on_click`` with the click position: Gradio passes it to an argument annotated ``SelectData``."""
        def handler(values, evt):
            return self.on_click(_Form(self.ui, values), evt)

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    # ------------------------------------------------------------ the page and the segment
    def on_image(self, img):
        """A new page: forget the old selection and regions, select the whole page."""
        whole = _Segment(img, *full_box(img))
        return img, [], {}, self.gr.update(choices=[], value=None), *whole.corners, 0, *whole.view({})

    def on_example(self, name):
        """An example page was picked: load it as if it had been uploaded."""
        return load_example(name) if name else self.gr.update()

    def on_sample(self, d, split, idx):
        """Load a synthetic sample and put its true text in the reference box."""
        img, ref, msg = load_synthetic_sample(d, split, idx)
        return (img if img is not None else self.gr.update()), ref, msg

    def on_click(self, form: _Form, evt):
        """A click on the page: the first or second corner of the selection (a third starts again)."""
        seg, pts = form.segment(), form["points"]
        if seg.image is None or evt is None or evt.index is None:
            return pts, *seg.corners, self.gr.update(), self.gr.update(), self.gr.update()
        pts, box = click(seg.image, pts, (evt.index[0], evt.index[1]))
        if box is not None:
            seg = replace(seg, x0=box[0], y0=box[1], x1=box[2], y1=box[3])
        return pts, *seg.corners, *seg.view(form["regions"], pts)

    def on_box(self, form: _Form):
        """A corner, the turn or the padding was edited: redraw the selection."""
        return form.segment().view(form["regions"])

    def on_whole(self, form: _Form):
        """Select the whole page."""
        seg = form.segment()
        whole = replace(seg, **dict(zip(COORDS, full_box(seg.image))))
        return (*whole.corners, *whole.view(form["regions"]))

    def on_detect(self, img):
        """Find the text regions with the classical pipeline and offer them in the list."""
        if img is None:
            return {}, self.gr.update(choices=[], value=None), self.gr.update(), "Upload an image first."
        regs, rotation = detect_regions(img, self.config_path)
        msg = f"{len(regs)} text region(s) found" + (f"; the page is rotated {rotation}° (segments are turned upright)" if rotation else "")
        return regs, self.gr.update(choices=list(regs), value=None), render_page(img, None, regs), msg

    def on_region(self, label, img, regs, p):
        """A detected region was picked: select its box, turned the way the page was."""
        if not label or label not in (regs or {}):
            return (self.gr.update(),) * 8
        r = regs[label]
        seg = _Segment(img, *r["box"], r["rotation"], p)
        return *seg.corners, r["rotation"], *seg.view(regs)

    # ------------------------------------------------------------ the engines
    def on_refresh(self, spec):
        """Look again at which engines are available; tick the ready ones and the extra VLMs typed."""
        cfg = load_config(self.config_path)
        inf = engine_catalogue(cfg, spec)
        typed = [s.strip() for s in (spec or "").split(",")]
        extra = [i["id"] for i in inf if i["id"].startswith("vlm:") and i["available"] and i["id"][4:] in typed]
        return inf, self.gr.update(choices=engine_choices(inf), value=preset(inf, "ready") + extra), unavailable_markdown(inf)

    # ------------------------------------------------------------ the runs
    def on_compare(self, form: _Form, progress=None):
        """Run every ticked engine on the segment and show the readings, the vote and the diffs."""
        seg = form.segment()
        if seg.image is None:
            return [], "Upload an image first.", "", [], None, {}
        box, crop = seg.crop()
        params, ref, sort_by = form.consensus(), form["reference"], form["sort_dd"]
        engines, variants = form["engines_cb"], form["variants_cb"]
        with _tracking(progress, "Comparing engines", len(engines or []) * max(1, len(variants or []))):
            rows, cons, sel = compare(load_config(self.config_path), crop, engines, form["custom"], variants, ref, params)
        target, label = _compared_with(ref, (cons.text if cons else "") or "", "consensus")
        return (
            table(rows, sort_by),
            summary_markdown(rows, cons, ref, sel),
            diff_panel(rows, target, label, sort_by),
            _rows_state(rows),
            export(rows, cons, None, ref, box) if rows else None,
            {"box": box, "consensus": cons.to_dict() if cons else None},
        )

    def on_cascade(self, form: _Form, progress=None):
        """Run the local-first cascade on the segment and show its answer and the votes it took."""
        seg = form.segment()
        if seg.image is None:
            return "Upload an image first.", [], "", "", [], None
        box, crop = seg.crop()
        params, ref, sort_by, engines = form.consensus(), form["reference"], form["sort_dd"], form["engines_cb"]
        with _tracking(progress, "Consensus cascade", len(engines or [])):
            res, sel, plan_lines = cascade(load_config(self.config_path), crop, engines, form["custom"], params)
        if res is None:
            return cascade_markdown(None, [], sel), [], "", "", [], None
        rows = rows_from_cascade(res, ref, params)
        target, label = _compared_with(ref, res.text, "cascade answer")
        return (
            cascade_markdown(res, plan_lines, sel),
            table(rows, sort_by),
            summary_markdown(rows, res, ref, sel),
            diff_panel(rows, target, label, sort_by),
            _rows_state(rows),
            export(rows, None, res, ref, box),
        )

    def on_rescore(self, form: _Form):
        """Score the last readings again (new reference, settings or sort order) without re-running engines."""
        rows = [BenchRow(**d) for d in (form["rows_state"] or [])]
        if not rows:
            return [], "Run a comparison first.", "", form["rows_state"], None
        params, ref, sort_by = form.consensus(), form["reference"], form["sort_dd"]
        rows = score_rows(rows, ref or None, params.case_sensitive, params)
        cons = consensus_of_rows(rows, params)
        target, label = _compared_with(ref, cons.text, "consensus")
        box = (form["last"] or {}).get("box")
        return table(rows, sort_by), summary_markdown(rows, cons, ref), diff_panel(rows, target, label, sort_by), _rows_state(rows), export(rows, cons, None, ref, box)

    def on_save(self, form: _Form):
        """Save the segment with the reference as a correction, for fine-tuning the local readers."""
        seg, ref, folder = form.segment(), form["reference"], form["corr_dir"]
        if seg.image is None or not (ref or "").strip():
            return "Select a segment and type the correct text in the reference box first."
        box, crop = seg.crop()
        readings = {d["engine_id"]: d["text"] for d in (form["rows_state"] or []) if not d.get("error")}
        meta = {"box": [round(v, 1) for v in box], "rotation": int(seg.rotation or 0), "engine_readings": readings}
        rec = save_correction(folder or "data/corrections", np.ascontiguousarray(crop[:, :, ::-1]), ref, meta)
        n = len(load_manifest(folder or "data/corrections"))
        return f"Saved `{rec['file']}` = **{html.escape(rec['text'])}** — {n} correction(s) in `{folder}`."

"""The outcome of test cases in Markdown: a table for one case, one line per case for all of them.
"""

from __future__ import annotations

import numpy as np

from .compare import CaseResult, DiagramResult


STATUS_ICON = {"found": "✅", "similar": "🟡", "merged": "🟠", "missed": "❌"}


def result_markdown(r: CaseResult) -> str:
    """One case's outcome: the summary line and a table with one row per marked diagram."""
    c = r.counts()
    head = f"### {'✅ passed' if r.passed else '❌ failed'} · {r.name} · score {r.score:.2f}"
    if r.error:
        return head + f"\n\nThe analysis failed: `{r.error}`"
    lines = [
        head,
        f"{c['found']} found, {c['similar']} similar, {c['merged']} merged, {c['missed']} missed, "
        f"{c['extra']} extra · precision {r.precision:.2f} · recall {r.recall:.2f} · mean IoU {r.mean_iou:.2f}"
        + (f" · {r.seconds:.1f} s" if r.seconds else ""),
    ]
    if r.reasons:
        lines.append("\n**Why it failed:** " + "; ".join(r.reasons) + ".")
    lines += [
        "",
        "| marked | result | app's diagram | IoU | EGIF | words | lines | ovals | texts |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in r.diagrams:
        lines.append(
            f"| {d.label} | {STATUS_ICON[d.status]} {d.status} | {d.found_id or '—'} | {d.iou:.2f} | {_egif_cell(d)} | "
            f"{_text_cell(d)} | {_lines_cell(d)} | {_ovals_cell(d)} | {_texts_cell(d)} |"
        )
    for f in r.extra:
        lines.append(f"| — | ➕ extra | {f.id} | — | — | — | — | — | — |")
    return "\n".join(lines)


def _egif_cell(d: DiagramResult) -> str:
    """The EGIF comparison of one diagram: same, how similar, or not given."""
    if d.egif_same is None:
        return "—"
    return "same" if d.egif_same else f"differs ({d.egif_similarity:.2f}): `{d.egif_found or 'nothing'}`"


def _text_cell(d: DiagramResult) -> str:
    """The text comparison of one diagram: similarity and what the app read."""
    if d.text_similarity is None:
        return "—"
    return f"{d.text_similarity:.2f}: “{d.text_found or 'nothing read'}”"


def _lines_cell(d: DiagramResult) -> str:
    """The line comparison of one diagram: how many expected lines were found, which were not,
    how many the app drew, and the weights that differ."""
    if d.line_score is None:
        return "—"
    out = f"{d.lines_matched}/{d.lines_expected} found ({d.line_score:.2f}); the app has {d.lines_found}"
    if d.lines_missing:
        out += "; missing line " + ", ".join(str(i) for i in d.lines_missing)
    if d.lines_wrong_weight:
        out += f"; {d.lines_wrong_weight} heavy/thin wrong"
    return out


def _ovals_cell(d: DiagramResult) -> str:
    """The oval comparison of one diagram: how many expected ovals were found, which were not, and
    how many closed shapes the app has there."""
    if d.oval_score is None:
        return "—"
    out = f"{d.ovals_matched}/{d.ovals_expected} found ({d.oval_score:.2f}); the app has {d.ovals_found}"
    if d.ovals_missing:
        out += "; missing oval " + ", ".join(str(i) for i in d.ovals_missing)
    return out


def _texts_cell(d: DiagramResult) -> str:
    """The text comparison of one diagram: how many expected texts were found by their boxes, which
    were not, how many texts the app has there, and how alike the words are."""
    if d.text_score is None:
        return "—"
    out = f"{d.texts_matched}/{d.texts_expected} found ({d.text_score:.2f}); the app has {d.texts_found}"
    if d.texts_missing:
        out += "; missing text " + ", ".join(str(i) for i in d.texts_missing)
    if d.text_words is not None:
        out += f"; words {d.text_words:.2f} alike"
    return out


def summary_markdown(results: list[CaseResult]) -> str:
    """All cases at a glance: passed count, mean score, one line per case."""
    if not results:
        return "No test cases yet."
    n_pass = sum(r.passed for r in results)
    lines = [f"**{n_pass}/{len(results)} passed** · mean score {np.mean([r.score for r in results]):.2f}", ""]
    lines += [f"- {'✅' if r.passed else '❌'} **{r.name}** · score {r.score:.2f} · {_counts_text(r)}" for r in results]
    return "\n".join(lines)


def _counts_text(r: CaseResult) -> str:
    """The non-zero counts of a case, e.g. ``2 found, 1 missed``."""
    if r.error:
        return f"error: {r.error}"
    return ", ".join(f"{v} {k}" for k, v in r.counts().items() if v) or "nothing marked, nothing found"

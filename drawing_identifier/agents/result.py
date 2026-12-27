"""The result of an analysis: the graph, the blackboard it was made on, and the views and files
made from them (the detections overlay, the text-only page, the diagram crops, the saved files)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..eg import egif_file
from ..export.formats import describe, to_dot, to_mermaid
from ..export.render import render_overlay
from ..schema import DiagramGraph
from .base import AnalysisContext


@dataclass
class AnalysisResult:
    """The analysed graph with the context it was made in, and the views and files made from them."""

    graph: DiagramGraph
    context: AnalysisContext

    @property
    def image(self) -> np.ndarray:
        """The upright working image."""
        return self.context.image

    def overlay(self) -> np.ndarray:
        """The working image with the detections drawn on it."""
        return render_overlay(self.context.image, self.graph)

    def description(self, collapsible: bool = False) -> str:
        """The graph described in plain text (``collapsible``: long problem lists folded, for Markdown views)."""
        return describe(self.graph, collapsible=collapsible)

    def text_only(self, frame: bool = True) -> np.ndarray:
        """The prose of the page cut out onto blank paper (BGR, the corrected page geometry)."""
        from ..vision.text_blocks import find_text_only, text_only_view

        mask = self.context.artifacts.get("text_only_mask")
        if mask is None:
            prep = self.context.prep
            if prep is None:
                return np.full_like(self.context.image, 255)
            ink = prep.page_ink
            mask = find_text_only(prep.page_image, ink, prep.stroke_width, self.graph).mask
        return text_only_view(self.context.page_image, mask, self.graph.text_blocks, frame=frame)

    def diagram_crops(self) -> list[tuple[dict, np.ndarray]]:
        """Each diagram found on the page with its own picture: the one ``separate`` cut out for it
        (only its own ink), else its crop of the (upright) working image."""
        return [(d, self.context.diagram_picture(d)) for d in self.graph.diagrams]

    def drawings_only(self) -> np.ndarray | None:
        """The page with only the diagrams on white paper, or None when nothing was cut out.

        After ``separate`` it is the diagram channel itself, cut out cleanly; after the older
        ``preprocess.clean_prose`` cut, the text is wiped with the surrounding paper.
        """
        mask = self.context.artifacts.get("far_text_mask")
        if mask is None:
            return None
        if "separated" in self.context.facts:
            return self.context.image  # after separate the working image is the diagrams only
        sw = self.context.sw
        grow = max(3, int(round(3 * sw)) | 1)
        cut = cv2.dilate(mask.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
        img = self.context.page_image
        # the paper around the strokes: a max filter wipes out dark ink, a blur smooths it
        k = max(9, int(round(8 * sw)) | 1)
        paper = cv2.GaussianBlur(cv2.dilate(img, np.ones((k, k), np.uint8)), (k, k), 0)
        out = img.copy()
        out[cut] = paper[cut]
        return out

    def save(self, out_dir: str | Path, stem: str | None = None, include_trace: bool = True) -> dict[str, str]:
        """Write the result's files (JSON, overlay, working image, DOT, Mermaid, description, and the
        optional views) to ``out_dir``; returns {kind: path}."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = stem or (Path(self.context.source).stem if self.context.source else "drawing")
        paths = {
            "json": out / f"{stem}.json",
            "overlay": out / f"{stem}_overlay.png",
            "working": out / f"{stem}_working.png",
            "dot": out / f"{stem}.dot",
            "mermaid": out / f"{stem}.mmd",
            "description": out / f"{stem}.md",
        }
        paths["json"].write_text(self.graph.to_json(include_trace=include_trace), encoding="utf-8")
        cv2.imwrite(str(paths["overlay"]), self.overlay())
        cv2.imwrite(str(paths["working"]), self.context.page_image)
        paths["dot"].write_text(to_dot(self.graph), encoding="utf-8")
        paths["mermaid"].write_text(to_mermaid(self.graph), encoding="utf-8")
        self._save_optional_views(out, stem, paths)
        paths["description"].write_text(self._markdown(stem), encoding="utf-8")
        return {k: str(v) for k, v in paths.items()}

    def _save_optional_views(self, out: Path, stem: str, paths: dict[str, Path]) -> None:
        """The views that exist only for some analyses: text only, diagram crops, drawings only,
        the step-by-step notebook and the existential-graph reading."""

        def write_image(key: str, name: str, image: np.ndarray) -> None:
            """Save one view as ``<stem><name>.png`` and note its path under ``key``."""
            paths[key] = out / f"{stem}{name}.png"
            cv2.imwrite(str(paths[key]), image)

        if self.graph.text_blocks:
            write_image("text_only", "_text_only", self.text_only())
        for d, img in self.diagram_crops():
            write_image(f"diagram_{d['id']}", f"_diagram_{d['id']}", img)
        drawings = self.drawings_only()
        if drawings is not None:
            write_image("drawings_only", "_drawings_only", drawings)
        if self.context.snapshots:
            from ..export.steps import steps_page

            paths["steps"] = out / f"{stem}_steps.html"
            paths["steps"].write_text(steps_page(self.context.snapshots, f"{stem}: step by step"), encoding="utf-8")
        if self.graph.eg:
            paths["egif"] = out / f"{stem}.egif"
            paths["egif"].write_text(egif_file(self.graph.eg["egif"], self.graph.eg["fol"]), encoding="utf-8")

    def _markdown(self, stem: str) -> str:
        """The description file: summary, description, agent trace and the Mermaid diagram."""
        md = [f"# {stem}", ""]
        if self.graph.summary:
            md += [f"> {self.graph.summary}", ""]
        md += [self.description(collapsible=True), "", "## Agent trace", ""]
        md += [f"{e.step}. **{e.agent}** ({e.seconds:.1f}s): {e.message}" for e in self.graph.trace]
        md += ["", "```mermaid", to_mermaid(self.graph), "```"]
        return "\n".join(md)

"""Progress bar for the web UI: turns analysis events (:mod:`drawing_identifier.progress`) into
Gradio's ``gr.Progress``, with a live timer while a VLM is answering (those calls take seconds
to minutes, and nothing else moves meanwhile)."""

from __future__ import annotations

import contextvars
import threading
import time
from typing import Any, Callable


class ProgressTracker:
    """``with tracker: ...`` around an analysis; pass the tracker to ``progress.listening``."""

    def __init__(self, bar: Callable[..., Any], label: str = "Analysing", total: int | None = None, tick: float = 1.0):
        """Track progress for ``bar`` (a ``gr.Progress``): ``total`` steps if known, timer redrawn every ``tick`` s."""
        self.bar = bar
        self.label = label
        self.total = total
        self.done = 0
        self.agent: str | None = None
        self.detail: str | None = None  # what the running agent is on, e.g. the diagram a VLM is reading
        self.waiting: dict[str, float] = {}  # model / engine -> start time
        self.engines: set[str] = set()  # waiting entries that are benchmark engines (they name their model already)
        self.finished: list[str] = []
        self.tick = tick
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0 = time.time()

    # ------------------------------------------------------------ events
    def __call__(self, event: str, **d: Any) -> None:
        """Record one analysis event, then redraw the bar (unless the event changes nothing shown)."""
        handler = self._HANDLERS.get(event)
        with self._lock:
            redraw = handler(self, d) if handler else True
        if redraw is not False:
            self.render()

    def _on_plan(self, d: dict) -> None:
        """The orchestrator announced how many steps it will run."""
        self.total = int(d.get("total") or 0) or None

    def _on_agent_start(self, d: dict) -> None:
        """An agent started: its name is shown."""
        self.agent = d.get("agent")
        self.detail = None

    def _on_agent_end(self, d: dict) -> None:
        """An agent finished: one more step done."""
        self.done += 1
        self.detail = None

    def _on_detail(self, d: dict) -> None:
        """The running agent said what it is on (e.g. "D2 (2/5)"): shown after its name."""
        self.detail = d.get("text") or None

    def _on_engine_start(self, d: dict) -> None:
        """A benchmark engine started: its timer starts."""
        key = d.get("engine") or "?"
        self.waiting[key] = time.time()
        self.engines.add(key)

    def _on_vlm_start(self, d: dict) -> bool | None:
        """A VLM call started: its timer starts, unless a benchmark engine (already timed) made the call."""
        if self.engines & set(self.waiting):
            return False  # inside a benchmark engine: its label already says which model
        self.waiting[d.get("model") or "?"] = time.time()
        return None

    def _on_call_end(self, d: dict, engine: bool) -> None:
        """A VLM call or an engine finished: stop its timer and remember how long it took."""
        key = d.get("model") or d.get("engine") or "?"
        if engine:
            self.engines.discard(key)
        start = self.waiting.pop(key, None)
        if start is not None:
            secs = d.get("seconds") or (time.time() - start)
            self.finished.append(f"{key} {secs:.0f}s" + ("" if d.get("ok", True) else " (failed)"))
        if engine and self.agent is None:
            self.done += 1  # benchmark: one engine = one step

    _HANDLERS: dict[str, Callable[["ProgressTracker", dict], bool | None]] = {
        "plan": _on_plan,
        "agent_start": _on_agent_start,
        "agent_end": _on_agent_end,
        "detail": _on_detail,
        "engine_start": _on_engine_start,
        "vlm_start": _on_vlm_start,
        "vlm_end": lambda self, d: self._on_call_end(d, engine=False),
        "engine_end": lambda self, d: self._on_call_end(d, engine=True),
    }

    # ------------------------------------------------------------ display
    def text(self) -> tuple[float | None, str]:
        """The bar's fraction (None: unknown) and its label: task · agent and step · who is being waited for."""
        with self._lock:
            parts = [self.label]
            if self.agent:
                parts.append(f"{self.agent} {self._step()}".strip() + (f" {self.detail}" if self.detail else ""))
            if self.waiting:
                parts.append("waiting for " + self._waiting(time.time()))
            elif self.finished:
                parts.append("last: " + self.finished[-1])
            return self._fraction(), " · ".join(parts)

    def _fraction(self) -> float | None:
        """Share of the steps done, kept under 98% until the end (the total can grow); None when unknown."""
        if not self.total:
            return None
        return min(0.98, self.done / max(self.total, self.done + 1))

    def _step(self) -> str:
        """"3/15": the running step out of the total (nothing when the total is unknown)."""
        if not self.total:
            return ""
        return f"{self.done + 1}/{max(self.total or 0, self.done + 1)}"

    def _waiting(self, now: float) -> str:
        """Each model or engine being waited for, with the seconds so far."""
        return ", ".join(f"{k} {now - t:.0f}s" for k, t in self.waiting.items())

    def render(self) -> None:
        """Show the current state on the bar (a closed browser tab must not break the analysis)."""
        frac, desc = self.text()
        try:
            self.bar(frac, desc=desc)
        except Exception:
            pass

    def _heartbeat(self) -> None:
        """Redraw every ``tick`` seconds while a model is answering, so its timer keeps moving."""
        while not self._stop.wait(self.tick):
            if self.waiting:
                self.render()  # the timer moves while a model thinks

    def __enter__(self) -> "ProgressTracker":
        """Show the bar and start the timer thread."""
        self.render()
        # gr.Progress finds its request through context variables: the timer thread needs a copy of them
        self._thread = threading.Thread(target=contextvars.copy_context().run, args=(self._heartbeat,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        """Stop the timer thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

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
        self.bar = bar
        self.label = label
        self.total = total
        self.done = 0
        self.agent: str | None = None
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
        with self._lock:
            if event == "plan":
                self.total = int(d.get("total") or 0) or None
            elif event == "agent_start":
                self.agent = d.get("agent")
            elif event == "agent_end":
                self.done += 1
            elif event == "engine_start":
                key = d.get("engine") or "?"
                self.waiting[key] = time.time()
                self.engines.add(key)
            elif event == "vlm_start":
                if self.engines & set(self.waiting):
                    return  # inside a benchmark engine: its label already says which model
                self.waiting[d.get("model") or "?"] = time.time()
            elif event in ("vlm_end", "engine_end"):
                key = d.get("model") or d.get("engine") or "?"
                if event == "engine_end":
                    self.engines.discard(key)
                start = self.waiting.pop(key, None)
                if start is not None:
                    secs = d.get("seconds") or (time.time() - start)
                    self.finished.append(f"{key} {secs:.0f}s" + ("" if d.get("ok", True) else " (failed)"))
                if event == "engine_end" and self.agent is None:
                    self.done += 1  # benchmark: one engine = one step
        self.render()

    # ------------------------------------------------------------ display
    def text(self) -> tuple[float | None, str]:
        with self._lock:
            now = time.time()
            frac = None
            if self.total:
                frac = min(0.98, self.done / max(self.total, self.done + 1))
            parts = [self.label]
            if self.agent:
                step = f"{self.done + 1}/{max(self.total or 0, self.done + 1)}" if self.total else ""
                parts.append(f"{self.agent} {step}".strip())
            if self.waiting:
                who = ", ".join(f"{k} {now - t:.0f}s" for k, t in self.waiting.items())
                parts.append(f"waiting for {who}")
            elif self.finished:
                parts.append("last: " + self.finished[-1])
            return frac, " · ".join(parts)

    def render(self) -> None:
        frac, desc = self.text()
        try:
            self.bar(frac, desc=desc)
        except Exception:
            pass

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.tick):
            if self.waiting:
                self.render()  # the timer moves while a model thinks

    def __enter__(self) -> "ProgressTracker":
        self.render()
        # gr.Progress finds its request through context variables: the timer thread needs a copy of them
        self._thread = threading.Thread(target=contextvars.copy_context().run, args=(self._heartbeat,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

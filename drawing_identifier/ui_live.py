"""A live analysis for the web UI: it runs in a background thread so the Analyse handler can show
each step's notebook cell as soon as the step is done, and so the Stop button can end it.

Why a thread: the orchestrator runs every agent in one call that returns only at the end. Gradio
shows intermediate results only when the handler *yields* them, so the analysis runs on its own
thread while the handler waits for its ``step_done`` events (:mod:`drawing_identifier.progress`)
and yields the notebook after each one.

Why Stop works between steps: a VLM or OCR call already running cannot be interrupted from
Python. Stop sets an event; the analysis checks it whenever a piece of work starts (an agent, a
VLM call, an OCR engine, the next diagram crop) and ends there with
:class:`~drawing_identifier.progress.Stopped`. The handler does not wait for that: it shows the
steps done so far straight away, and the thread finishes the call it is in, unseen, then stops.
"""

from __future__ import annotations

import contextvars
import threading
from typing import Any, Callable, Iterator

from .progress import Stopped, listening, stopping

POLL_SECONDS = 0.5  # how often the handler looks for a stop request while no step finishes


class LiveRun:
    """One analysis running on a background thread, with the notebook cells it has produced so far.

    It is the progress listener of the analysis: it records each finished step's cell and the agent
    now running, and passes every event on to ``tracker`` (the progress bar).
    """

    def __init__(self, tracker: Any = None):
        """Prepare a run reporting to ``tracker`` (a :class:`~drawing_identifier.ui_progress.ProgressTracker`, or None)."""
        self.tracker = tracker
        self.cells: list[dict] = []  # finished steps, in order (the notebook)
        self.running: str | None = None  # the agent running now
        self.detail: str | None = None  # what it is on, e.g. "D2 (2/5)"
        self.result: Any = None
        self.error: BaseException | None = None
        self.stopped = False  # the analysis ended on a stop request
        self.done = False  # the thread finished (result, error or stopped)
        self.stop_event = threading.Event()  # set by the Stop button
        self._changed = threading.Event()  # a cell or the running step changed, or the run ended
        self._lock = threading.Lock()

    # ------------------------------------------------------------ the analysis side (background thread)
    def __call__(self, event: str, **data: Any) -> None:
        """Progress listener: note finished steps and the running agent, then forward the event to the bar."""
        with self._lock:
            if event == "step_done":
                self.cells.append(data["cell"])
                self.running, self.detail = None, None
            elif event == "agent_start":
                self.running, self.detail = data.get("agent"), None
            elif event == "detail":
                self.detail = data.get("text")
        if event in ("step_done", "agent_start", "detail"):
            self._changed.set()
        if self.tracker is not None:
            self.tracker(event, **data)

    def start(self, analysis: Callable[[], Any]) -> "LiveRun":
        """Run ``analysis()`` on a daemon thread. The thread gets a copy of the caller's context variables
        (Gradio's progress bar finds its request through them) and installs this run as the progress
        listener and its stop event."""
        thread = threading.Thread(target=contextvars.copy_context().run, args=(self._work, analysis), daemon=True)
        thread.start()
        return self

    def _work(self, analysis: Callable[[], Any]) -> None:
        """The thread's body: run the analysis and keep its result, its error, or that it was stopped."""
        try:
            with listening(self), stopping(self.stop_event):
                if self.tracker is not None:
                    with self.tracker:
                        self.result = analysis()
                else:
                    self.result = analysis()
        except Stopped:
            self.stopped = True
        except BaseException as e:  # shown by the handler; a thread must not die silently
            self.error = e
        finally:
            self.done = True
            self._changed.set()

    # ------------------------------------------------------------ the handler side
    def stop(self) -> None:
        """Ask the analysis to stop at its next stop point (called from the Stop button's thread)."""
        self.stop_event.set()
        self._changed.set()

    def changes(self, poll: float = POLL_SECONDS) -> Iterator[None]:
        """Yield each time a step finishes or starts, until the run ends or a stop is requested.
        Does not wait for a stopped analysis to reach its stop point."""
        while True:
            self._changed.wait(poll)
            if self.stop_event.is_set() or self.done:
                return
            if self._changed.is_set():
                self._changed.clear()
                yield

    def snapshot(self) -> tuple[list[dict], str | None, str | None]:
        """The finished cells, the running agent and its detail, read together."""
        with self._lock:
            return list(self.cells), self.running, self.detail


# ----------------------------------------------------------------------------- one run per browser tab
_RUNS: dict[str, LiveRun] = {}
_RUNS_LOCK = threading.Lock()


class registered:
    """``with registered(session, run):`` makes ``run`` the one the Stop button of that browser tab
    (Gradio's session hash) stops. A None session (tests, the API without a browser) registers nothing."""

    def __init__(self, session: str | None, run: LiveRun):
        """Remember which tab and which run."""
        self.session, self.run = session, run

    def __enter__(self) -> LiveRun:
        """Register the run for its tab."""
        if self.session is not None:
            with _RUNS_LOCK:
                _RUNS[self.session] = self.run
        return self.run

    def __exit__(self, *exc: Any) -> None:
        """Forget the run, unless a newer run of the same tab replaced it."""
        if self.session is not None:
            with _RUNS_LOCK:
                if _RUNS.get(self.session) is self.run:
                    del _RUNS[self.session]


def request_stop(session: str | None) -> bool:
    """Stop the analysis running in that browser tab. Returns whether there was one."""
    with _RUNS_LOCK:
        run = _RUNS.get(session) if session is not None else None
    if run is None:
        return False
    run.stop()
    return True

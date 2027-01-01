"""Progress events: which agent is running, which VLM is being waited for.

The analysis code emits events; whoever wants them (the web UI's progress bar) listens for
the duration of one call with :func:`listening`. The listener lives in a ``ContextVar``, so two
analyses running at once in the UI (two browser tabs) each see only their own events.
Thread pools must start their jobs with :func:`in_context` to carry the listener along.

Events: ``plan(total)``, ``agent_start(agent)``, ``agent_end(agent, seconds)``,
``vlm_start(model)``, ``vlm_end(model, seconds, ok)``, ``engine_start(engine)``, ``engine_end(engine, seconds)``,
``detail(text)`` (what the running agent is on, e.g. the diagram a VLM is reading),
``step_done(cell)`` (a finished step's notebook cell: summary, seconds and picture).

Stopping: inside :func:`stopping` an analysis can be stopped from another thread (the UI's Stop
button) by setting the event it was given. The check happens where work *starts* (an agent, a VLM
call, an OCR engine, the next diagram), so a call already running is never cut in half; the
analysis then raises :class:`Stopped`. ``Stopped`` derives from ``BaseException`` on purpose: the
agents turn every ``Exception`` into a "failed" step so one broken agent cannot end an analysis,
and a stop request must get through those handlers.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator

log = logging.getLogger(__name__)

Listener = Callable[..., None]
_listener: contextvars.ContextVar[Listener | None] = contextvars.ContextVar("drawid_progress", default=None)
_stop: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar("drawid_stop", default=None)

# Events that mark the start of a piece of work: the points where a stop request is honoured.
STOP_POINTS = frozenset({"agent_start", "vlm_start", "engine_start", "detail"})


class Stopped(BaseException):
    """The analysis was stopped on request (see :func:`stopping`). A ``BaseException`` so the agents'
    "turn any error into a failed step" handlers let it through."""


@contextmanager
def stopping(event: threading.Event | None) -> Iterator[None]:
    """Inside the ``with`` block, setting ``event`` (from any thread) stops the analysis at its next
    stop point; the previous stop event is restored afterwards."""
    token = _stop.set(event)
    try:
        yield
    finally:
        _stop.reset(token)


def stop_event() -> threading.Event | None:
    """The stop event of the running analysis (set by its Stop button), or None outside one; for
    work that must look at it itself, e.g. a local model checking it after every token."""
    return _stop.get()


def check_stop() -> None:
    """Raise :class:`Stopped` when a stop was requested for the running analysis; do nothing otherwise."""
    ev = _stop.get()
    if ev is not None and ev.is_set():
        raise Stopped("stopped on request")


@contextmanager
def listening(fn: Listener | None) -> Iterator[None]:
    """Send the progress events emitted inside the ``with`` block to ``fn``; the previous listener is restored
    afterwards."""
    token = _listener.set(fn)
    try:
        yield
    finally:
        _listener.reset(token)


def emit(event: str, **data: Any) -> None:
    """Pass an event to the current listener, if there is one. Errors in the listener are logged and ignored, so
    a broken progress display never breaks the analysis. An event that starts a piece of work
    (:data:`STOP_POINTS`) first checks for a stop request and raises :class:`Stopped` if there is one."""
    if event in STOP_POINTS:
        check_stop()
    fn = _listener.get()
    if fn is None:
        return
    try:
        fn(event, **data)
    except Exception:  # a broken progress display must never break the analysis
        log.debug("progress listener failed on %s", event, exc_info=True)


def in_context(fn: Callable) -> Callable:
    """Wrap ``fn`` so a thread-pool job emits to the listener, and obeys the stop request, of the thread that
    submitted it."""
    listener, stop = _listener.get(), _stop.get()

    def run(*a: Any, **k: Any) -> Any:
        """Call ``fn`` with the submitting thread's listener and stop event installed for the duration of the call."""
        token, stop_token = _listener.set(listener), _stop.set(stop)
        try:
            return fn(*a, **k)
        finally:
            _stop.reset(stop_token)
            _listener.reset(token)

    return run

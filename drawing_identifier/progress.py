"""Progress events: which agent is running, which VLM is being waited for.

The analysis code emits events; whoever wants them (the web UI's progress bar) listens for
the duration of one call with :func:`listening`. The listener lives in a ``ContextVar``, so two
analyses running at once in the UI (two browser tabs) each see only their own events.
Thread pools must start their jobs with :func:`in_context` to carry the listener along.

Events: ``plan(total)``, ``agent_start(agent)``, ``agent_end(agent, seconds)``,
``vlm_start(model)``, ``vlm_end(model, seconds, ok)``, ``engine_start(engine)``, ``engine_end(engine, seconds)``,
``detail(text)`` (what the running agent is on, e.g. the diagram a VLM is reading).
"""

from __future__ import annotations

import contextvars
import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterator

log = logging.getLogger(__name__)

Listener = Callable[..., None]
_listener: contextvars.ContextVar[Listener | None] = contextvars.ContextVar("drawid_progress", default=None)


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
    a broken progress display never breaks the analysis."""
    fn = _listener.get()
    if fn is None:
        return
    try:
        fn(event, **data)
    except Exception:  # a broken progress display must never break the analysis
        log.debug("progress listener failed on %s", event, exc_info=True)


def in_context(fn: Callable) -> Callable:
    """Wrap ``fn`` so a thread-pool job emits to the listener of the thread that submitted it."""
    listener = _listener.get()

    def run(*a: Any, **k: Any) -> Any:
        """Call ``fn`` with the submitting thread's listener installed for the duration of the call."""
        token = _listener.set(listener)
        try:
            return fn(*a, **k)
        finally:
            _listener.reset(token)

    return run

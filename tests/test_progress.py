"""Progress events from the analysis and the UI's progress bar."""

import time

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.config import VLMProfile
from drawing_identifier.progress import emit, in_context, listening
from drawing_identifier.ui_progress import ProgressTracker
from drawing_identifier.vlm import MockBackend


def test_events_from_agents_and_vlm_calls(simple_drawing):
    events = []

    def slow(prompt, images):
        time.sleep(0.05)
        return {}

    vlm = MockBackend(VLMProfile(provider="mock", model="slow"), responder=slow)
    cfg = load_config(overrides={"default_vlm": "none", "verifier": {"enabled": False}})
    with listening(lambda e, **d: events.append((e, d))):
        Orchestrator(cfg, vlm=vlm).analyze(simple_drawing)
    kinds = [e for e, _ in events]
    assert kinds[0] == "plan" and events[0][1]["total"] >= 10
    assert kinds.count("agent_start") == kinds.count("agent_end") >= 10
    starts = [d["model"] for e, d in events if e == "vlm_start"]
    assert starts and set(starts) == {"mock:slow"} and kinds.count("vlm_end") == len(starts)
    # nobody listening: nothing happens, nothing breaks
    emit("plan", total=3)


def test_listener_follows_thread_pool_jobs():
    from concurrent.futures import ThreadPoolExecutor

    seen = []
    with listening(lambda e, **d: seen.append(d["i"])):
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(in_context(lambda i: emit("x", i=i)), range(4)))
        with ThreadPoolExecutor(2) as ex:  # without the wrapper the jobs are not heard
            list(ex.map(lambda i: emit("x", i=i + 10), range(2)))
    assert sorted(seen) == [0, 1, 2, 3]


def test_tracker_shows_step_and_waiting_model():
    shown = []
    t = ProgressTracker(lambda frac, desc: shown.append((frac, desc)), "Analysing", tick=0.05)
    with t:
        t("plan", total=4)
        t("agent_start", agent="vlm_analyst")
        t("vlm_start", model="ollama-qwen-small")
        time.sleep(0.2)  # the heartbeat keeps the timer moving
        t("vlm_end", model="ollama-qwen-small", seconds=0.2, ok=True)
        t("agent_end", agent="vlm_analyst")
    waiting = [d for _, d in shown if "waiting for ollama-qwen-small" in d]
    assert len(waiting) >= 3 and "vlm_analyst 1/4" in waiting[0]
    assert shown[-1][0] == 0.25 and "last: ollama-qwen-small 0s" in shown[-1][1]
    # a broken bar is ignored
    ProgressTracker(lambda *a, **k: 1 / 0)("plan", total=1)


def test_tracker_does_not_repeat_the_model_of_a_benchmark_engine():
    shown = []
    t = ProgressTracker(lambda frac, desc: shown.append(desc), "Comparing engines", total=2)
    t("engine_start", engine="ollama-qwen-small (qwen2.5vl:3b)")
    t("vlm_start", model="ollama-qwen-small")
    assert shown[-1].count("qwen") == 2 and "waiting for ollama-qwen-small (qwen2.5vl:3b)" in shown[-1]
    t("vlm_end", model="ollama-qwen-small", seconds=1.0)
    t("engine_end", engine="ollama-qwen-small (qwen2.5vl:3b)", seconds=1.0)
    assert "1/2" not in shown[-1] and t.done == 1 and not t.waiting

"""Ctrl+C ends the web UI at once, even while work that Python would wait for is still running."""

import signal
import subprocess
import sys
import time

import pytest

CHILD = """
import threading, time
from drawing_identifier.ui import quit_on_ctrl_c
quit_on_ctrl_c()
threading.Thread(target=time.sleep, args=(120,), daemon=False).start()  # Python's own exit waits for this
print("ready", flush=True)
time.sleep(120)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="sends SIGINT, which Windows delivers only to a console")
def test_ctrl_c_ends_the_app_at_once():
    child = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        start = time.time()
        child.send_signal(signal.SIGINT)
        assert child.wait(timeout=20) == 0
        assert time.time() - start < 10
    finally:
        child.kill()

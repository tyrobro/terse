"""A tiny status protocol for long jobs, so the exact state is always visible.

A job creates one StatusWriter, calls start_step()/end_step() around each stage and finish()
at the end. The status is written (atomically) as JSON to every path it was given: the file
named by the TERSE_STATUS_FILE environment variable (set by src/bench/gpu_pool.py) and any
extra path. The GPU pool reads these files to print "step 3/6, done: ppl, six, ..." live.

Standing rule for TERSE: every job that can run for more than a few minutes must use this
(or log an equivalent), print with flush, and keep step logs in separate files.
"""
import json
import os
import time
from pathlib import Path


class StatusWriter:
    def __init__(self, steps, title="", path=None, also=None):
        self.paths = [Path(p) for p in (path or os.environ.get("TERSE_STATUS_FILE"), also) if p]
        self.d = {
            "title": title, "state": "running", "steps": list(steps), "n_steps": len(steps),
            "step": None, "step_index": 0, "step_log": None, "steps_done": [], "steps_skipped": [],
            "steps_failed": [], "step_seconds": {}, "started": time.time(), "step_started": None,
            "updated": time.time(), "note": "",
        }
        self._write()

    def _write(self):
        self.d["updated"] = time.time()
        for p in self.paths:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(self.d, indent=1), encoding="utf-8")
            os.replace(tmp, p)

    def start_step(self, name, log=None):
        steps = self.d["steps"]
        self.d.update(step=name, step_index=(steps.index(name) + 1) if name in steps else self.d["step_index"] + 1,
                      step_log=str(log) if log else None, step_started=time.time())
        self._write()

    def end_step(self, name, ok=True, skipped=False):
        t0 = self.d.get("step_started")
        if t0 and not skipped:
            self.d["step_seconds"][name] = round(time.time() - t0)
        key = "steps_skipped" if skipped else ("steps_done" if ok else "steps_failed")
        self.d[key].append(name)
        if skipped:
            self.d["steps_done"].append(name)
        self.d.update(step=None, step_log=None, step_started=None)
        self._write()

    def note(self, text):
        self.d["note"] = text
        self._write()

    def finish(self, ok=True):
        self.d.update(state="done" if ok and not self.d["steps_failed"] else "failed", step=None, step_log=None)
        self._write()


def read_status(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001  (missing or half-written file)
        return None

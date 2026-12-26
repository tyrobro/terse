"""Run shell commands in parallel, one job per GPU, from inside a notebook cell.

Why: Kaggle's "T4 x2" session has two GPUs and the weekly quota counts session time, so a job
queue that keeps both busy roughly halves wall-clock time for independent runs.

How it fits a notebook: the cell calling run_jobs() blocks until every job has finished, so
"Save & Run All" behaves exactly like a normal sequential notebook. Each job gets its own
CUDA_VISIBLE_DEVICES (so --device cuda inside the job means "my GPU"), and its output goes to
its own log file; the cell prints a one-line status every `poll` seconds and the tail of each
log at the end.

Usage:
    from src.bench.gpu_pool import run_jobs
    run_jobs([("a", "python -m ... --device cuda"), ("b", "python -m ... --device cuda")])
"""
import concurrent.futures as cf
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


def run_jobs(jobs, gpus=(0, 1), log_dir="/kaggle/working/out/logs", poll=60, stagger=5.0, tail=6):
    """jobs: list of (name, shell_command). Returns {name: return_code}. Blocks until all finish."""
    names = [n for n, _ in jobs]
    assert len(set(names)) == len(names), "job names must be unique"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    free = queue.Queue()
    for g in gpus:
        free.put(g)
    lock = threading.Lock()
    state = {n: "queued" for n in names}
    results = {}
    started = {}
    last_start = [0.0]

    def worker(name, cmd):
        gpu = free.get()
        with lock:  # keep job starts apart, so two model downloads do not collide
            wait = stagger - (time.time() - last_start[0])
            last_start[0] = time.time() + max(wait, 0)
        if wait > 0:
            time.sleep(wait)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        t0 = time.time()
        with lock:
            state[name] = f"running on GPU {gpu}"
            started[name] = t0
        with open(log_dir / f"{name}.log", "w") as f:
            rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        with lock:
            results[name] = rc
            state[name] = f"done rc={rc} ({time.time() - t0:.0f}s)"
        free.put(gpu)
        return rc

    t_start = time.time()
    with cf.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(worker, n, c) for n, c in jobs]
        while not all(f.done() for f in futs):
            time.sleep(poll)
            with lock:
                running = [f"{n}[{s.split()[-1]}]" for n, s in state.items() if s.startswith("running")]
                done = sum(1 for s in state.values() if s.startswith("done"))
            print(f"[{(time.time() - t_start) / 60:5.1f} min] running: {', '.join(running) or '-'} | done {done}/{len(jobs)}", flush=True)

    print(f"\nAll jobs finished in {(time.time() - t_start) / 60:.1f} min")
    for n in names:
        print(f"\n=== {n}: {state[n]}")
        lines = (log_dir / f"{n}.log").read_text(errors="replace").splitlines()
        print("\n".join(lines[-tail:]))
    failed = [n for n, rc in results.items() if rc != 0]
    if failed:
        print(f"\n!!! FAILED jobs: {failed} (full logs in {log_dir})")
    return results

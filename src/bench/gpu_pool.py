"""Run shell commands in parallel, one job per GPU, from inside a notebook cell, with live status.

Why: Kaggle's "T4 x2" session has two GPUs and the weekly quota counts session time, so a job
queue that keeps both busy roughly halves wall-clock time for independent runs.

How it fits a notebook: the cell calling run_jobs() blocks until every job has finished, so
"Save & Run All" behaves like a normal sequential notebook. Each job gets its own
CUDA_VISIBLE_DEVICES, unbuffered output, its own log file and its own status file
(TERSE_STATUS_FILE, see src/bench/status.py).

What you see while it runs (first after ~20 s, then every `poll` seconds, also appended to
<log_dir>/pool_status.log):
    GPU utilisation / memory, and per job: GPU, step k/N and its name, steps done / failed,
    minutes spent in the step, and the last log line (the progress bar). A job whose log has
    not changed for `stall_minutes` is flagged "!! NO OUTPUT". Pressing "stop" on the cell
    kills every job it started, so no orphan keeps a GPU busy.

Usage:
    from src.bench.gpu_pool import run_jobs
    run_jobs([("a", "python -m ... --device cuda"), ("b", "python -m ... --device cuda")])
"""
import concurrent.futures as cf
import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

from src.bench.status import read_status


def _last_line(path, maxlen=150):
    """Last non-empty line of a log (progress bars use carriage returns), and the file's mtime."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            chunk = f.read().decode("utf-8", errors="replace")
        mtime = os.path.getmtime(path)
    except OSError:
        return "", None
    parts = [p.strip() for p in re.split(r"[\r\n]+", chunk) if p.strip()]
    line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", parts[-1]) if parts else ""
    return (line[:maxlen] + "...") if len(line) > maxlen else line, mtime


def _gpu_summary():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return ""
    cells = []
    for ln in out.strip().splitlines():
        try:
            i, util, used, total = [x.strip() for x in ln.split(",")]
            cells.append(f"GPU{i} {util}% {int(used) / 1024:.1f}/{int(total) / 1024:.1f} GB")
        except ValueError:
            pass
    return " | ".join(cells)


def _job_lines(name, info, status_path, log_path, now, stall_s):
    st = read_status(status_path)
    if info["state"] == "queued":
        return [f"  {name:<24} queued"]
    gpu = f"GPU{info['gpu']}"
    elapsed = f"{((info.get('t1') or now) - info['t0']) / 60:.1f} min"
    if info["state"] == "done":
        head = f"  {name:<24} {gpu} FINISHED rc={info['rc']} in {elapsed}"
    else:
        head = f"  {name:<24} {gpu} running {elapsed}"
    progress_log = log_path
    if st and st.get("n_steps"):
        done = ",".join(st["steps_done"]) or "-"
        if st.get("step"):
            in_step = (now - (st.get("step_started") or now)) / 60
            head += f" | step {st['step_index']}/{st['n_steps']} '{st['step']}' ({in_step:.1f} min in step) | done: {done}"
            progress_log = st.get("step_log") or log_path
        else:
            head += f" | steps done: {done}"
        if st["steps_failed"]:
            head += f" | !! FAILED: {','.join(st['steps_failed'])}"
    line, mtime = _last_line(progress_log)
    out = [head]
    if info["state"] != "done":
        if line:
            out.append(f"      > {line}")
        if mtime is not None and now - mtime > stall_s:
            out.append(f"      !! NO OUTPUT for {(now - mtime) / 60:.1f} min (job may be hung or in a long silent phase)")
    return out


def run_jobs(jobs, gpus=(0, 1), log_dir="/kaggle/working/out/logs", poll=120, stagger=5.0, tail=20,
             first_poll=20, stall_minutes=10):
    """jobs: list of (name, shell_command). Returns {name: return_code}. Blocks until all finish."""
    names = [n for n, _ in jobs]
    assert len(set(names)) == len(names), "job names must be unique"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    free = queue.Queue()
    for g in gpus:
        free.put(g)
    lock = threading.Lock()
    info = {n: {"state": "queued", "gpu": None, "t0": None, "rc": None} for n in names}
    procs = {}
    last_start = [0.0]
    stopping = threading.Event()

    def worker(name, cmd):
        gpu = free.get()
        try:
            if stopping.is_set():
                return -1
            with lock:  # keep job starts apart, so two model downloads do not collide
                wait = stagger - (time.time() - last_start[0])
                last_start[0] = time.time() + max(wait, 0)
            if wait > 0:
                time.sleep(wait)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                       TERSE_STATUS_FILE=str(log_dir / f"{name}.status.json"))
            with lock:
                info[name].update(state="running", gpu=gpu, t0=time.time())
            with open(log_dir / f"{name}.log", "w") as f:
                p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env,
                                     preexec_fn=os.setsid if hasattr(os, "setsid") else None)
                procs[name] = p
                rc = p.wait()
            with lock:
                info[name].update(state="done", rc=rc, t1=time.time())
            return rc
        except Exception as e:  # noqa: BLE001
            with lock:
                info[name].update(state="done", rc=-1, t0=info[name]["t0"] or time.time())
            (log_dir / f"{name}.log").write_text(f"pool error: {type(e).__name__}: {e}\n")
            return -1
        finally:
            free.put(gpu)

    def snapshot(t_start):
        now = time.time()
        with lock:
            snap = {n: dict(v) for n, v in info.items()}
        lines = [f"[{(now - t_start) / 60:6.1f} min | {time.strftime('%H:%M:%S')}] {_gpu_summary()}"]
        for n in names:
            lines += _job_lines(n, snap[n], log_dir / f"{n}.status.json", log_dir / f"{n}.log", now, stall_minutes * 60)
        text = "\n".join(lines)
        print(text + "\n", flush=True)
        with open(log_dir / "pool_status.log", "a") as f:
            f.write(text + "\n\n")

    t_start = time.time()
    ex = cf.ThreadPoolExecutor(max_workers=len(gpus))
    futs = [ex.submit(worker, n, c) for n, c in jobs]
    try:
        next_poll = t_start + first_poll
        while not all(f.done() for f in futs):
            time.sleep(1)
            if time.time() >= next_poll:
                snapshot(t_start)
                next_poll = time.time() + poll
    except KeyboardInterrupt:
        stopping.set()
        for n, p in list(procs.items()):
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:  # noqa: BLE001
                    p.terminate()
        ex.shutdown(wait=False, cancel_futures=True)
        print("\n!!! Interrupted: every job started by this cell was sent SIGTERM (GPUs should free up in a few seconds).", flush=True)
        raise
    ex.shutdown(wait=True)

    print(f"All jobs finished in {(time.time() - t_start) / 60:.1f} min\n")
    snapshot(t_start)
    bad = []
    for n in names:
        st = read_status(log_dir / f"{n}.status.json")
        print(f"=== {n}: rc={info[n]['rc']}")
        if st and st.get("step_seconds"):
            print("    step minutes:", ", ".join(f"{k} {v / 60:.1f}" for k, v in st["step_seconds"].items()))
        lines = (log_dir / f"{n}.log").read_text(errors="replace").splitlines()
        print("\n".join(lines[-tail:]))
        if info[n]["rc"] != 0 or (st and st.get("steps_failed")):
            bad.append(n)
    if bad:
        print(f"\n!!! FAILED jobs: {bad} (full logs in {log_dir})")
    return {n: info[n]["rc"] for n in names}

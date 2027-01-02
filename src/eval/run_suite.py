"""Run the full, frozen evaluation suite on ONE model and write a summary.json.

Steps (each skipped if already done, so an interrupted run can simply be started again):
  ppl      full-file WikiText-2 perplexity (2048-token windows, second half scored)
  six      six zero-shot tasks (the fixed metrics in src/eval/summarize.py)
  struct   structured-output probe (1000 items)
  needle   needle-in-a-haystack probe (180 items)
  triviaqa TriviaQA, 5-shot, first 2000 questions
  mmlu     MMLU cloze (mmlu_continuation), 0-shot, first 100 questions per subject

Usage (repo root; --model is a local HF directory or a Hub id):
    python -m src.eval.run_suite --model Qwen/Qwen3-0.6B-Base --tag fp_qwen3base --out /kaggle/working/out/suites
    python -m src.eval.run_suite --model ... --tag smoke --out ... --smoke      # tiny sizes, checks the plumbing
    python -m src.eval.run_suite --model ... --tag t --out ... --dry-run         # print the commands only
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from src.bench.status import StatusWriter
from src.eval.summarize import ORDER, read_run

SIX = ",".join(ORDER)
STEPS = ["ppl", "six", "struct", "needle", "triviaqa", "mmlu"]


def build_steps(a, gen_model=None):
    out = Path(a.out) / a.tag
    py, sm = sys.executable, a.smoke
    lm = lambda tasks, shots, limit, sub, model=None: [  # noqa: E731
        py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", f"pretrained={model or a.model},dtype={a.dtype}",
        "--tasks", tasks, "--num_fewshot", str(shots), "--batch_size", "auto", "--device", a.device,
        "--output_path", str(out / sub), *(["--limit", str(limit)] if limit else []),
    ]
    return out, {
        "ppl": [py, "-m", "src.eval.perplexity", "--model", a.model, "--chunks", "4" if sm else "-1",
                "--device", a.device, "--dtype", a.dtype],
        "six": lm(SIX, 0, 20 if sm else None, "lmeval_six"),
        "struct": [py, "-m", "src.eval.struct_probe", "--model", a.model, "--device", a.device, "--dtype", a.dtype,
                   "--n", "40" if sm else "1000", "--out", str(out / "probe_struct.json")],
        "needle": [py, "-m", "src.eval.needle_probe", "--model", a.model, "--device", a.device, "--dtype", a.dtype,
                   "--per-cell", "2" if sm else "20", "--out", str(out / "probe_needle.json")],
        # cap generation at 32 new tokens: answers are short, and a collapsed model that never emits a stop
        # sequence would otherwise generate for every question up to the cap (harness default 256: ~7 s each).
        # NOTE: lm-eval turns this cap into generate(max_length=...), and HF lets a model's own generation_config
        # max_new_tokens (Qwen3: 2048) override it. gen_model is therefore a copy whose generation_config has no
        # max_new_tokens (see generation_safe_model).
        "triviaqa": lm("triviaqa", 5, 20 if sm else 2000, "lmeval_triviaqa", model=gen_model) + ["--gen_kwargs", "max_gen_toks=32"],
        "mmlu": lm("mmlu_continuation", 0, 5 if sm else 100, "lmeval_mmlu"),
    }


def fingerprint(a) -> dict:
    """What a finished step must match to be reused: same model, dtype, size mode and weight file."""
    fp = {"model": a.model, "dtype": a.dtype, "smoke": bool(a.smoke)}
    w = Path(a.model) / "model.safetensors"
    if w.exists():
        st = w.stat()
        fp.update(weights_size=st.st_size, weights_mtime=int(st.st_mtime))
    return fp


def generation_safe_model(a, out_root) -> str:
    """Return a model path whose generation_config has no max_new_tokens.

    lm-eval converts the generation cap into generate(max_length=...), and HF gives a generation_config
    max_new_tokens priority over max_length, so the cap is silently ignored for such models (Qwen3 ships
    max_new_tokens=2048). Local model directories are edited in place; for a Hub id we build a directory of
    symlinks to the cached snapshot plus a patched generation_config.json.
    """
    p = Path(a.model)
    try:
        if p.is_dir():
            gc = p / "generation_config.json"
            if not gc.exists():
                return a.model
            cfg = json.loads(gc.read_text())
            if "max_new_tokens" in cfg:
                cfg.pop("max_new_tokens")
                gc.write_text(json.dumps(cfg, indent=2))
                print(f"[suite] removed max_new_tokens from {gc} so the generation cap applies", flush=True)
            return a.model
        from huggingface_hub import hf_hub_download, snapshot_download

        try:
            cfg = json.loads(Path(hf_hub_download(a.model, "generation_config.json")).read_text())
        except Exception:  # noqa: BLE001  (no generation_config.json in the repo)
            return a.model
        if "max_new_tokens" not in cfg:
            return a.model
        snap = Path(snapshot_download(a.model))
        dst = Path(out_root) / "_patched_models" / a.model.replace("/", "__")
        dst.mkdir(parents=True, exist_ok=True)
        for f in snap.iterdir():
            link = dst / f.name
            if f.name == "generation_config.json" or link.exists():
                continue
            try:
                link.symlink_to(f.resolve())
            except OSError:
                import shutil

                shutil.copy(f, link)
        cfg.pop("max_new_tokens")
        (dst / "generation_config.json").write_text(json.dumps(cfg, indent=2))
        print(f"[suite] {a.model} sets max_new_tokens in its generation_config; using patched copy {dst}", flush=True)
        return str(dst)
    except Exception as e:  # noqa: BLE001
        print(f"[suite] WARNING: could not make a generation-safe model ({type(e).__name__}: {e}); the TriviaQA cap may not apply", flush=True)
        return a.model


def cmd_hash(argv) -> str:
    """Identifies the exact step command (arguments only, not the python path)."""
    return hashlib.sha1(" ".join(argv[1:]).encode()).hexdigest()[:10]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def check_marker(marker: Path, fp: dict):
    """Returns (reuse: bool, message)."""
    age_h = (time.time() - marker.stat().st_mtime) / 3600
    try:
        data = json.loads(marker.read_text())
        same = data.get("fingerprint") == fp
    except Exception:  # noqa: BLE001
        return True, f"LEGACY marker written {age_h:.1f} h ago (cannot verify it matches this model): reusing; use --fresh to redo"
    if same:
        return True, f"already done {age_h:.1f} h ago for this exact model and settings (commit {data.get('commit')}): skipping"
    return False, f"marker from {age_h:.1f} h ago was made with different model/settings/command: re-running"


def collect_summary(out_dir) -> dict:
    out = Path(out_dir)
    s = {}
    ppl = out / "ppl.txt"
    if ppl.exists():
        m = re.search(r"PPL = ([\d.]+) \+/- ([\d.]+)", ppl.read_text(errors="replace"))
        if m:
            s["wikitext2_ppl"], s["wikitext2_ppl_err"] = float(m.group(1)), float(m.group(2))
    for key, sub in (("six", "lmeval_six"), ("triviaqa", "lmeval_triviaqa"), ("mmlu", "lmeval_mmlu")):
        if (out / sub).exists():
            try:
                run = read_run(str(out / sub))
            except Exception as e:  # noqa: BLE001
                s[f"{key}_error"] = f"{type(e).__name__}: {e}"
                continue
            if key == "six":
                s["tasks"] = {t: round(100 * v[0], 2) for t, v in run.items() if t in ORDER}
                if all(t in run for t in ORDER):
                    s["six_task_average"] = round(100 * sum(run[t][0] for t in ORDER) / len(ORDER), 2)
            else:
                for t, v in run.items():
                    if t in ("triviaqa", "mmlu_continuation"):
                        s[t] = round(100 * v[0], 2)
    for key, f in (("struct", "probe_struct.json"), ("needle", "probe_needle.json")):
        if (out / f).exists():
            j = json.loads((out / f).read_text())
            s[key] = {k: round(100 * v, 2) for k, v in j.items() if isinstance(v, float)}
            if key == "needle":
                s["needle_by_length"] = {k: round(100 * v, 1) for k, v in j.get("by_length", {}).items()}
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--only", default=None, help="comma list of steps to run (default: all)")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes: checks the plumbing, numbers are meaningless")
    ap.add_argument("--fresh", action="store_true", help="ignore and delete finished-step markers, redo everything selected")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    wanted = a.only.split(",") if a.only else STEPS
    gen_model = a.model
    if "triviaqa" in wanted and not a.dry_run:
        gen_model = generation_safe_model(a, a.out)
    out, cmds = build_steps(a, gen_model)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    failed = []
    run_steps = [n for n in STEPS if n in wanted]
    status = None if a.dry_run else StatusWriter(run_steps, title=a.tag, also=out / "status.json")
    child_env = dict(os.environ, PYTHONUNBUFFERED="1")  # so step logs are live, not block-buffered
    fp, commit = fingerprint(a), git_commit()
    print(f"[suite] {a.tag}: model={a.model} dtype={a.dtype} smoke={a.smoke} commit={commit} steps={run_steps}", flush=True)
    t_all = time.time()
    for name in run_steps:
        marker, log = out / f"done.{name}", out / ("ppl.txt" if name == "ppl" else f"logs/{name}.log")
        if a.fresh and marker.exists() and not a.dry_run:
            marker.unlink()
        if marker.exists():
            reuse, msg = check_marker(marker, dict(fp, cmd=cmd_hash(cmds[name])))
            print(f"[{name}] {msg}", flush=True)
            if reuse:
                if status:
                    status.start_step(name, log)
                    status.end_step(name, skipped=True)
                continue
        print(f"[{name}] ({run_steps.index(name) + 1}/{len(run_steps)}) {time.strftime('%H:%M:%S')} {' '.join(cmds[name])}", flush=True)
        if a.dry_run:
            continue
        status.start_step(name, log)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(cmds[name], stdout=f, stderr=subprocess.STDOUT, env=child_env).returncode
        print(f"[{name}] finished rc={rc} in {(time.time() - t0) / 60:.1f} min", flush=True)
        if rc == 0:
            marker.write_text(json.dumps({"fingerprint": dict(fp, cmd=cmd_hash(cmds[name])), "commit": commit, "finished": time.time()}))
        else:
            failed.append(name)
            print(f"[{name}] FAILED (rc={rc}); last log lines:\n" + "\n".join(log.read_text(errors="replace").splitlines()[-12:]), flush=True)
        status.end_step(name, ok=(rc == 0))
        summary = collect_summary(out)  # write partial results after every step
        summary["meta"] = {"model": a.model, "tag": a.tag, "commit": commit, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if status:
        status.finish(ok=not failed)
        print(f"[suite] {a.tag}: {len(run_steps) - len(failed)}/{len(run_steps)} steps ok in {(time.time() - t_all) / 60:.1f} min", flush=True)
    if not a.dry_run:
        print("\nSUMMARY", json.dumps(collect_summary(out), indent=2))
        if failed:
            print(f"\n!!! FAILED STEPS: {failed} (logs in {out / 'logs'} and {out / 'ppl.txt'})")
            sys.exit(1)


if __name__ == "__main__":
    main()

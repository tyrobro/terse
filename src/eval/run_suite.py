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
import json
import re
import subprocess
import sys
from pathlib import Path

from src.eval.summarize import ORDER, read_run

SIX = ",".join(ORDER)
STEPS = ["ppl", "six", "struct", "needle", "triviaqa", "mmlu"]


def build_steps(a):
    out = Path(a.out) / a.tag
    py, sm = sys.executable, a.smoke
    lm = lambda tasks, shots, limit, sub: [  # noqa: E731
        py, "-m", "lm_eval", "run", "--model", "hf", "--model_args", f"pretrained={a.model},dtype={a.dtype}",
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
        "triviaqa": lm("triviaqa", 5, 20 if sm else 2000, "lmeval_triviaqa"),
        "mmlu": lm("mmlu_continuation", 0, 5 if sm else 100, "lmeval_mmlu"),
    }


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
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out, cmds = build_steps(a)
    wanted = a.only.split(",") if a.only else STEPS
    (out / "logs").mkdir(parents=True, exist_ok=True)
    failed = []
    for name in STEPS:
        if name not in wanted:
            continue
        marker, log = out / f"done.{name}", out / ("ppl.txt" if name == "ppl" else f"logs/{name}.log")
        if marker.exists():
            print(f"[{name}] already done, skipping")
            continue
        print(f"[{name}] {' '.join(cmds[name])}", flush=True)
        if a.dry_run:
            continue
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(cmds[name], stdout=f, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            marker.write_text("ok\n")
        else:
            failed.append(name)
            print(f"[{name}] FAILED (rc={rc}); last log lines:\n" + "\n".join(log.read_text(errors="replace").splitlines()[-12:]))
        summary = collect_summary(out)  # write partial results after every step
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if not a.dry_run:
        print("\nSUMMARY", json.dumps(collect_summary(out), indent=2))
        if failed:
            print(f"\n!!! FAILED STEPS: {failed} (logs in {out / 'logs'} and {out / 'ppl.txt'})")
            sys.exit(1)


if __name__ == "__main__":
    main()
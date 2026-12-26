"""Summarise lm-evaluation-harness results using ONE fixed metric per task.

The metric choice below is part of the experimental design: it is committed once and
never changed (see the README decision log). Standard error comes from the harness.

Usage (run from the repo root):
    python -m src.eval.summarize results\\raw\\lmeval_qwen3base_fp32
    python -m src.eval.summarize runA.json runB.json --names fp32 a0 --csv results\\summary.csv

A directory argument is searched for results_*.json files and the newest one is used.
"""
import argparse
import csv
import json
from pathlib import Path

# One metric per task. acc_norm where the harness offers it, plain acc otherwise.
METRIC = {
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
    "boolq": "acc",
    "piqa": "acc_norm",
    "hellaswag": "acc_norm",
    "winogrande": "acc",
}
ORDER = list(METRIC)

# Extra tasks: reported next to the table but NOT part of the six-task average.
# Each entry lists the result keys to try, in order.
EXTRA = {
    "triviaqa": ["exact_match,remove_whitespace", "exact_match,none", "exact_match"],
    "mmlu_continuation": ["acc,none", "acc"],  # group aggregate: the harness does not aggregate acc_norm
}


def _stderr_key(key: str) -> str:
    return key.replace(",", "_stderr,", 1) if "," in key else key + "_stderr"


def find_results(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    files = sorted(p.rglob("results_*.json"))
    if not files:
        raise FileNotFoundError(f"no results_*.json under {p}")
    return files[-1]


def read_run(path: str) -> dict:
    """Return {task: (value, stderr)} for the tasks in METRIC that are present."""
    data = json.loads(find_results(path).read_text(encoding="utf-8"))
    results = data["results"]
    out = {}
    for task, metric in METRIC.items():
        r = results.get(task)
        if r is None:
            continue
        value = r.get(f"{metric},none", r.get(metric))
        err = r.get(f"{metric}_stderr,none", r.get(f"{metric}_stderr"))
        if value is None:
            raise KeyError(f"{task}: metric {metric} not found in {sorted(r)}")
        out[task] = (float(value), None if err in (None, "N/A") else float(err))
    for task, keys in EXTRA.items():
        r = results.get(task)
        if r is None and task == "mmlu_continuation":  # fall back to the shortest group-like key
            cands = [k for k in results if "mmlu" in k and "continuation" in k and "::" not in k]
            r = results[min(cands, key=len)] if cands else None
        if r is None:
            continue
        key = next((k for k in keys if k in r), None)
        if key is None:
            continue
        err = r.get(_stderr_key(key))
        out[task] = (float(r[key]), None if err in (None, "N/A") else float(err))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    names = args.names or [Path(p).name.replace(".json", "") for p in args.paths]
    if len(names) != len(args.paths):
        raise SystemExit("--names must have one entry per path")
    runs = [read_run(p) for p in args.paths]

    rows = []
    for task in ORDER:
        row = [task, METRIC[task]]
        for run in runs:
            if task in run:
                v, e = run[task]
                row.append(f"{100 * v:.1f}" + (f" ± {100 * e:.1f}" if e is not None else ""))
            else:
                row.append("n/a")
        rows.append(row)
    avg_row = ["average (6 tasks)", ""]
    for run in runs:
        if all(t in run for t in ORDER):
            avg_row.append(f"{100 * sum(run[t][0] for t in ORDER) / len(ORDER):.1f}")
        else:
            avg_row.append("incomplete")
    rows.append(avg_row)
    for task in EXTRA:
        if any(task in run for run in runs):
            row = [f"{task} (extra)", EXTRA[task][0].split(",")[0]]
            for run in runs:
                if task in run:
                    v, e = run[task]
                    row.append(f"{100 * v:.1f}" + (f" ± {100 * e:.1f}" if e is not None else ""))
                else:
                    row.append("n/a")
            rows.append(row)

    header = ["task", "metric"] + names
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    for r in [header, ["-" * w for w in widths]] + rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()

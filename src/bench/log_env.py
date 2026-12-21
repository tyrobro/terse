"""Record the machine and toolchain details every benchmark needs to be reproducible.

Usage (run from the repo root):
    python -m src.bench.log_env                     # writes results/env.json
    python -m src.bench.log_env --out results/env_laptop.json

Logs: OS, CPU model, core counts, RAM, Python, this repo's git SHA, the llama.cpp commit
(third_party/llama.cpp) and its CMake build settings. Missing pieces are recorded as null.
"""
import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LLAMA = REPO / "third_party" / "llama.cpp"
CACHE_KEYS = [
    "CMAKE_GENERATOR",
    "CMAKE_BUILD_TYPE",
    "CMAKE_CXX_COMPILER",
    "GGML_NATIVE",
    "GGML_OPENMP",
    "GGML_AVX2",
    "GGML_AVX512",
    "GGML_AVX_VNNI",
    "GGML_FMA",
    "LLAMA_CURL",
]


def run(cmd, cwd=None):
    """Run a command and return stripped stdout, or None on any failure."""
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def cpu_name():
    system = platform.system()
    if system == "Windows":
        return run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
            ]
        )
    if system == "Linux":
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            return None
    if system == "Darwin":
        return run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return platform.processor() or None


def git_info(path):
    if not (Path(path) / ".git").exists():
        return None
    sha = run(["git", "rev-parse", "HEAD"], cwd=path)
    dirty = run(["git", "status", "--porcelain"], cwd=path)
    return {"sha": sha, "dirty": bool(dirty) if dirty is not None else None}


def cmake_cache(build_dir):
    cache = Path(build_dir) / "CMakeCache.txt"
    if not cache.exists():
        return None
    wanted = {}
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^([A-Za-z0-9_]+):[A-Z]+=(.*)$", line)
        if m and m.group(1) in CACHE_KEYS:
            wanted[m.group(1)] = m.group(2)
    return wanted


def memory_gb():
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        return None


def core_counts():
    try:
        import psutil

        return psutil.cpu_count(logical=False), psutil.cpu_count(logical=True)
    except Exception:
        return None, os.cpu_count()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "env.json"))
    args = ap.parse_args()

    physical, logical = core_counts()
    info = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": cpu_name(),
        "physical_cores": physical,
        "logical_cores": logical,
        "ram_gb": memory_gb(),
        "repo": git_info(REPO),
        "llama_cpp": git_info(LLAMA),
        "llama_cpp_build": cmake_cache(LLAMA / "build"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
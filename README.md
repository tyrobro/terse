# ternary-budget

Turning a small pretrained LLM into a ternary (1.58-bit) model with a small token budget,
comparing PTQ, short QAT + distillation, and a hybrid, then measuring CPU cost.
Plan: see the project document ("Ternary LLM on free GPUs: PTQ vs QAT vs hybrid").

## Where things run

| Where | What |
| --- | --- |
| Windows laptop (CPU only) | repo, conversion to GGUF, llama.cpp / bitnet.cpp builds, CPU benchmarks, small tests |
| Kaggle / Colab (T4 GPUs) | QAT + distillation training, GPU-side PTQ calibration |

## Local setup (Windows)

    conda create -n ternary python=3.10 -y
    conda activate ternary
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements-local.txt
    pip freeze > environment.lock

## Decision log

Write each Phase 0 decision here with the date and the evidence.

- (pending) Primary model, decided from `python -m src.export.check_block_compat <model>` output.
- (pending) Architecture variant V1 or V2, decided from the smoke test.

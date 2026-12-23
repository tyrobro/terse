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

- 2026-12-21 Primary model: Qwen3-0.6B. SmolLM2-360M (hidden size 960) fails the 256-wide block check; its smoke-test TQ2_0 file kept only ffn_down as TQ2_0 and stored six layer types as Q4_0. Qwen3-0.6B stores all seven layer types as TQ2_0. Evidence: results/raw/step3_inspect_*.txt
- 2026-12-21 Architecture: V1 (stock). V1 converts and runs in llama.cpp; V2 (extra SubLN weights) fails in convert_hf_to_gguf.py with "Can not map tensor 'model.layers.0.mlp.down_subln.weight'". V2 stays an ablation and would need a llama.cpp change.
- 2026-12-21 Build: llama.cpp 336d459 built with MSVC /arch:AVX2 (via native detection). The final benchmark build is decided in Phase 7.
- 2026-12-21 Reporting: always give two sizes. Qwen3-0.6B TQ2_0 = 230 MiB total, of which 121.7 MiB is the token embedding (Q6_K) and 108.3 MiB the ternary block weights.
- 2026-12-21 bitnet.cpp (Windows): builds only with -DBUILD_SHARED_LIBS=OFF (otherwise linker error undefined symbol quantize_i2_s, upstream issue 595). Its llama-quantize rejects I2_S in the current repo state, so setup_env.py cannot produce an I2_S file from a checkpoint. Ran Microsoft's prebuilt BitNet-b1.58-2B-4T I2_S file with llama-bench as a kernel speed reference only (the file reports itself as Q1_0, probably a wrong file_type tag). bitnet.cpp is parked; llama.cpp TQ2_0 is the primary deployment path.
- 2026-12-21 Model variant: Qwen3-0.6B-Base (pretrained only) is the working model; the post-trained Qwen3-0.6B is not used for the study.
- 2026-12-21 Eval metrics (fixed, never changed): zero-shot; arc_easy acc_norm, arc_challenge acc_norm, boolq acc, piqa acc_norm, hellaswag acc_norm, winogrande acc; average over these six. WikiText-2 perplexity follows llama-perplexity (2048-token windows, second half scored); PyTorch fp32 and llama.cpp F16 agree to 4 digits (10.7707 vs 10.7710 on 20 chunks).

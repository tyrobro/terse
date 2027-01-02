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
- 2026-12-23 Pipeline check: Qwen3-0.6B-Base six-task average is 58.1 on laptop CPU and on Kaggle T4 GPU (per-task values agree within 0.05 points); full eval takes 41 min on the GPU vs 3.6 h on CPU. SmolLM2-360M vs its model card (card used lighteval): HellaSwag 56.3 vs 54.5, PIQA 72.0 vs 71.7, ARC avg 53.2 vs 53.0, WinoGrande 59.0 vs 52.5. WinoGrande gap is open: attributed to harness differences, not verified.
- 2026-12-23 Probes (fixed): structured output = src/eval/struct_probe.py, 1000 held-out items (seed 1234; 500 extraction, 500 tool selection), 3-shot from seed 7, greedy, first line scored. Needle = src/eval/needle_probe.py, lengths 512/1024/2048 x depths 0.1/0.5/0.9 x 20 items (seed 4321). TriviaQA 5-shot exact_match on the first 2000 questions; MMLU cloze (mmlu_continuation) 0-shot acc_norm, first 100 questions per subject. Both are reported outside the six-task average.
- 2026-12-24 Correction: MMLU cloze metric is the group-level acc (the harness does not aggregate acc_norm). Kaggle jobs run through src/bench/gpu_pool.py, one job per GPU. Primary-model choice (Qwen3-0.6B-Base vs SmolLM2-360M) is open until the Phase 2 throughput pilot.
- 2026-12-24 No-training floor (A0, naive per-tensor absmean) on the frozen suite: Qwen3-0.6B-Base ppl 2.41e6, six-task avg 35.9, TriviaQA 0.05, MMLU cloze 22.75, valid JSON 0, needle 0; SmolLM2-360M ppl 1.79e6, six-task avg 38.5, valid JSON 0, needle 0 (TriviaQA/MMLU not run: floor shown by Qwen3). Run logging policy: long jobs write step status (src/bench/status.py) and are launched through src/bench/gpu_pool.py.
- 2026-12-29 TriviaQA generation is capped at 32 new tokens (run_suite.py). Reason: a collapsed model (A0 SmolLM2) never emits a stop sequence and generated the harness default of 256 tokens per question (about 7 s each, about 4 h estimated). The frozen FP32 TriviaQA baselines (20.1, 27.3) were measured without the cap; a capped re-run (step 11) checks they are unchanged. A0 SmolLM2 TriviaQA was not run (floor shown by Qwen3 A0: 0.05).
- 2026-12-30 A0 floor complete: SmolLM2-360M A0 MMLU cloze 22.6 (chance 25; Qwen3 A0 22.75). TriviaQA cap check: SmolLM2 FP32 unchanged with max_gen_toks=32 (27.3). For Qwen3 the check was inconclusive: its generation_config max_new_tokens=2048 overrode the cap (HF warning in the log). run_suite now sets max_new_tokens=32 explicitly and ties finished-step markers to the exact command; Qwen3 recheck pending (step 12).
- 2026-12-30 TriviaQA cap, correct fix: lm-eval converts the cap into generate(max_length=...) and drops max_new_tokens, and HF lets a model's generation_config max_new_tokens (Qwen3: 2048) override max_length, so the cap never applied to Qwen3 (HF warning 'Both max_new_tokens (=2048) and max_length' in the logs). run_suite now runs TriviaQA on a model copy whose generation_config has no max_new_tokens. Earlier statement that the cap halved TriviaQA time was wrong (healthy models: same time). SmolLM2 capped check valid (27.3 = 27.3); Qwen3 capped check pending step 12 rerun.

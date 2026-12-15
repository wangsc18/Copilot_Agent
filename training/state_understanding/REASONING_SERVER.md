# Partner reasoning v1: server baseline

## Start here

Extract the package next to the old `state_understanding` folder, not over it.
The new top-level folder is `partner_reasoning_v1`.
Use the existing Python 3.12 `qwen35` environment and vLLM 0.17.1. Do not reinstall torch or change the GPU environment.

```bash
conda activate qwen35
cd /data/wsc/data/Agent/partner_reasoning_v1
CUDA_VISIBLE_DEVICES=0 bash run_base_reasoning.sh
```

The script defaults to the already downloaded model at `/data/wsc/data/Agent/models/Qwen3-8B`.
It first runs the real tokenizer audit, then automatically starts a localhost BF16 vLLM server,
evaluates the entire **validation** split with thinking off, saves outputs after every request,
and stops its own server when finished. It does not run the test split or train a model.

To keep running after SSH disconnects:

```bash
nohup bash run_base_reasoning.sh > base_reasoning_v1.log 2>&1 &
tail -f base_reasoning_v1.log
```

Run only one of these launch methods. GPU 0 is used by default; set `CUDA_VISIBLE_DEVICES` before launching to choose a different free GPU.
If the model lives elsewhere, set `MODEL` before launching. A rerun needs a new result folder, for example `BASE_OUTPUT=results/base_reasoning_v1_retry bash run_base_reasoning.sh`.

## Results to return

Return the whole `results/qwen3_8b_base_reasoning_v1` folder, plus `results/reasoning_v1_token_audit.json`.

- `run.json`: frozen model path, prompt/data versions, engine, limits and settings.
- `predictions.jsonl`: original model text, reference labels, per-request scores and latency.
- `metrics.json`: overall and per-task results; legacy and new semantic scopes are separate.
- `errors.jsonl`: failed examples.
- `server.log`: vLLM startup/runtime output. The first startup may compile kernels.

The default is a single RTX 3090, BF16, greedy, thinking disabled, a 9,216-token serving context and a 768-token output budget. There is no output repair or answer-based option filtering.
New tasks use global JSON type/enum constraints; the same constraints must be used for Base, API and fine-tuned comparisons.
The schema does not select the correct answer for an individual example. Legacy questions keep their existing prompt/scoring contracts.

## What changed in the data

See `data/DATASET.md`, `data/construction_report.json` and `data/examples.json`.

- Preserve original state and control QA for continuity.
- Replace old partner extraction and exact-future questions with situation, behavior, goal-alignment and intent-evidence tasks.
- Reuse only causal past observation windows and the original session/date split.
- Give the same observation alternative explicit targets and an absent-target condition.
- Mark all added goals and candidate intentions as constructed, not recorded dialogue.
- No audio, future control, future state or genuine human-intent labels are added.

The labels are transparent programmatic weak supervision. They test whether a model can interpret signed attitude, distinguish control activity from state response, reason about progress, and separate explicit scenario goals from uncertain hypotheses.
They do **not** establish that the model knows a real pilot's intention, the true causal effect of a control, or the best collaborative response. Free-text explanations are saved but not automatically scored for semantic correctness.
These historical sessions have already been inspected in earlier work; a later final generalization claim needs new sessions.

## Training update: train, BF16 merge, then matched validation

The code-only training update can be extracted over the existing `partner_reasoning_v1` folder.
It does not replace `data/`, Base predictions, model weights or previous runs.
Keep the existing environment and already audited data. No dependency installation or repeat Base run is needed.

```bash
conda activate qwen35
cd /data/wsc/data/Agent/partner_reasoning_v1
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 nohup bash run_train_and_validate_reasoning.sh > train_reasoning_v1.log 2>&1 &
tail -f train_reasoning_v1.log
```

This runs the following three stages in order, stopping if a stage fails:

1. Start a new QLoRA adapter from the original Qwen3-8B, not from the old partner adapter: 8,392 training examples, one epoch, rank 16 / alpha 32, learning rate 1e-4, eight GPUs and effective batch 32.
2. Merge `runs/qwen3_8b_reasoning_v1/adapter` into the original BF16 base and save `runs/qwen3_8b_reasoning_v1/merged_bf16`. This needs additional disk space for a full BF16 model (about 16 GB).
3. Release the training processes and evaluate all 2,444 validation questions on GPU 0 through vLLM. Keep the Base settings: thinking off, greedy, max context 9,216, output budget 768, no prefix caching and the same task-wide schemas. No test evaluation.

Fine-tuned validation results: `results/qwen3_8b_reasoning_v1_validation/`.
Return that folder plus `runs/qwen3_8b_reasoning_v1/{run.json,train_metrics.json,history.json}`. Adapter/merged weights do not need to be transferred for result analysis.

Separate stages, when needed:

```bash
bash run_train_reasoning.sh
bash run_validate_reasoning.sh
```

`TRAIN_OUTPUT` changes the run folder for both scripts. `FINETUNED_OUTPUT` changes the validation result folder. `VALIDATION_GPU` selects the physical GPU for export and validation (default 0).
Use a new training/result folder for a new run; existing runs are never overwritten.
Do not train and validate on the same occupied GPU concurrently.

## Local API validation

The local API evaluator uses the unchanged prompts, labels, scorer and 768-token output budget.
For new semantic tasks, DeepSeek's Responses API accepts the same task-wide JSON Schema as vLLM; legacy questions remain text output.
This is an explicit transport choice, not a silent fallback from unsupported schema parameters on Chat Completions.
The protocol does not use per-example reference answers to constrain generation.
Reference: https://api-docs.deepseek.com/api/create-response/ .

From the Windows repository root, using the existing virtual environment and `.env`:

```powershell
.\venv\Scripts\python.exe -X utf8 training/state_understanding/evaluate_api.py --data outputs/state_understanding/vr_partner_reasoning_v1 --transport responses --split validation --max-new-tokens 768 --workers 8 --timeout 60 --output training/state_understanding/results/api_reasoning_v1_validation
```

Add `--resume` with exactly the same arguments to finish an interrupted run. Completed API error records remain counted as failures; they are not silently repaired or retried.

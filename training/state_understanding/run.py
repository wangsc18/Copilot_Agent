"""Standalone server workflow: audit, train, evaluate, compare. See README.md."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import time

from common import (CONTRACT_VERSION, PROMPT_VERSION, CONTRACTS, data_report, dataset_metadata,
                    encode_example, evaluation_pairs, load_data, prompt_ids,
                    read_jsonl, save_json, score_response, summarize_predictions)


def tokenizer_for(model, revision):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def cuda_model(model, revision, quantization, training=False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("Run training/evaluation on the CUDA server, not the agent's CPU environment")
    device = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("These presets require BF16-capable GPUs (RTX 3090 or A100)")
    options = {}
    if quantization == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    result = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, trust_remote_code=False, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device}, **options)
    result.config.use_cache = not training
    return result


def inference_model(model, revision, quantization, adapter=None, adapter_dtype="default", merge_adapter=False):
    """Keep the existing path by default; opt into deployment changes explicitly."""
    if adapter_dtype not in {"default", "bf16"}:
        raise ValueError("adapter_dtype must be default or bf16")
    if not adapter and (merge_adapter or adapter_dtype != "default"):
        raise ValueError("Adapter deployment options require --adapter")
    if merge_adapter and quantization != "none":
        raise ValueError("Merge into the original BF16 base with --quantization none, not an NF4 base")
    result = cuda_model(model, revision, quantization)
    base_revision = getattr(result.config, "_commit_hash", None)
    if adapter:
        from peft import PeftModel
        training_run = Path(adapter).parent / "run.json"
        if training_run.exists():
            trained = json.loads(training_run.read_text("utf-8"))
            if trained["contract_version"] != CONTRACT_VERSION or trained.get("prompt_version") != PROMPT_VERSION:
                raise ValueError("Adapter used a different QA contract or prompt version")
            if trained["config"]["model"] != model:
                raise ValueError("Use the same base model/path as the adapter training run")
            if trained["resolved_base_revision"] and trained["resolved_base_revision"] != base_revision:
                raise ValueError("Base weights changed since adapter training; use the recorded revision")
        options = {"autocast_adapter_dtype": False} if adapter_dtype == "bf16" else {}
        result = PeftModel.from_pretrained(result, adapter, is_trainable=False, **options)
        if adapter_dtype == "bf16":
            import torch
            # Checkpoints may already contain FP32 adapters; disabling autocast alone is insufficient.
            for name, module in result.named_modules():
                if name.endswith((".lora_A", ".lora_B")):
                    module.to(dtype=torch.bfloat16)
        if merge_adapter:
            result = result.merge_and_unload(safe_merge=True)
    result.eval()
    return result


def audit(args):
    rows, meta = load_data(args.data)
    result = {"contract_version": CONTRACT_VERSION, "prompt_version": PROMPT_VERSION,
              **dataset_metadata(args.data), "splits": data_report(rows, meta),
              "checks": ["format", "provenance", "session_and_date_split", "causal_interval"],
              "token_lengths_verified": False}
    if args.model:
        tokenizer = tokenizer_for(args.model, args.revision)
        lengths = {}
        for split, items in rows.items():
            totals, targets, prefixes = [], [], []
            for row, provenance in zip(items, meta[split]):
                try:
                    example = encode_example(tokenizer, row, provenance["task"], args.max_length)
                except ValueError as exc:
                    raise ValueError(f"{provenance['id']}: {exc}") from exc
                totals.append(len(example["input_ids"]))
                targets.append(sum(t != -100 for t in example["labels"]))
                prefixes.append(totals[-1] - targets[-1])
            ordered = sorted(totals)
            lengths[split] = {"total_tokens": sum(totals), "supervised_tokens": sum(targets),
                              "max_total": max(totals), "max_prompt": max(prefixes),
                              "max_completion": max(targets), "mean": statistics.mean(totals),
                              "p95": ordered[int(.95 * (len(ordered) - 1))]}
        result.update(token_lengths_verified=True, token_lengths=lengths,
                      model=args.model, revision=args.revision, max_length=args.max_length)
    save_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed
    from completion_loss import CompletionOnlyCollator, completion_loss
    config = json.loads(Path(args.config).read_text("utf-8"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != config["world_size"]:
        raise ValueError(f"Config expects {config['world_size']} ranks, got {world_size}")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory for each training run")
    rows, meta = load_data(args.data)
    tokenizer = tokenizer_for(config["model"], config["revision"])
    encoded = {s: [encode_example(tokenizer, row, m["task"], config["max_length"])
                   for row, m in zip(rows[s], meta[s])] for s in ("train", "validation")}
    set_seed(config["seed"])
    model = cuda_model(config["model"], config["revision"], config["quantization"], training=True)
    base_revision = getattr(model.config, "_commit_hash", None)
    if config["quantization"] == "nf4":
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"], warmup_ratio=config["warmup_ratio"],
        lr_scheduler_type="cosine", weight_decay=0.0, max_grad_norm=1.0,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, prediction_loss_only=True, logging_steps=5,
        report_to="none", optim="adamw_torch", seed=config["seed"], data_seed=config["seed"],
        dataloader_num_workers=0, label_names=["labels"])
    trainer = Trainer(model=model, args=training_args, processing_class=tokenizer,
                      train_dataset=encoded["train"], eval_dataset=encoded["validation"],
                      compute_loss_func=completion_loss,
                      data_collator=CompletionOnlyCollator(DataCollatorForSeq2Seq(
                          tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)))
    # The loss callback, not Qwen.forward, consumes the accumulation token count.
    trainer.model_accepts_loss_kwargs = False
    if trainer.is_world_process_zero():
        model.print_trainable_parameters()
        save_json(output / "run.json", {
            "config": config, "resolved_base_revision": base_revision, "contract_version": CONTRACT_VERSION,
            "prompt_version": PROMPT_VERSION,
            **dataset_metadata(args.data),
            "loss_implementation": "completion_positions_causal_ce_v1",
            "effective_batch_size": world_size * config["batch_size"] * config["gradient_accumulation_steps"],
            "splits": data_report(rows, meta), "gpu": torch.cuda.get_device_name(),
            "versions": {name: importlib.metadata.version(name)
                         for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes")},
            "selection": "validation loss; no test-set optimization"})
    result = trainer.train()
    trainer.save_model(str(output / "adapter"))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output / "adapter")
        save_json(output / "train_metrics.json", result.metrics)
        save_json(output / "history.json", trainer.state.log_history)
        print(f"Adapter saved to {output / 'adapter'}")


def evaluate(args):
    import torch
    from transformers import set_seed
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Evaluate on one GPU; do not launch evaluation via torchrun")
    rows, meta = load_data(args.data)
    pairs = evaluation_pairs(rows, meta, args.split, args.tasks, args.input_condition)
    if args.limit:
        pairs = pairs[:args.limit]
    tokenizer = tokenizer_for(args.model, args.revision)
    encoded = [prompt_ids(tokenizer, row, m["task"], args.input_condition) for row, m in pairs]
    if max(map(len, encoded)) + args.max_new_tokens > args.max_length:
        raise ValueError("Prompt plus generation budget exceeds max_length; raise it, do not truncate")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new evaluation output directory")
    set_seed(42)
    model = inference_model(args.model, args.revision, args.quantization, args.adapter,
                            args.adapter_dtype, args.merge_adapter)
    base_revision = getattr(model.config, "_commit_hash", None)
    output.mkdir(parents=True, exist_ok=True)
    run = {"model": args.model, "requested_revision": args.revision, "base_revision": base_revision,
           "adapter": args.adapter, "split": args.split, "quantization": args.quantization,
           "adapter_dtype": args.adapter_dtype, "merge_adapter": args.merge_adapter,
           "contract_version": CONTRACT_VERSION, "max_new_tokens": args.max_new_tokens,
           "prompt_version": PROMPT_VERSION,
           **dataset_metadata(args.data), "tasks": args.tasks, "input_condition": args.input_condition,
           "do_sample": False, "seed": 42, "limit": args.limit,
           "gpu": torch.cuda.get_device_name(), "n": len(pairs)}
    save_json(output / "run.json", run)
    predictions = []
    device = next(model.parameters()).device
    with torch.inference_mode(), (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        # Warm-up is excluded from per-response latency, for both base and adapter.
        warm = torch.tensor([encoded[0]], device=device)
        model.generate(input_ids=warm, attention_mask=torch.ones_like(warm), max_new_tokens=1,
                       do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for index, ((row, provenance), ids) in enumerate(zip(pairs, encoded)):
            inputs = torch.tensor([ids], device=device)
            torch.cuda.synchronize()
            start = time.perf_counter()
            generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                       max_new_tokens=args.max_new_tokens, do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            latency = time.perf_counter() - start
            tokens = generated[0, len(ids):].tolist()
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            eos_ids = model.generation_config.eos_token_id or tokenizer.eos_token_id
            eos_ids = [eos_ids] if isinstance(eos_ids, int) else eos_ids
            truncated = len(tokens) >= args.max_new_tokens and tokens[-1] not in eos_ids
            prediction = {"id": provenance["id"], "session_id": provenance["session_id"],
                          "task": provenance["task"], "question": json.loads(row["prompt"][-1]["content"])["question"],
                          "expected": provenance["expected"], "raw_response": text,
                          "latency_s": latency, "generated_tokens": len(tokens),
                          "score": score_response(text, provenance["expected"], provenance["task"], truncated)}
            predictions.append(prediction)
            handle.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            print(f"{index + 1}/{len(pairs)} {provenance['task']} correct={prediction['score']['correct']} {latency:.2f}s", flush=True)
    save_json(output / "metrics.json", summarize_predictions(predictions))


def compare(args):
    base_dir, adapter_dir = Path(args.baseline), Path(args.finetuned)
    runs = [json.loads((d / "run.json").read_text("utf-8")) for d in (base_dir, adapter_dir)]
    for field in ("model", "base_revision", "requested_revision", "split", "quantization", "contract_version", "prompt_version", "max_new_tokens", "do_sample", "seed", "gpu"):
        if runs[0][field] != runs[1][field]:
            raise ValueError(f"Not a controlled comparison: different {field}")
    for field in ("partner_prompt_version", "tasks", "input_condition"):
        if runs[0].get(field) != runs[1].get(field):
            raise ValueError(f"Not a controlled comparison: different {field}")
    if runs[0]["adapter"] is not None or not runs[1]["adapter"]:
        raise ValueError("Compare an unadapted base against a loaded adapter")
    base, tuned = [read_jsonl(d / "predictions.jsonl") for d in (base_dir, adapter_dir)]
    if len(base) != runs[0]["n"] or len(tuned) != runs[1]["n"]:
        raise ValueError("Incomplete evaluation run")
    if [p["id"] for p in base] != [p["id"] for p in tuned] or any(a["expected"] != b["expected"] for a, b in zip(base, tuned)):
        raise ValueError("Different examples or labels")
    baseline, finetuned = summarize_predictions(base), summarize_predictions(tuned)
    improved = [b["id"] for a, b in zip(base, tuned) if not a["score"]["correct"] and b["score"]["correct"]]
    regressed = [b["id"] for a, b in zip(base, tuned) if a["score"]["correct"] and not b["score"]["correct"]]
    result = {"baseline": baseline, "finetuned": finetuned,
              "correct_rate_delta_percentage_points": 100 * (finetuned["overall"]["correct_rate"] - baseline["overall"]["correct_rate"]),
              "improved_ids": improved, "regressed_ids": regressed,
              "interpretation": "Descriptive paired results, not evidence of flight-control improvement or cross-pilot generalization."}
    save_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"baseline", "finetuned"}}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "train", "evaluate", "compare"):
        sub = subs.add_parser(command)
        sub.add_argument("--output", required=True)
        if command != "compare":
            sub.add_argument("--data", default="data")
        if command in {"audit", "evaluate"}:
            sub.add_argument("--model", required=command == "evaluate")
            sub.add_argument("--revision", default="main")
            sub.add_argument("--max-length", type=int, default=8192)
        if command == "train":
            sub.add_argument("--config", required=True)
        if command == "evaluate":
            sub.add_argument("--adapter")
            sub.add_argument("--adapter-dtype", choices=("default", "bf16"), default="default")
            sub.add_argument("--merge-adapter", action="store_true")
            sub.add_argument("--split", choices=("validation", "test"), default="validation")
            sub.add_argument("--quantization", choices=("none", "nf4"), default="nf4")
            sub.add_argument("--max-new-tokens", type=int, default=384)
            sub.add_argument("--limit", type=int)
            sub.add_argument("--tasks", nargs="+", choices=sorted(CONTRACTS))
            sub.add_argument("--input-condition", choices=("state_control", "state_only"))
        if command == "compare":
            sub.add_argument("--baseline", required=True)
            sub.add_argument("--finetuned", required=True)
    args = parser.parse_args()
    {"audit": audit, "train": train, "evaluate": evaluate, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()

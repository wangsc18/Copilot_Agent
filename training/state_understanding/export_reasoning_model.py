"""Merge this reasoning adapter into its original BF16 Qwen base for vLLM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import CONTRACT_VERSION, PROMPT_VERSION, save_json
from reasoning_protocol import VERSION
from run import inference_model, tokenizer_for


def export(args):
    trained = json.loads((args.run / "run.json").read_text("utf-8"))
    if (trained.get("contract_version") != CONTRACT_VERSION
            or trained.get("prompt_version") != PROMPT_VERSION
            or trained.get("reasoning_version") != VERSION):
        raise ValueError("Training run and current reasoning protocol do not match")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Export to a new directory; existing merged weights are not overwritten")
    adapter = args.run / "adapter"
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"No trained adapter found at {adapter}")
    config = trained["config"]
    model = inference_model(config["model"], config["revision"], "none", str(adapter), "bf16", True)
    tokenizer = tokenizer_for(config["model"], config["revision"])
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(args.output)
    save_json(args.output / "deployment.json", {
        "deployment": "bf16_merged", "reasoning_version": VERSION,
        "contract_version": CONTRACT_VERSION, "prompt_version": PROMPT_VERSION,
        "dataset_version": trained["dataset_version"], "source_run": str(args.run.resolve()),
        "source_adapter": str(adapter.resolve()), "source_config": config,
        "generation_config": model.generation_config.to_dict()})
    print(f"BF16 merged model: {args.output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    export(parser.parse_args())


if __name__ == "__main__":
    main()

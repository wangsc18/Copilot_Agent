"""Reconstruct past-only behavior/goal tasks and a portable server bundle."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random
from zipfile import ZIP_DEFLATED, ZipFile

from common import CONTRACT_VERSION, load_data, read_jsonl, save_json
import reasoning_protocol as protocol


DATASET_VERSION = "vr_partner_reasoning_v1"
GOAL_OFFSETS = {"altitude_ft": 100.0, "airspeed_kts": 10.0, "absolute_roll_deg": 10.0}
FIELDS = tuple(GOAL_OFFSETS)


def observed_context(row):
    return protocol.observed_context(json.loads(row["prompt"][-1]["content"]))


def variants(context, index, rng):
    for task in ("situation_understanding", "behavior_understanding"):
        yield task, "observed", copy.deepcopy(context)
    field = FIELDS[index % len(FIELDS)]
    values = protocol.signal(context, field)
    start, current = values[:2] if values else (None, None)
    center = current if current is not None else {"altitude_ft": 1500, "airspeed_kts": 75, "absolute_roll_deg": 10}[field]
    low = max(0, center - GOAL_OFFSETS[field])
    high = center + GOAL_OFFSETS[field]
    mid = (start + current) / 2 if values else center
    targets = [round(value, 4) for value in (low, high, mid)]
    for variant, target in zip(("a", "b", "c"), targets):
        case = copy.deepcopy(context)
        case["scenario_goal"] = {"field": field, "target": target, "source": "constructed_not_recorded"}
        yield "goal_alignment", variant, case
    direction = rng.choice(("increase", "decrease", "maintain"))
    for variant, target in (("a", targets[0]), ("b", targets[1]), ("none", None)):
        case = copy.deepcopy(context)
        case["candidate_intent"] = {"field": field, "direction": direction, "source": "constructed_hypothesis"}
        if target is not None:
            case["scenario_goal"] = {"field": field, "target": target, "source": "constructed_not_recorded"}
        yield "intent_understanding", variant, case


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def package(data, output, *, include_data=True):
    root = Path(__file__).resolve().parent
    files = ["common.py", "protocol.py", "joint_protocol.py", "partner_protocol.py", "reasoning_protocol.py",
             "run.py", "completion_loss.py", "benchmark_inference.py", "deploy_vllm.py",
             "evaluate_reasoning_vllm.py", "build_reasoning_dataset.py", "test_reasoning_workflow.py",
             "requirements.txt", "REASONING_SERVER.md", "run_base_reasoning.sh", "configs/3090_8gpu_partner_v1.json",
             "export_reasoning_model.py", "run_train_reasoning.sh", "run_validate_reasoning.sh",
             "run_train_and_validate_reasoning.sh", "configs/3090_8gpu_reasoning_v1.json"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(root / name, "partner_reasoning_v1/" + name)
        if include_data:
            for source in sorted(data.iterdir()):
                if source.is_file():
                    archive.write(source, "partner_reasoning_v1/data/" + source.name)
    print(f"Bundle: {output} ({output.stat().st_size / 1024 ** 2:.2f} MiB)")


def build(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new output directory; the original dataset is never overwritten")
    rows, meta = load_data(args.source)
    source_manifest = json.loads((args.source / "manifest.json").read_text("utf-8"))
    rng = random.Random(42)
    outputs, provenance, examples = {}, [], []
    report = {}
    for split in ("train", "validation", "test"):
        output = []
        anchors = [(row, m) for row, m in zip(rows[split], meta[split]) if m["task"] == "partner_action"]
        for row, m in zip(rows[split], meta[split]):
            if m["task"].startswith("partner_"):
                continue
            item = copy.deepcopy(m)
            item["split_row"] = len(output)
            output.append(copy.deepcopy(row))
            provenance.append(item)
        retained = len(output)
        for index, (row, m) in enumerate(anchors):
            context = observed_context(row)
            for task, variant, case in variants(context, index, rng):
                case["question"] = protocol.QUESTIONS[task]
                expected = protocol.label(case, task)
                new_row = {"prompt": [{"role": "system", "content": protocol.VERSION},
                                      {"role": "user", "content": json.dumps(case, ensure_ascii=False, separators=(",", ":"))}],
                           "completion": [{"role": "assistant", "content": json.dumps(expected, ensure_ascii=False, separators=(",", ":"))}]}
                item = {key: copy.deepcopy(value) for key, value in m.items() if key not in (
                    "id", "task", "expected", "horizon_s", "label_class", "label_source", "question_origin", "split_row")}
                item.update(id=f"{m['clip_id']}:{m['source_seq']}:{protocol.VERSION}:{task}:{variant}",
                            task=task, expected=expected, split_row=len(output), source_example_id=m["id"],
                            label_source="programmatic_observational_weak_label" if task in (
                                "situation_understanding", "behavior_understanding") else "constructed_goal_or_hypothesis_consistency",
                            question_origin="constructed_not_recorded_dialogue", scenario_variant=variant,
                            reasoning_version=protocol.VERSION, actual_intent_label=False)
                output.append(new_row)
                provenance.append(item)
                if split == "train" and index < 2:
                    examples.append({"id": item["id"], "task": task, "input": case, "expected": expected})
        outputs[split] = output
        items = [m for m in provenance if m["split"] == split]
        semantic = [m for m in items if m["task"] in protocol.SCHEMAS]
        report[split] = {"examples": len(output), "retained_legacy_questions": retained,
                         "semantic_examples": len(semantic), "distinct_new_windows": len(anchors),
                         "sessions": len({m["session_id"] for m in items}),
                         "task_counts": dict(Counter(m["task"] for m in items)),
                         "semantic_label_counts": {task: {key: dict(Counter(str(m["expected"]["facts"][key]) for m in semantic if m["task"] == task))
                            for key, spec in schema.items() if spec != "number|null"}
                            for task, schema in protocol.SCHEMAS.items()}}
    args.output.mkdir(parents=True, exist_ok=True)
    for split, items in outputs.items():
        write_jsonl(args.output / (split + ".jsonl"), items)
    write_jsonl(args.output / "provenance.jsonl", provenance)
    manifest = {"contract_version": CONTRACT_VERSION, "dataset_version": DATASET_VERSION,
                "task_extension": source_manifest["task_extension"],
                "task_extensions": ["state-control-qa-v1", protocol.VERSION],
                "observation_version": source_manifest["observation_version"], "reasoning_version": protocol.VERSION,
                "source_dataset": source_manifest["dataset_version"], "counts": {s: len(v) for s, v in outputs.items()},
                "split_groups": source_manifest["split_groups"], "seed": 42,
                "retained_tasks": "Original state and control QA only; original partner extraction/forecast questions are not included",
                "supervision": "Observational weak labels and explicitly constructed goal/candidate consistency, not recorded human intention",
                "new_windows": "Original partner_action windows only; no raw-session rescan, no future endpoints",
                "synthetic_goal_offsets": GOAL_OFFSETS, "audio_used": False, "future_controls_in_input": False,
                "actual_intent_labels": 0, "test_status": "Known historical sessions reused with new tasks; not a new unseen-session benchmark"}
    save_json(args.output / "manifest.json", manifest)
    save_json(args.output / "construction_report.json", report)
    save_json(args.output / "examples.json", examples)
    lines = ["# Partner reasoning dataset v1", "", "## Scope", "",
             "Existing state/control QA plus new situation, behavior, goal-alignment and intent-evidence tasks.",
             "Original exact-future forecasts and partner extraction questions are replaced, not silently rescored.",
             "All new labels are programmatic weak supervision. Scenario goals and candidate intentions are constructed, not authentic dialogue.",
             "Eight semantic questions share each original observation window: 1 situation, 1 behavior, 3 goal conditions and 3 intent-evidence conditions.",
             "The same candidate is assessed with two contrasting goals and no goal; these are correlated examples, not independent flights.",
             "No future samples, audio, model answers or retrospective phase labels enter the prompts.", "",
             "## Counts", "", "| Split | Legacy QA | New semantic | Total | New windows | Sessions |", "|---|---:|---:|---:|---:|---:|"]
    for split, r in report.items():
        lines.append(f"| {split} | {r['retained_legacy_questions']} | {r['semantic_examples']} | {r['examples']} | {r['distinct_new_windows']} | {r['sessions']} |")
    lines += ["", "## Evaluation", "", "Report legacy facts and each new semantic task separately. Scores measure agreement with the stated weak-label definitions, not verified pilot intention, causality or collaboration quality.",
              "Global type/enum constraints may be used for every new task. They contain no per-example correct labels or reference-derived choices.",
              "Historical validation/test sessions are already known. Use validation for this development round and obtain new sessions for a future final generalization claim.",
              "Source provenance, constructed scenario markers and exact label rules are included for inspection."]
    (args.output / "DATASET.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Primary construction check: normal server loader validates every emitted row and split.
    load_data(args.output)
    print(json.dumps({s: {k: v for k, v in r.items() if k != "semantic_label_counts"} for s, r in report.items()}, ensure_ascii=False, indent=2))
    if args.package:
        package(args.output, args.package)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--package", type=Path)
    build(parser.parse_args())


if __name__ == "__main__":
    main()

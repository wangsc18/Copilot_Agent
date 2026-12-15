"""Post-hoc slot diagnostics; preserve the original strict benchmark scores."""
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path

from common import read_jsonl, save_json, score_response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    predictions = read_jsonl(args.results / "predictions.jsonl")
    groups = defaultdict(list)
    inspected = []
    for p in predictions:
        transformed = False
        try:
            answer = json.loads(p["raw_response"])
            if not isinstance(answer, dict) or not isinstance(answer.get("facts"), dict):
                raise ValueError("No facts")
            facts = answer["facts"]
            if len(facts) == 1:
                key, nested = next(iter(facts.items()))
                if isinstance(nested, dict) and nested.get("field") == key:
                    facts = nested
                    transformed = True
            projected = copy.deepcopy(answer)
            projected["facts"] = {key: value for key, value in facts.items() if key in p["expected"]["facts"]}
            score = score_response(json.dumps(projected, ensure_ascii=False), p["expected"], p["task"], p["score"]["truncated"])
        except (ValueError, TypeError):
            score = p["score"]
        row = {"id": p["id"], "task": p["task"], "unwrapped_field_container": transformed,
               "strict_correct": p["score"]["correct"], "required_slots_correct": score["correct"],
               "remaining_errors": score["errors"], "numeric_errors": score["numeric_errors"]}
        inspected.append(row)
        groups[p["task"]].append(row)
    result = {
        "scope": "Post-hoc diagnostic only, not a replacement benchmark score. Unwrap a single self-named field container, then score only expected slots. Extra assertions and answer prose are NOT verified. Original labels, responses and strict scores remain unchanged.",
        "n": len(predictions), "strict_correct": sum(p["strict_correct"] for p in inspected),
        "required_slots_correct": sum(p["required_slots_correct"] for p in inspected),
        "by_task": {task: {"n": len(items), "strict_correct": sum(p["strict_correct"] for p in items),
                           "required_slots_correct": sum(p["required_slots_correct"] for p in items),
                           "unwrapped": sum(p["unwrapped_field_container"] for p in items)}
                    for task, items in groups.items()},
        "remaining_error_counts": dict(Counter(e for p in inspected for e in p["remaining_errors"])),
        "rows": inspected}
    save_json(args.results / "slot_diagnostics.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    wrong_ids = {p["id"] for p in inspected if not p["required_slots_correct"]}
    for task in ("target_gap", "peak_order", "net_change"):
        examples = [p for p in predictions if p["id"] in wrong_ids and p["task"] == task]
        print(task, json.dumps(examples[:2], ensure_ascii=True))


if __name__ == "__main__":
    main()

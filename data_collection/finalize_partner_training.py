"""Combine frozen joint QA and measured partner-observation/forecast labels."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "state_understanding"))
from common import load_data, read_jsonl, save_json
from partner_protocol import PROMPT_VERSION, VERSION


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def build(base, partner, output):
    if output.exists():
        raise ValueError("Use a new output directory; frozen datasets are never overwritten")
    base_rows, base_meta = load_data(base)
    manifest = json.loads((base / "manifest.json").read_text("utf-8"))
    source = json.loads((partner / "manifest.json").read_text("utf-8"))
    if source["dataset_version"] != VERSION or source["split_groups"] != manifest["split_groups"]:
        raise ValueError("Partner source must inherit the frozen joint session/date split")
    provenance = {m["id"]: m for m in read_jsonl(partner / "provenance.jsonl")}
    by_row = {(m["split"], m["split_row"]): m for m in provenance.values()}
    merged, all_meta = {}, []
    positions = {}
    tasks, horizons = {}, {}
    for split in ("train", "validation", "test"):
        pairs = list(zip(base_rows[split], base_meta[split]))
        additions = read_jsonl(partner / (split + ".jsonl"))
        if len(additions) != source["counts"][split]:
            raise ValueError("Partner source count mismatch")
        for index, row in enumerate(additions):
            meta = copy.deepcopy(by_row[(split, index)])
            if json.loads(row["completion"][0]["content"]) != meta["expected"]:
                raise ValueError("Partner target disagrees with provenance")
            context = json.loads(row["prompt"][-1]["content"])
            context.pop("task_and_dialogue", None)
            context.get("interpretation", {}).pop("intent", None)
            row["prompt"][-1]["content"] = dumps(context)
            meta["source_dataset"] = source["dataset_version"]
            pairs.append((row, meta))
        if split == "train":
            random.Random(source["config"]["seed"]).shuffle(pairs)
        merged[split] = [row for row, _ in pairs]
        tasks[split] = dict(Counter(m["task"] for _, m in pairs))
        horizons[split] = dict(Counter(f"{m['horizon_s']:g}s" for _, m in pairs if m["task"] == "partner_forecast"))
        for index, (_, item) in enumerate(pairs):
            meta = {**item, "split_row": index}
            positions[meta["id"]] = meta
            all_meta.append(meta)
    output.mkdir(parents=True)
    for split, rows in merged.items():
        with (output / (split + ".jsonl")).open("w", encoding="utf-8") as stream:
            stream.writelines(dumps(row) + "\n" for row in rows)
    with (output / "provenance.jsonl").open("w", encoding="utf-8") as stream:
        stream.writelines(dumps(meta) + "\n" for meta in all_meta)
    manifest.update(
        dataset_version="vr_partner_train_v1", stage="sft_ready_pending_server_token_audit",
        task_extensions=[manifest["task_extension"], VERSION], partner_prompt_version=PROMPT_VERSION,
        partner_observation_version=VERSION,
        frozen_joint_dataset=str(base.resolve()), partner_source_dataset=str(partner.resolve()),
        counts={s: len(rows) for s, rows in merged.items()}, task_counts=tasks,
        original_joint_examples_unchanged={s: len(rows) for s, rows in base_rows.items()},
        heldout_joint_prefix_unchanged=True, partner_counts=source["counts"],
        forecast_counts_by_horizon=horizons, partner_config=source["config"],
        source_sessions=len({m["session_id"] for m in all_meta}), token_lengths_verified=False,
        audio_used=False, dialogue_used=False, intent_examples=0, collaboration_examples=0,
        future_controls_in_input=False, runtime_integration="none",
        forecast_endpoint=source["forecast_endpoint"], forecast_status_known=source["forecast_status_known"],
        heldout_partner_selection=source["heldout_selection"],
        training_partner_selection=source["training_selection"], generation_uses_llm_or_asr=False,
    )
    # The old window-sampling report no longer describes the expanded dataset.
    manifest.pop("sampling_report", None)
    save_json(output / "manifest.json", manifest)
    shutil.copyfile(base / "excluded_questions.json", output / "excluded_questions.json")
    for name in ("naive_forecast_baselines.json", "clip_coverage.csv", "excluded_candidates.csv"):
        shutil.copyfile(partner / name, output / name)
    examples = json.loads((partner / "examples.json").read_text("utf-8"))
    preview = ["# Partner Training Examples", "", "所有示例来自训练集；不含音频、意图标签或未来操纵输入。", ""]
    for name, item in examples.items():
        meta = positions[item["provenance"]["id"]]
        row = merged[meta["split"]][meta["split_row"]]
        item.update(provenance=meta, sample=row)
        context = json.loads(row["prompt"][-1]["content"])
        preview += ["## " + name, "", f"Source: `{meta['clip_id']}`, cutoff={meta['as_of_s']:.3f}s",
                    "", context["question"], "", "Input:", "```json", json.dumps(context, ensure_ascii=False, indent=2),
                    "```", "Target:", "```json", json.dumps(meta["expected"], ensure_ascii=False, indent=2), "```", ""]
    save_json(output / "examples.json", examples)
    (output / "examples.md").write_text("\n".join(preview), encoding="utf-8")
    lines = ["# State, Control and Partner Forecast Training Data", "",
             "同一个模型混合训练原有 state/control QA 与伙伴操作观察、同期状态响应、短期预测。", "",
             "| Split | Existing joint QA | Partner additions | Total |", "| --- | ---: | ---: | ---: |"]
    for split in merged:
        lines.append(f"| {split} | {len(base_rows[split])} | {source['counts'][split]} | {len(merged[split])} |")
    lines += ["", "## New Tasks", "",
              "- `partner_action`: past 10s of state/control -> changed control channels, net changes, first-change times and command activity.",
              "- `partner_response`: the same past window -> joint control observations and concurrent state changes; not a causal claim.",
              "- `partner_forecast`: past 10s plus a requested horizon -> recorded future indicated altitude, IAS, pitch and signed bank (available requested fields only), at 1/3/5s.",
              "", "| Split | 1s forecasts | 3s forecasts | 5s forecasts |", "| --- | ---: | ---: | ---: |"]
    for split, counts in horizons.items():
        lines.append(f"| {split} | {counts.get('1s', 0)} | {counts.get('3s', 0)} | {counts.get('5s', 0)} |")
    lines += ["", "## Interpretation", "",
              "- 模型输入截至当前时刻；未来状态只在 completion/provenance 中作为预测参考，未来 control 不输入。",
              "- 预测是未知未来操作下的条件估计，不是给定动作的反事实仿真，也不证明某个动作的因果效果。",
              "- 29 个训练 session、1 个验证 session、3 个测试 session，沿用原有 session/date 分组；不是按窗口随机分组。",
              "- 原有验证/测试题保留为未改动前缀。新增题尚未评估，旧 API/base 结果不能代替新增部分的基线。",
              "- 测试集只构建，不用其结果选超参数。朴素预测基线文件仅包含 train/validation。",
              "- 预测多数是小变化；按 horizon/field 查看 MAE、RMSE、方向、动态子集与有效输出覆盖率，再与 persistence/linear 基线比较。",
              "- 新增训练预测中空速参考仅 517/1200 条有效；缺失不填零，也不把几何高度当作指示高度。",
              "- 未使用音频/对话，不构造意图、操作优劣、接管或配合决策标签。操纵者可能是人或自动驾驶。",
              "- 只支持离线训练，未接入在线 agent。服务器 tokenizer audit 通过后再运行模型评估或训练。",
              "", "## Files", "",
              "`train/validation/test.jsonl`: prompt/completion；`provenance.jsonl`: 题目来源与切分；",
              "`examples.json` / `examples.md`: 13 个训练来源示例；`manifest.json`: 配置与数量；",
              "`naive_forecast_baselines.json`: 预测对照；`clip_coverage.csv`: 原候选片段覆盖；",
              "`excluded_questions.json`: 原 QA 排除项；`excluded_candidates.csv`: 新任务排除项。",
              "", "训练和评估命令见 `training/state_understanding/PARTNER_TRAINING.md`。", ""]
    (output / "DATASET.md").write_text("\n".join(lines), encoding="utf-8")
    # One real-data contract check, without a model, tokenizer download or API request.
    load_data(output)
    print(json.dumps({"output": str(output), "counts": manifest["counts"], "tasks": tasks,
                      "forecast_horizons": horizons, "data_contract": "passed", "token_audit": "pending"},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "outputs/state_understanding/vr_joint_v1")
    parser.add_argument("--partner", type=Path, default=ROOT / "outputs/partner_understanding/vr_partner_v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.base, args.partner, args.output)


if __name__ == "__main__":
    main()

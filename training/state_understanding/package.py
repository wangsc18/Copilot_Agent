"""Bundle code and prepared QA data, without raw media, credentials or weights."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from common import load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-results", type=Path, help="Include completed validation API predictions and report")
    args = parser.parse_args()
    rows, _ = load_data(args.data)
    manifest = json.loads((args.data / "manifest.json").read_text("utf-8"))
    joint = manifest.get("task_extension") == "state-control-qa-v1"
    partner = "partner-understanding-v1" in manifest.get("task_extensions", [])
    root = Path(__file__).resolve().parent
    files = ["common.py", "protocol.py", "joint_protocol.py", "run.py", "completion_loss.py", "package.py",
             "test_workflow.py", "test_completion_loss.py", "requirements.txt", "README.md",
             "V2_RERUN.md", "OOM_RESTART.md",
             "configs/3090_8gpu.json", "configs/3090_8gpu_round1.json", "configs/3090_8gpu_round2.json", "configs/a100_4gpu.json"]
    if joint:
        files = ["common.py", "protocol.py", "joint_protocol.py", "run.py", "completion_loss.py", "package.py",
                 "test_workflow.py", "test_completion_loss.py", "requirements.txt", "README.md",
                 "JOINT_DATASET.md", "configs/3090_8gpu_joint_v1.json"]
    files.append("partner_protocol.py")
    if partner:
        files = ["common.py", "protocol.py", "joint_protocol.py", "partner_protocol.py", "run.py",
                 "completion_loss.py", "package.py", "requirements.txt", "README.md", "PARTNER_TRAINING.md",
                 "calibrate_partner.py", "PROMPT_CALIBRATION.md",
                 "test_partner_workflow.py", "configs/3090_8gpu_partner_v1.json"]
    files.append("reasoning_protocol.py")
    data_files = ["train.jsonl", "validation.jsonl", "test.jsonl", "provenance.jsonl", "manifest.json", "examples.json", "excluded_questions.json"]
    data_files += [name for name in ("sampling_report.json", "session_coverage.csv", "selected_windows.csv",
                                   "selected_examples.csv", "source_control_profiles.json", "DATASET.md", "examples.md",
                                   "naive_forecast_baselines.json", "clip_coverage.csv", "excluded_candidates.csv")
                   if (args.data / name).exists()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.api_results:
        metrics = json.loads((args.api_results / "metrics.json").read_text("utf-8"))
        run = json.loads((args.api_results / "run.json").read_text("utf-8"))
        if not metrics["complete"] or run["split"] != "validation" or run["n"] != len(rows["validation"]) or run.get("dataset_version") != manifest.get("dataset_version"):
            raise ValueError("API results must cover this dataset's complete validation split")
        if partner and run.get("partner_prompt_version") != manifest.get("partner_prompt_version"):
            raise ValueError("API results must use this dataset's partner prompt version")
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as bundle:
        for name in files:
            source = (root / "PARTNER_TRAINING.md" if name == "README.md" and partner else
                      root / "JOINT_SERVER.md" if name == "README.md" and joint else
                      args.data / "ROUND2_README.md" if name == "README.md" and (args.data / "ROUND2_README.md").exists() else root / name)
            bundle.write(source, "state_understanding/" + name)
        for name in data_files:
            bundle.write(args.data / name, "state_understanding/data/" + name)
        if args.api_results:
            result_name = args.api_results.name if partner else "api_joint_validation_v1"
            for name in ("run.json", "metrics.json", "predictions.jsonl", "errors.csv", "report.md"):
                bundle.write(args.api_results / name, "state_understanding/results/" + result_name + "/" + name)
            if (args.api_results / "quality.json").exists():
                bundle.write(args.api_results / "quality.json", "state_understanding/results/" + result_name + "/quality.json")
    print(f"Created {args.output} ({args.output.stat().st_size / 1024 ** 2:.2f} MiB)")
    print({split: len(items) for split, items in rows.items()})


if __name__ == "__main__":
    main()

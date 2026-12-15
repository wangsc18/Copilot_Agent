# Offline State + Control Understanding

This is one mixed SFT dataset for one Qwen model/adapter, not a separate control
classifier. No live agent, Jev, autopilot or plugin integration is changed.

## Prepared dataset

`outputs/state_understanding/vr_joint_v1`

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Original state QA, unchanged | 1,889 | 352 | 117 |
| Control values and net change | 600 | 60 | 30 |
| Order of two control changes | 400 | 60 | 25 |
| Recorded command-phase activity | 103 | 0 | 14 |
| Joint control and state observations | 600 | 60 | 30 |
| Total | 3,592 | 532 | 216 |

All 29 existing training sessions contribute new examples. New questions are
generated only at the existing causal anchors. Original state examples remain
unchanged, including their input, answer and ID. Training rows are shuffled;
validation/test retain their original state-only rows first, followed by the new
questions. Original dataset directories and previous evaluation results are not
modified.

The new tasks share a time-aligned state/control input. The retained state-only
tasks preserve the earlier capability and benchmark. Both are trained together
in the same model with the same `status`, `answer`, `facts` output structure.

The 200-example command-training budget yielded only 103 selected real examples;
the old validation session has no command-phase channels. No duplicates or
synthetic events fill these gaps. Command-phase accuracy therefore cannot be
measured on this validation split. Keep the existing acquisition-date split;
do not move test command examples into training or validation.

## Observation builder

`data_collection/joint_observation.py` reads raw high-frequency `controls.jsonl`
and the source session's `manifest.json`. It does not reconstruct commands from
the lower-rate state CSV. Input normalization has already been performed by the
collector and is not applied a second time. The builder:

- Maps legacy control names to canonical names and records source DataRefs in
  `source_control_profiles.json`.
- Uses only records at or before the state summary's cutoff, within 30 seconds.
- Preserves validity masks and rejects out-of-range/nonfinite channel values.
- Requires coverage at both window edges and no control gap larger than 0.5 s
  for a complete-window answer. It does not interpolate across missing data.
- Summarizes continuous values with bounded-error segments; excessive complexity
  marks the trajectory incomplete without discarding valid extrema/net change.
- Keeps latched-handle transitions discrete and command phases distinct from
  continuous values. A short `once` sample between state samples is retained.
- Reports first observed departure from the window-start value beyond a declared
  channel tolerance. This is not the physical start of an action or an intention.

The input contains the original `temporal_evidence`, instruments and navigation,
plus `control_evidence`, `state_change_markers` and interpretation boundaries.
The extension is `state-control-qa-v1`; the observation schema is
`state-control-observation-v1`. The original state-qa-v2 protocol is unchanged.

## Labels and limits

`data_collection/prepare_joint_understanding.py` calculates labels from normalized
raw control samples and recorded state samples, independently of the text of
the generated observation. It does not ask another model to invent answers.

Control-change labels use channel-specific tolerances. Timing labels compare
observed threshold-crossing timestamps, with differences up to 1 s classified as
together. Joint labels report both net changes and their observed order, not a
causal response delay. A small net change may still contain a large excursion.

Recorded inputs/settings do not identify whether the pilot or automation acted.
Handle position is not actual flap/surface position. Command activity is not a
count of physical button presses or proof of execution. This version does not
infer autopilot engagement, mode/target adoption, pilot intent, ideal action or
flight quality. No policy targets or future state are supplied as model input.

## Inspect or rebuild

- `examples.json`: representative prompt/completion pairs and provenance.
- `selected_examples.csv`: every new question and its source clip/control file.
- `sampling_report.json`: candidate counts, selected classes and budget gaps.
- `provenance.jsonl`: split, cutoff, source intervals and deterministic labels.
- `source_control_profiles.json`: original field names, sources and value roles.

From the repository root, using the existing local environment:

```powershell
venv\Scripts\python.exe data_collection\prepare_joint_understanding.py outputs\trajectory_library\vr_v2 --frozen outputs\state_understanding\vr_round2 --output outputs\state_understanding\vr_joint_v1
```

The builder refuses to overwrite an existing output directory. Use a new output
path for a deliberate rebuild. It needs the source session manifests to interpret
raw control-vector columns; missing manifests are reported, not guessed.

## Training compatibility

The existing `run.py` can load, tokenize, train and score the mixed dataset after
updating `common.py` and including `joint_protocol.py`. The training algorithm and
GPU configuration are unchanged. The package helper includes the new protocol.
Dataset construction does not launch training or API evaluation. The server
package README describes the separate audit, baseline and training steps.

On the server, first audit with the actual model tokenizer:

```bash
python run.py audit --data /path/to/vr_joint_v1 --model "$MODEL" \
  --max-length 8192 --output results/joint_data_audit.json
```

Local validation checked causal bounds, split/date separation, unchanged original
examples and output schemas. Actual token lengths are not verified locally;
the longest rendered prompt is 17,735 characters, not 17,735 tokens. Do not
silently truncate an over-length prompt. Confirm the tokenizer audit before
starting training.

Old API/base results remain valid for the unchanged original state-only rows,
not for the expanded mixed validation set. New control/joint tasks need matched
base/API predictions. Compare the two task groups separately instead of comparing
the new 532-question aggregate directly with the old 352-question score.

## Minimal check

```powershell
venv\Scripts\python.exe -m unittest data_collection.test_joint_observation
```

This focused test covers future exclusion, a brief raw command pulse, discrete
handle transitions, input aliases, invalid samples/gaps and joint QA scoring.

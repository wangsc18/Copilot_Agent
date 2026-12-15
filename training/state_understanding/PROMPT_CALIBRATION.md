# Partner Prompt Calibration

## Frozen Version

`partner-understanding-v1-isolated-tasks-v4`

The dataset rows, completions, splits and factual scoring tolerances are unchanged.
The effective system prompt is constructed centrally by `partner_protocol.messages` for both API evaluation and local model training/evaluation.
No model response was filtered, repaired or completed by code.

## Method

All prompt selection used the training split, never validation or test labels.
The final fixed panels are saved in `results/partner_prompt_calibration_v2/selection.json`:

| Panel | Questions | Source Training Sessions | Forecast Questions with Valid IAS |
| --- | ---: | ---: | ---: |
| Tune | 48 | 15 | 24 / 24 |
| Confirm | 48 | 14 | 20 / 24 |

The panels have disjoint source sessions. Each has 12 action questions, 12 response questions and 24 forecasts (8 per horizon).
Selection strata use past observations only: control activity, state dynamics, ground/air indications and IAS availability.
They do not use future forecast outcomes to select easy or favorable cases.
The preliminary `partner_prompt_calibration_v1` panel was retired because it provided only 4 IAS forecast targets out of 24.

The API operating point is unchanged: `deepseek-v4-flash`, thinking disabled, temperature 0, 1024 output tokens, 8 workers.
Each run saves its exact example IDs, API responses, metrics and `partner_prompt_snapshot.py`.
This calibrates the fast API configuration, not a claim about the model's maximum reasoning capability.

## Changes

- Separate system instructions for action observation, joint response and prediction. Forecast prompts no longer include command-classification instructions.
- Define the source of each output channel and the distinction between a past threshold-crossing event and a small final net change.
- Make direction thresholds explicit, including their inclusive small-change boundary.
- Give synthetic examples for round-trip control changes; examples contain no collected-data answers.
- Require forecast `delta = predicted value - current value`, computed before direction classification.
- Clarify indicated altitude/airspeed versus geometric height/ground speed, time units and the use of visible rates and trends.
- Keep uncertainty about future controls; do not invent a pilot target, automatic level-off or a known future action.

## Fixed Tune Panel

| Measure | Task-Isolated v3 | Refined v4 |
| --- | ---: | ---: |
| Action whole-response facts | 11 / 12 | 11 / 12 |
| Response whole-response facts | 9 / 12 | 11 / 12 |
| Forecast whole-response facts | 10 / 24 | 7 / 24 |
| Arithmetic self-consistency | 100% | 100% |
| Direction self-consistency | 98.6% | 97.3% |
| 5s altitude MAE (8 cases) | 20.33 ft | 5.86 ft |
| Mean normalized channel/horizon MAE | 1.615 | 1.271 |

v4 was not selected by maximizing whole-response forecast accuracy.
Its channel/horizon continuous forecast errors and observation quality were considered alongside protocol consistency.
Scores for all channels and the last-value/linear baselines are saved in each run's `quality.json`.
For the aggregate diagnostic, divide each of the 12 channel/horizon MAEs by its fixed channel tolerance, then average them equally.
This makes units comparable and prevents altitude in feet from dominating attitude in degrees; it is a diagnostic, not a deployment threshold.
On this same tune panel, persistence scores 1.911 and linear extrapolation 1.622.

## Independent Confirmation, Two Runs

| Measure | Confirm A | Confirm B |
| --- | ---: | ---: |
| Format valid | 48 / 48 | 48 / 48 |
| API failures / truncated responses | 0 / 0 | 0 / 0 |
| Action whole-response facts | 12 / 12 | 12 / 12 |
| Response whole-response facts | 12 / 12 | 12 / 12 |
| Forecast whole-response facts | 8 / 24 | 8 / 24 |
| Incorrect channel namespaces | 0 | 0 |
| Direction self-consistency | 148 / 148 | 148 / 148 |
| Arithmetic self-consistency | 130 / 130 | 130 / 130 |
| Mean channel/horizon MAE divided by fixed channel tolerance | 1.097 | 1.210 |

The last measure changes by 10.3% between repeated calls; raw continuous predictions are not deterministic even at temperature 0.
On this confirm panel, persistence scores 1.359 and linear extrapolation 1.352 with the same normalization.
The panels are correlated observations, not independent flights or a deployment reliability estimate.
The protocol gates are 100% successful untruncated calls and valid format, zero namespace errors, and at least 95% arithmetic/direction self-consistency.
The gates passed. Complete future-state matching is not expected to reach 100% with unknown future controls; continuous errors remain essential.
No claim is made that the API uniformly beats persistence or linear extrapolation.

## Evaluation Order

The version was frozen after the two confirmation runs and before the new full validation run.
Full results are saved in `results/api_partner_validation_prompt_v4/`.
The validation results are reported as obtained, not used to revise this frozen version.
Test remains reserved.

Reproduce a training-side panel in the repository:

```powershell
venv\Scripts\python.exe training\state_understanding\evaluate_api.py --data outputs\state_understanding\vr_partner_train_v1 --split train --ids-file training\state_understanding\results\partner_prompt_calibration_v2\confirm_ids.json --max-new-tokens 1024 --workers 8 --output training\state_understanding\results\partner_confirm_new_run
venv\Scripts\python.exe training\state_understanding\calibrate_partner.py report --data outputs\state_understanding\vr_partner_train_v1 --results training\state_understanding\results\partner_confirm_new_run
```

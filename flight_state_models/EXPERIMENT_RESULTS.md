# First local experiment: 2026-09-09

## Conclusion

Both local inference and lightweight CPU training run successfully. Neither tested
baseline is currently reliable enough to auto-label the school data. Four-condition
classification has not been trained: the remaining CAFUC2 download is blocked by
repeated incomplete responses, HTTP 504 errors, and timeouts.

## 1. DLR pretrained phase model

No local model training or hand-written label corrections were applied.

| Session | Snapshot seconds | Predicted labels (seconds) |
|---|---:|---|
| 20260903-105331-472 | 139 | taxi 27; take-off 58; initial climb 50; unavailable 4 |
| 20260908-100617-889 | 3666 | taxi 2164; take-off 159; initial climb 661; unavailable 682 |
| 20260909-103956-614 | 40 | take-off 15; initial climb 25 |

The third session has recorded vertical speed between about -514 and -5 ft/min,
and altitude falls from approximately 917 to 857 indicated feet. Nevertheless, the
checkpoint emits take-off / initial-climb labels throughout. The long school session
also collapses largely to taxi / take-off / initial climb. This is evidence against
using the checkpoint directly as a C172 automatic annotator, not a measured accuracy.
There are no instructor phase labels for these runs. Boeing training distribution,
short clips, and preprocessing differences are possible causes, not proven diagnoses.

Plots: [short take-off](outputs/phase/20260903-105331-472/phase_timeline.png),
[school session](outputs/phase/20260908-100617-889/phase_timeline.png),
[descending clip](outputs/phase/20260909-103956-614/phase_timeline.png).

## 2. CAFUC2 throttle-anomaly baseline

Only the available throttle-anomaly subset was used. C172R: 30 original sorties;
C172S: 30. There are 514,147 sampled rows (nominally 142.8 h at the published 1 Hz),
including 24,029 nonzero-label rows. These are processed public flight records, not
514,147 independent examples and not the size of our local school dataset.

The original CSV `label` is not consistently binary despite the dataset description.
Observed values include `0`, `12,10,11`, and `13,14,15,16,17,18,19,20`. Nonzero affected-
column lists were mapped to the anomaly class, and their original CSVs are retained.
These are synthetic mutation labels, not independently verified real-fault truth.

Split: 44 original sorties for training, 16 held out; 75,571 training windows and
27,175 test windows. The split is by model + sortie ID, never random overlapping windows.
The same split and one fixed forest configuration are used for both feature sets.

| Feature set | Channels | Features | CPU fitting time | Macro F1 | Anomaly precision | Anomaly recall | Anomaly F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| shared | 4 | 24 | 9.94 s | 0.477 | 0.054 | 0.241 | 0.088 |
| full | 10 | 60 | 14.40 s | 0.528 | 0.094 | 0.254 | 0.138 |

Artifacts: [shared metrics](outputs/anomaly_throttle/shared_metrics.json),
[full metrics](outputs/anomaly_throttle/full_metrics.json),
[split](outputs/anomaly_throttle/split.json),
[shared confusion](outputs/anomaly_throttle/shared_confusion.png),
[full confusion](outputs/anomaly_throttle/full_confusion.png).

Anomaly recall and precision are poor in both configurations; aggregate accuracy
would conceal this because normal windows dominate. These results do not establish
that adding channels or changing to LSTM would solve the problem.

## A concrete public-data inconsistency

In `accelerrator_operation/clean_data_C172R/cleaned_anomaly_segments.csv`, sortie 1 has
an annotated RPM slope of **-918.426 RPM/s** at indices 8413-8416. The corresponding
`cleaned_1.csv` RPM values are **2035.80, 2039.65, 2039.65, 2039.65**, while all four rows
retain the nonzero label `12,10,11`. Another interval, 4816-4819, has annotated slope
-871.672 RPM/s but the recorded RPM is 2132.55 at every sample.

The published processed signals and the injection descriptions are therefore not
consistent in this example. Post-injection cleaning may have weakened the anomaly,
but the cause is unconfirmed. Obtain the matching uncleaned injected signals or clarify
the release with its authors before interpreting these labels as fault ground truth.

## 3. Applying the trained model locally

The four-channel model ran on `20260909-103956-614`: 31 windows predicted normal;
9 initial samples had insufficient history. This only demonstrates inference, not
correct anomaly detection. Earlier selected 93-channel sessions are explicitly marked
unavailable because engine RPM was not recorded. No artificial zero-RPM input is used.

See [local inference report](outputs/anomaly_local/summary.json).

## Next required evidence

1. Correct a small set of local phase intervals before adapting the DLR model.
2. Resolve CAFUC2 signal/label correspondence and obtain the remaining three classes.
3. Check a small set of real school fault intervals before promoting any model's output
   to automatic annotations. The public-data scores alone cannot validate that transfer.

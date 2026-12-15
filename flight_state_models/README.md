# Flight state model experiments

Independent offline experiments. No changes to the collector, agent, or original sessions.
See [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) for the actual first-run findings.
See [PHASE_REPRODUCTION.md](PHASE_REPRODUCTION.md) for the source reproduction,
C172 transfer diagnosis, and new independent state-only rule baseline.

## Run from the repository root

The existing `venv` now contains the CPU dependencies. For a fresh environment:

```powershell
venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
venv\Scripts\python.exe -m pip install -r flight_state_models\requirements.txt
```

```powershell
# Run the pretrained DLR model on three selected local C172 sessions.
venv\Scripts\python.exe flight_state_models\run_phase.py
# An explicit session path may be appended in double quotes.

# Train the available normal/throttle-anomaly baseline on CPU.
venv\Scripts\python.exe flight_state_models\train_anomaly.py

# Apply the four-channel baseline to the same local sessions.
venv\Scripts\python.exe flight_state_models\run_anomaly.py

# One focused feature/label check.
venv\Scripts\python.exe flight_state_models\test_features.py
```

## Outputs

- `outputs/phase/<session>/phase_timeline.png`: state curves with predicted phase bands.
- `outputs/phase/<session>/phase_predictions.csv`: elapsed timestamp, input states, label, score.
- `outputs/phase/<session>/phase_intervals.json`: candidate phase intervals, not reviewed annotations.
- `outputs/anomaly_throttle/`: two trained `.joblib` files, metrics, confusion matrices, held-out predictions, and the sortie split.
- `outputs/anomaly_local/`: local predictions and missing-channel reports.

These models are experimental. Do not use their predictions as automatic training ground truth yet.
Only load `.joblib` artifacts you generated or otherwise trust.

## Inputs and processing

DLR uses MSL elevation (meters converted to feet), ground speed (m/s converted to knots),
and recorded vertical speed (ft/min). It retains the upstream seven segment features,
fixed normalization, two-layer 16-unit LSTM, and checkpoint. Raw argmax predictions are
shown without the upstream forced single-flight transition order. The adapter takes the
last snapshot per elapsed second, respects validity masks, and restarts across pauses,
replay, and missing seconds. Recordings shorter than 160 points use fewer nonempty
clusters instead of fabricated padding. This is offline inference, not a streaming model.

The anomaly baseline is a random forest over causal 10-s, 1-Hz windows. Each channel
contributes last value, mean, standard deviation, delta, minimum, and maximum. Training
stride is 5 s; local prediction stride is 1 s. Outputs are classifications of the current
window endpoint. No future values, controls, phase pseudo-labels, or unlabelled local
sessions are used as supervised training targets.

- `shared`: pitch, roll, vertical speed, engine RPM; 4 channels / 24 features.
- `full`: the above plus normal/lateral acceleration, fuel flow, oil temperature,
  mean four-cylinder CHT, mean four-cylinder EGT; 10 channels / 60 features.

Unrecorded fields are not filled with zero. The shared model omits accelerations because
CAFUC2 normal acceleration is near zero whereas local normal load is near one; their
reference convention has not been established. The full model is public-data-only.
Earlier 93-channel local sessions lack RPM; the latest selected 100-channel session has it.

## Resources and remaining downloads

DLR source/checkpoint: https://github.com/DLR-MO/flight-phase-lstm
Commit: `edad523fd359764acc56c3bde9abe40ef8578d6f`.
Attribution: Arts, Kamtsiuris et al., *Trajectory based Flight Phase Identification with
Machine Learning for Digital Twins* (2022), DOI 10.25967/550191. The adapted inference
core is `dlr_model.py`; NumPy/Pandas compatibility and scalar conversion are updated.
License: [MIT](LICENSE_DLR). Original source remains under `vendor/`.

CAFUC2: https://zenodo.org/records/19124264 (CC BY 4.0).
Attribution: Lu, Fang et al., *A High-Fidelity Multi-Model Benchmark Dataset for General
Aviation Anomaly Detection Generated via Physics-Based Fault Injection* (2026).
The published metadata is retained as `data/cafuc2/zenodo_record.json`.
The first run recovered 60 complete throttle-anomaly flight CSVs and two annotation
tables from the successfully downloaded ZIP prefix. The later incomplete SR20 member
was not used. Other anomaly classes and separate normal baselines are not yet available.

```powershell
# Resources already present are reused; interrupted full downloads resume.
venv\Scripts\python.exe flight_state_models\download_resources.py dlr
venv\Scripts\python.exe flight_state_models\download_resources.py cafuc2

# Alternative: fetch only six paired sorties per C172 model via HTTP ranges.
venv\Scripts\python.exe flight_state_models\download_cafuc_subset.py

# Only after all required files are available; not validated with this incomplete download.
venv\Scripts\python.exe flight_state_models\train_anomaly.py --task all
```

The ZIP may also be obtained through the dataset page and extracted to
`data/cafuc2/CAFUC2/`. Keep all synthetic variants of a source sortie in the same split.
The `all` task expects all four anomaly variants plus the normal baseline per sortie.

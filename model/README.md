# Isolation Forest

**Selected version: V4**, retained after the V5/V6 comparisons. Use the
**FaintGuard (.venv)** kernel and `train_v4.ipynb` / `test_v4.ipynb`. The retained
bundle is `artifacts/v4/isolation_forest.joblib`; its comparison report is
`../data/processed/personal_iforest_v4/REPORT.md`. V5 and V6 remain separate
experiments. Selection here does not deploy firmware or overwrite model weights.

V4 personalizes the inputs, not the forest: each check derives a same-context
median and robust spread from quality-valid five-second rate bins between
300s and 30s before the cutoff (minimum 12 bins). Current rates and 60/120s
changes are expressed against that wearer's recent reference. The current 30s
is excluded from the reference. Only low movement has enough data for V4's
eight-feature personal head; missing history or unsupported contexts use frozen
V3, and invalid current signal remains unknown. The rolling V4 reference has
none of V6's new delay/freeze/slow-update protections and can absorb a sustained
unusual change. Forest weights and alert thresholds stay fixed during use.

The following original-model section documents the earlier 17-feature pipeline
and its `train.ipynb` / `test.ipynb`, rather than the selected V4 pipeline.

Open `visualize/understand_isolation_forest.ipynb` after training to inspect:

- Typical/high-score training windows against training feature distributions.
- Effective isolation-path lengths across the saved trees, and an actual tree path.
- Score distributions and the unchanged validation-calibrated threshold.
- A validation wearer's historical baseline, uncertainty and personal evidence.
- Scores under historical personal references versus frozen population references.
- A synthetic rate-pattern score surface that recomputes dependent features.

The visualization reads the existing model without fitting or changing thresholds.
The forest does not update during personalization: the historical profile changes
six deviation inputs. The frozen-reference comparison uses the same forest and
is not a separately trained baseline or a measured personalization benefit.
High-score examples are presumed-normal recordings, not confirmed faint events.
Charts are exported to ignored `artifacts/visualizations/` for inspection.

The notebooks only load prepared arrays, fit/score the forest, calibrate a
validation threshold and save results. Processing and historical profile replay
are in `scripts/data_processing/prepare_personalized.py`:

```powershell
.venv\Scripts\python.exe scripts/data_processing/prepare_personalized.py --publish
```

The processor refuses an existing working directory. To repeat an experiment,
choose `--output-dir data/processed/personalized_v2` without `--publish` to build
another candidate. Publication archives the preceding root splits in
`data/feature_runs/before_personalized_17` and refuses to replace that archive.

Each sample has 17 columns: six five-second median pulse rates, five adjacent
differences, and six normalized personal deviations. Participant assignment stays
unchanged. Population references and motion thresholds use training participants
only. Historical profiles are evaluated before current-window updates. Profiles
reset between recordings because cross-session chronology is unknown.

Training weights balance datasets and participants. The default 1% validation
normal-window flag target is an engineering setting, not a medical guarantee.
The test notebook never fits the model or changes its threshold. These datasets
contain presumed-normal activities: test results measure normal-window flags,
not sensitivity to fainting. Five-second sliding replay, repeated-alert logic,
unusual-event performance and target-device performance are not established here.

`artifacts/` contains the fitted model, threshold/schema configuration, test
scores and test metrics. These generated files are excluded from Git. Load only
trusted joblib files.

The adaptation settings, sensor quality rules and movement bins are experimental.
Low/moderate/high describe wrist movement, not clinical exercise intensity.
Recovery uses three elapsed-time stages after movement decreases. Personal
updates require quality-passed, stable-context windows, bounded deviations and
small adjacent changes. No forest-score gate is secretly applied during replay;
adding one requires regenerating data with identical deployment behavior.
Startup references are uncertainty-expanded and marked in baseline history.
This does not establish suitability across ages or health conditions.

## Tilt ECG diagnostic

```powershell
.venv\Scripts\python.exe scripts/data_processing/evaluate_tilt.py
```

Then open `test_tilt.ipynb`. Processing remains in the script; the notebook only
loads and visualizes results. It selects all 94 class1 clips and the nearest
preceding class0 clip for each positive, deduplicating controls. Actual clip
values must agree with their full source recording. Full source history is needed
to construct personal references without inventing a baseline from the test clip.

ECG peaks use the sibling `faint_alert` lead-selection/detection implementation.
Every 30-second inference sees only the current window and five seconds of past
context; lead quality is evaluated on those available samples. Zero-phase ECG
filtering stays within that cutoff, never after the prediction time. No pressure
enters the features. ECG2 is not automatically preferred: amplitude is not lead
quality. `--lead ECG2` can run a separate requested-lead diagnostic; both channels'
quality estimates and the selected lead are reported for scorable targets.

The 17-feature model requires movement context, but tilt recordings do not supply
it. The script therefore reports separate fixed low/moderate/high-context scenarios
and initializes each with the saved training priors. Each source's earlier ECG
windows update its personal profile using the same bounded eligibility rules,
without looking at class labels. These are conditional tests, not motion-aware
production validation. Low is designated the primary assumption in advance;
do not select the best context after looking at class1 results.

Class1 means a waveform-rule candidate begins after the input window, within
the next 30 seconds. Class0 means no supplied marker in that horizon. They are
provisional labels, not clinical faint/non-faint ground truth. Inputs can still
look normal before a future blood-pressure event. Flag fractions and matched
class0 controls help assess behavior, but ECG/PPG domain shift and missing motion
prevent interpreting these numbers as clinical sensitivity or specificity.

Results are under `data/processed/tilt_evaluation`: `results.csv`, `features.npz`,
`baseline_trace.csv`, and `report.json`. Unscorable windows remain in coverage
denominators; the report gives flag fractions among scorable and all selected
windows. No model or threshold is changed. Existing outputs are protected; use
`--output-dir` for another diagnostic run.

## Five-second checks near tilt markers

```powershell
.venv\Scripts\python.exe scripts/data_processing/evaluate_tilt_near_event.py
```

Open `test_tilt_near_event.ipynb` to view the results. This keeps 30-second input
windows and assumes low motion. It scores the full preceding source history on
a fixed five-second grid and additionally probes exactly 10 and 5 seconds before
each candidate marker. Exact probes are retrospective event-aligned evaluations,
not necessarily times that coincide with the fixed grid. Both are reported.

The reference snapshot always precedes the current update. On the grid, the first
30 seconds may update the profile once; subsequent updates use only the newest
five-second bin, subject to the same whole-window stability/deviation freeze.
Extra event-aligned probes never update profiles. This prevents counting the same
overlapping measurements repeatedly. Model scores are computed in a batch after
the causal feature snapshots, because the update rules do not depend on scores.

`data/processed/tilt_near_event` contains the fixed-grid stream, exact probes,
per-marker results, matched class0 controls and summary. All candidates remain in
denominators, including unscorable ones. The script reports any flags and three
consecutive positive checks in the 30 seconds preceding each marker; this does
not establish a production vibration policy or a clinical warning-time guarantee.
The classifier and threshold are frozen. The five-second adaptation cadence has
not been validated on the normal PPG cohort, whose prepared windows do not overlap.

## Diagnose missed tilt flags

```powershell
.venv\Scripts\python.exe scripts/data_processing/diagnose_tilt_features.py
```

Open `diagnose_tilt.ipynb`. The script reads the saved five-second replay and the
unchanged forest, compares class1 probes with matched class0 controls and normal
PPG features, and recomputes only the six deviation inputs for reference tests.
It freezes either the population startup reference, a reference from the opening
five minutes (or before the input starts for earlier probes), or the reference
120 seconds before the prediction cutoff. Separate center/scale tests are included.
Snapshots use the reported pre-update references, never future observations.
These are input counterfactuals, not retrained or validated replacement models.

The processor also checks beat-level information hidden by five-second medians,
verifying regenerated ECG features against the previous saved vectors. Results,
window-level scores, 93 within-recording event/control pairs (84 reused unique
controls), and plots are saved under `data/processed/tilt_feature_diagnosis`.
Twenty-BPM jump counts are descriptive quality-audit indicators, not rejection
rules. Large estimated jumps may reflect physiology, activity or peak-detection
errors; they require waveform review before being called normal or discarded.
Existing output directories are protected; use `--output-dir` for another run.

## Experimental V2 forest

Run `train_v2.ipynb`, then `test_v2.ipynb` with the FaintGuard kernel. These use
prepared sliding features in `data/processed/iforest_v2` and save the selected
experimental model under `model/artifacts/v2`. The original model and root
train/val/test splits are preserved. Processing lives in `prepare_iforest_v2.py`;
fitting, context-specific calibration and evaluation helpers are in
`experiment_iforest_v2.py`. Reports and plots are in
`data/processed/iforest_v2_experiment/REPORT.md`.

The selected configuration keeps 30-second inputs and five-second checks, with
11 compact level/trend features, context forests, and a 120-second personal
update delay. Thresholds use normal validation participants only. Fifteen- and
60-second alternatives were compared on development recordings before selecting
the 30-second configuration. The reserved tilt recordings were previously
summarized in earlier analyses, so this is retrospective evidence.

The candidate improves detection of some rate-drop markers but is not promoted
for production: the PPG-only quality gate defers most moving-wrist windows.
Unknown or unscorable windows are never presented as normal. Test reports show
coverage alongside conditional normal-window flags. Pressure-only tilt labels,
ECG/PPG transfer and target-watch execution remain limitations. A period-guided
peak-spacing prototype was rejected after its training-only ECG audit worsened;
it is not used by the selected candidate.

The broader reserved class0 comparison also raises control flags from 4/1257 to
23/1257. Report this tradeoff alongside the higher class1 flag count; the smaller
matched-control set alone is insufficient to establish unchanged false alarms.

## Matched training sensor comparison

```powershell
.venv\Scripts\python.exe scripts/data_processing/compare_sensors.py
.venv\Scripts\python.exe scripts/data_processing/report_sensor_comparison.py
```

Open `compare_sensors.ipynb` to inspect the saved experiment. The primary PPG-
and ECG-trained forests both use WildPPG only, with the original 10/3/3 person
assignment, identical paired-quality bins and eligible window IDs, the same
11 V2 features, movement labels, training weights and hyperparameters. Shared
population priors use paired PPG training bins. Each sensor builds its own
causal reference history under the same delayed updater. Tilt ECG features and
their references are then identical across the two models. Thresholds use the
same 99th-percentile rule on each model's native normal validation features.

A secondary ECG-available model retains additional readable ECG windows. Its
training sample set and profile histories differ, so its performance difference
is not a pure sensor effect. The comparison also cross-scores the two primary
models on matched normal PPG/ECG test windows and reports coverage, rate agreement,
tilt marker flags and broader class0 flags. The notebook reads results only.

Results, cached ECG bins, prepared splits and diagnostic models live under
`data/processed/sensor_comparison`. Recording extraction can resume after an
interruption; completed reports are protected. Use `--output-dir` for another
run. Existing V1/V2 models and root data splits are preserved. The same tilt
recordings were previously analyzed, so this remains retrospective evidence.

In the recorded matched run, changing normal training from PPG to ECG changed
reserved -5s marker flags from 7/31 to 5/31 and broader class0 flags from 64/1257
to 73/1257. This does not support a straightforward improvement from matching
the training sensor. These WildPPG-only models are a controlled comparison,
not replacements for the preceding all-dataset V2 candidate.

## Cleaned PPG V3

Use `train_v3.ipynb`, then `test_v3.ipynb` with the FaintGuard kernel. V3 rebuilds
PPG bins with causal 0.5–4 Hz filtering, multiscale/Elgendi detector agreement,
cycle-template, local-periodicity and spectral checks, plus a motion-ambiguity
veto. ECG is used for offline auditing, never as a per-window cleaning or model
training input. Existing participant assignments and V2 forest settings remain.

`pulse_extraction_v3/REPORT.md` under `data/processed` documents the investigation,
normal train/validation selection, held-out pulse audit and tilt evaluation.
Generated data and prepared splits are in that folder; the candidate model is
also saved under `model/artifacts/v3`. Earlier models and root data splits stay
available for comparison. Quality-deferred inputs remain unknown. Results are
experimental and do not automatically promote a model for watch deployment.

Preparation scripts, in order: `investigate_pulses_v3.py`, `audit_motion_v3.py`,
`retrain_clean_ppg_v3.py`, `validate_pulses_v3.py`, `report_pulses_v3.py`.
The first scripts protect existing reports; normal-recording cleaning caches can
resume interrupted runs. NeuroKit2 0.3.0 is pinned in the requirements.

## Review V3's missed class1 windows

`review_missed_v3.ipynb` reads per-case diagnostics from
`data/processed/missed_class1_v3`. The report compares all 27 exact -5s misses,
four flagged class1s, flagged/unflagged class0 controls, independent ECG methods,
trend/level IF ablations and a normal-calibrated recent-reference prototype.
The notebook does not retrain or replace a model. Grey future outcomes are
explicitly separate from prediction features.

The recent-reference score is a low-context, one-sided diagnostic, with normal
validation calibration and limited historical-data coverage. It is not an
automatically deployed warning policy. All examined tilt recordings are now
part of retrospective error analysis; new data are needed for confirmation.

## Personal-reference and longer trends V4

Run `train_v4.ipynb`, then `test_v4.ipynb` with the FaintGuard kernel. The train
notebook refits the selected normal-only forest and calibrates on normal validation;
the test notebook scores fixed models and generates the V3 comparison. Prepared
features, selection protocol, case outcomes and figures are under
`data/processed/personal_iforest_v4`; start with its `REPORT.md`.

V4 keeps 30-second inputs and five-second checks. Its eight features combine
recent personal deviations, 30-second changes, and 60/120-second changes. The
reference uses past quality-valid bins in the same movement context, excluding
the current 30 seconds. Only low movement has sufficient training/calibration
support for the new forest. Missing history and other contexts use frozen V3;
invalid current signals remain unknown. This fallback preserves V3 coverage.

Class1 evaluation includes HR-related labels, including mixed HR+pressure, and
excludes 19 reserved pressure-only positives. All original class0 controls remain.
Reserved -5s HR flags improve from 4/12 to 7/12; -10s flags from 3/12 to 6/12.
Class0 flags decrease from 34/1257 to 28/1257. Normal-test flags stay 12/1683,
with only 5.32% of attempted PPG windows scorable. The new forest handles only
70 normal-test windows, so evidence for generalization remains limited.

`personal_features_v4.py` constructs causal features; `prepare_personal_v4.py`
enriches frozen V3 normal splits; `train_personal_v4.py` fits/calibrates and tests;
`report_personal_v4.py` generates comparisons. The selected bundle includes V3
fallback under `model/artifacts/v4`. No frontend or deployed model is changed.
These previously examined tilt recordings provide retrospective evidence only.

## PPG coverage experiment V5

Use `train_v5.ipynb`, then `test_v5.ipynb` with FaintGuard (.venv). The larger
train/validation pulse audit did not support adopting the proposed rescue
extractors. V5 keeps the existing pulse gate and instead permits five observed
bins in a 30s window, requiring both latest bins to be valid. Missing pulses are
never interpolated or treated as normal. Eight personal features and the 11-feature
fallback are retrained with the same forest sizes and normal-validation q99 rule.

Prepared splits, ECG accuracy audits, waveform examples, selected policy and
comparison report are in `data/processed/ppg_coverage_v5`. The candidate bundle
is in `model/artifacts/v5`. The notebooks only train or test the prepared data;
processing and audit logic remains under `scripts/data_processing`.

Normal-test coverage increases from 5.32% to 9.17% (1683 to 2903 windows). Flags
change from 12/1683 to 18/2903 (0.71% to 0.62%); on common original windows they
decrease from 12 to 8, while the 1220 added windows have 10 flags. Reserved tilt
class0 flags decrease from 28 to 23 of 1257, but HR class1 detection decreases
from 7/12 to 6/12 at -5s and 6/12 to 4/12 at -10s. This coverage/sensitivity
tradeoff is not an overall replacement for V4. No deployed model is changed.

## Delayed trusted-reference experiment V6

Run `train_v6.ipynb`, then `test_v6.ipynb` using FaintGuard (.venv). Preparation
and reference replay live in `scripts/data_processing`; the notebooks only fit
and evaluate. Results are isolated in `data/processed/trusted_reference_v6` and
`model/artifacts/v6`. See that processed folder's `REPORT.md` and comparison plots.

V6 keeps the same eight feature columns/order, participant assignments, V4 pulse
quality gate and full-six-bin 30s windows checked every 5s. Eligible reference
observations wait 120s. A frozen V4 guardian freezes updates at a lower,
normal-validation-calibrated cutoff, clears queued observations on suspicion,
and requires 30s of safe same-context checks to resume. Center/scale update
slowly with a 30-minute time constant and per-check limits. Current and lagged
physiological observations keep updating; only the reference is protected.

The guardian alone controls freezes, avoiding circular training preparation;
alerts unique to the new V6 head do not trigger an additional freeze. Insufficient
history or unsupported movement contexts keep frozen V4 predictions. No new
forest inputs are added. Python replay is implemented; firmware export is not.

Do not replace V4 with this candidate: reserved HR class1 flags fall from 7/12
to 1/12 at -5s and 6/12 to 1/12 at -10s. Class0 flags fall from 28 to 5 of 1257,
but the new head flags none of the HR exact probes it handles. Normal-test
flags remain 12/1683 (0.71%) at 5.32% coverage, mostly using V4 fallback. The
trusted head has only three training participants and one validation participant;
its normal-validation q99 cutoff saturates for some tilt inputs. These are
retrospective ECG candidate-marker results, not clinical validation.

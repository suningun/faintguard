# Step 1: activity-labelled wrist PPG

For the current cleaned-pulse experiment, use `model/train_v3.ipynb` and
`model/test_v3.ipynb`. Processing is in `pulse_cleaning_v3.py` and
`retrain_clean_ppg_v3.py`; results are under `data/processed/pulse_extraction_v3`.
Earlier extraction scripts remain available to reproduce the baseline models.
V3 improves audited pulse accuracy but is still an experimental anomaly detector.

`prepare_activity_ppg.py` converts the three datasets in `data/original_data`
into one indexed format. It preserves waveform values, timestamps, subjects,
and recording boundaries. It does **not** filter pulses, resample, extract the
11 features, split subjects, train a model, or declare every recording medically
normal. These operations belong to subsequent steps.

Run from `faintguard` using Python with NumPy and SciPy (the same dependencies
already used by `scripts/build_replays.py`). Use the project's local environment:

```powershell
.venv\Scripts\python.exe scripts\data_processing\prepare_activity_ppg.py --dry-run
.venv\Scripts\python.exe scripts\data_processing\prepare_activity_ppg.py
```

Default output: `data/processed/activity_ppg`. An existing output directory is
never overwritten. Use `--output-dir` for another run. For inspection, use
`--datasets galaxyppg wrist` or `--limit-per-dataset 1 --output-dir data/processed/smoke`.
The report marks limited runs as partial selections; `complete` means all selected
inputs finished successfully. Failed runs retain `complete: false` and must not
be used downstream. If inputs are moved, pass `--input-root`.

## Sources and labels

| Source | Channel and timing | Activity annotation |
| --- | --- | --- |
| GalaxyPPG | GalaxyWatch `ppg`; sensor `timestamp` in ms; nominal 25 Hz | `Event.csv` ENTER/EXIT intervals |
| WildPPG | `wrist.ppg_g.v`; trace `fs` (128 Hz) | `daily_living_unannotated`; no activity times are supplied |
| WRIST | WFDB `wrist_ppg`, gain/baseline calibrated; header sampling rate (256 Hz) | Filename: walking, running, low/high resistance cycling |

Galaxy baseline/rest phases become `rest`, both typing tasks become `typing`,
screen reading becomes `reading`, and TSST/SSST phases become `stress_task`.
Walking, jogging, running, standing, meditation, and adaptation remain distinct.
Original phase names are preserved. Gaps between event annotations are
`unlabeled`, **not** guessed as rest or transitions. P01 has no GalaxyWatch PPG
and is absent from discovery. E4, ECG, acceleration, and temperature are not inputs.
No precise walking/running labels are inferred for WildPPG from PPG or demo poses.
Event status capitalization is normalized (P10 has `EXIt`). An ENTER/EXIT name
mismatch is accepted only when both names map to the same canonical activity
(P13 enters `rest-1` and exits `rest-2`); the ENTER name is retained and both names
are recorded in `metadata.annotation_warnings`. Different-activity mismatches fail.

## Output contract

- `recordings/<dataset>/<recording>.npz`: one continuous source recording per file.
  Arrays: `time_seconds` (relative to recording start), `ppg`, `valid`,
  `segment_id`, `activity_id`, `source_activity_id`. All are equal-length,
  non-object arrays readable with `allow_pickle=False`.
- `activities.json`: shared integer activity ID to canonical name mapping.
- `manifest.jsonl`: provenance, nominal rate, counts, source-label dictionary,
  notes and exclusions; `participant_key` groups all recordings of one subject.
- `activity_index.csv`: one row per source-activity span, pointing to an NPZ and
  its **zero-based, stop-exclusive** sample slice. This combines all three
  datasets by activity without falsely joining recordings into one waveform.
- `activity_summary.csv`: sample counts and valid sample-seconds per source and
  activity. Sample-seconds are counts/rate, not uninterrupted wall-clock duration.
- `report.json`: run scope, totals, completion status, and validity definition.

Example: load PPG for an activity span from the combined index:

```python
import csv
from pathlib import Path
import numpy as np

root = Path("data/processed/activity_ppg")
with (root / "activity_index.csv").open() as handle:
    row = next(r for r in csv.DictReader(handle) if r["activity"] == "walking")
with np.load(root / row["file"], allow_pickle=False) as data:
    sl = slice(int(row["start_sample"]), int(row["stop_sample"]))
    time, ppg = data["time_seconds"][sl], data["ppg"][sl]
    usable, segments = data["valid"][sl], data["segment_id"][sl]
```

`valid` only means finite/available and outside documented exclusions. It is
**not** a pulse quality or medical normality score. Galaxy status 0 is available;
500 means status reporting is unsupported (kept and counted); other statuses are
masked. WFDB -32768 is a missing sample. WildPPG author notes specify excluded
MATLAB one-based inclusive sample ranges, converted to Python slices and masked.
Original WildPPG values are retained even inside exclusions.

`segment_id == -1` marks invalid samples. A new segment begins after invalid
samples, clock reversal, or a sampling gap greater than 2.5 nominal periods.
Galaxy clock reversals fail explicitly instead of silently sorting samples.
Downstream pulse extraction must never join beats across segment boundaries or
discard invalid rows and treat the remainder as contiguous. Activity boundaries
alone do not break the signal: a later 30-second window can include a real
activity transition. Do not merge different participants or normalize each
window independently. PPG amplitudes remain device-specific; the next step
derives shared timing features rather than pooling waveform amplitudes.

## Verification

```powershell
.venv\Scripts\python.exe -m unittest discover -s scripts/data_processing -v
```

Tests cover event boundaries, unsupported/unavailable sensor status, time gaps,
malformed annotations, clock reversal, WFDB calibration and missing values,
WildPPG author exclusions, array/index consistency, dry runs, and overwrite protection.

## Step 2: 30-second samples

```powershell
.venv\Scripts\python.exe scripts/data_processing/create_ppg_samples.py
```

Input: `data/processed/activity_ppg`. Output: `data/processed/activity_ppg_samples`.
Only a complete, unlimited source conversion is accepted. Existing output directories
are never overwritten; pass `--output-dir` for a new run. `report.json` records
completion and the source manifest's SHA-256. An incomplete output is unusable.

`samples.csv` contains one row per non-overlapping 30-second window. Windows start
at the beginning of each valid acquisition segment. They never cross missing data,
segments, recordings, or subjects. Each segment's remainder shorter than 30 seconds
is excluded and reported. Boundaries use actual timestamps, not a fixed point count.
Final coverage extends one nominal sample period beyond a segment's last timestamp.

Each row contains a stable `sample_id`, provenance and `participant_key`, the
`source_file` relative to the input folder, zero-based stop-exclusive
`start_sample`/`stop_sample`, the half-open `start_seconds`/`end_seconds` window,
`waveform_points`, nominal sampling rate, `activity`, and `activity_composition`.
Composition is a JSON dictionary of canonical activity names to fractions of the
window's waveform points. Multiple activities yield `mixed_activity`; unannotated
labels are preserved. The index references original NPZ slices, so raw PPG is not
duplicated or modified. Point counts can differ across devices and irregular clocks.

`counts_by_dataset.csv` and `counts_by_activity.csv` summarize windows. Dataset
counts also report recordings, participants, waveform points, and unused tails.
`activities.json` preserves the source ID mapping; `mixed_activity` is a window
label and does not introduce a new waveform activity ID.

```python
import csv
import sys
sys.path.insert(0, "scripts/data_processing")
from create_ppg_samples import load_sample

with open("data/processed/activity_ppg_samples/samples.csv") as handle:
    row = next(csv.DictReader(handle))
sample = load_sample(row)
time, ppg = sample["time_seconds"], sample["ppg"]
```

The loader returns waveform-point arrays, with time relative to the indexed window.
For bulk feature extraction, group rows by `source_file` and load each recording
once; repeatedly calling the inspection loader would repeatedly decompress it.
Retain the source reference for any past context needed by later causal pulse
detection. These are acquisition-valid candidate windows, not pulse-quality-vetted
training examples. No filtering, feature extraction, train/test splitting, or
personalization happens in this step.

Open `scripts/data_visualization/activity_ppg_structure.ipynb` to inspect recording
arrays, activity labels, window counts, and sample waveforms. It uses NumPy,
Matplotlib, and the notebook environment's IPython display tools, without pandas.

## Local notebook environment

Select **FaintGuard (.venv)** as the notebook kernel, or select
`faintguard/.venv/Scripts/python.exe` in your editor. To launch JupyterLab:

```powershell
.venv\Scripts\python.exe -m jupyterlab
```

The environment includes NumPy, SciPy, scikit-learn, Matplotlib, and Jupyter tools.
Direct dependencies are in `requirements.txt`; `requirements-lock.txt` captures
the installed versions. To reproduce the environment:

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt
Set-Content .venv/package.json '{"private":true,"type":"commonjs"}'
.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name faintguard --display-name "FaintGuard (.venv)"
```

The small `.venv/package.json` isolates bundled Jupyter JavaScript from the web
project's `type: module` setting. The environment is excluded from Git.

## Step 3: feature arrays and participant splits

```powershell
.venv\Scripts\python.exe scripts/data_processing/extract_features_and_split.py
```

This creates `data/train`, `data/val`, and `data/test`. Existing outputs are
never overwritten; use `--output-root` for another experiment. Check that
`data/feature_split_report.json` has `complete: true` before using any split.

Each 30-second window produces **one row with 11 columns**: six median rates
for `[0,5)`, `[5,10)`, ..., `[25,30)` seconds, followed by five signed adjacent
differences (`bin2-bin1`, ..., `bin6-bin5`). An interval belongs to the bin
containing its ending pulse. A preceding pulse from past context can complete
an interval in the first bin. There are no raw-amplitude, motion, temperature,
or variability columns. All bins stay together in one sample.

Participant assignment happens first: approximately 60/20/20 within each dataset,
seed 42. Rounding small cohorts gives 13/5/5 Galaxy participants, 10/3/3 WildPPG,
and 4/2/2 WRIST. All recordings/windows of a participant stay in one split.
`data/participant_splits.csv` records assignments, including rejected windows'
participants. There is no standardization or model fitting on any split.

Each split contains:

- `features.npz`: `X` with shape `(windows, 11)`, `feature_names`, and `sample_ids`.
- `features.csv`: the same numeric matrix with column names, no metadata mixed in.
- `metadata.csv`: matching rows in the same order, preserving source slices,
  subjects, activities, composition, pulse counts, and interval counts per bin.
- `schema.json`: feature order and sample definition.

Load for an Isolation Forest directly:

```python
import numpy as np
X_train = np.load("data/train/features.npz", allow_pickle=False)["X"]
X_val = np.load("data/val/features.npz", allow_pickle=False)["X"]
X_test = np.load("data/test/features.npz", allow_pickle=False)["X"]
```

These are presumed-normal activity features for novelty detection, not a
supervised normal/faint dataset. Activity labels are metadata; there is no invented
faint target `y`. The frozen test set must not be used to choose thresholds.
Open `scripts/data_visualization/feature_splits.ipynb` to inspect the ready arrays,
their 11 columns, and accepted/rejected training coverage.

The initial detector uses SciPy `find_peaks` with adaptive prominence:
<https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html>.
It uses a second-order 0.3–5 Hz causal Butterworth filter per valid segment,
a prominence threshold of 0.4 times local two-second RMS amplitude, a two-second
prominence neighborhood, and a 250 ms refractory period. For each window, peak
detection sees at most five seconds of past context and no waveform points at or
beyond its end. Local centered amplitude statistics inspect only samples already
present inside that supplied context/window. These are engineering defaults, not
a claim of clinically validated pulse timing.

Filtering runs once per recording segment, preserving filter state and resetting
at gaps. No future-dependent zero-phase filter or ECG-supplied beats are used.
Flat windows and bins without complete detected intervals are rejected rather
than imputed. Each bin also checks gross agreement between the detected rate and
the dominant filtered-waveform spectral frequency (detected rate must be at least
0.45 times that frequency's rate, allowing harmonics and ignoring very-low-frequency
baseline dominance); disagreement is logged as unscorable, not silently corrected. This
heuristic is not a substitute for ECG validation. Slow rates are not removed by an interval ceiling. Refractory
timing limits resolution and is recorded in the report; quality checks are
heuristic, not a validated artifact/perfusion classifier. No ECG agreement study
or personalization has been performed in this step.

`data/feature_rejections.csv` contains the split, source and reason for every
excluded window. `data/feature_activity_counts.csv` reports accepted/rejected
coverage by dataset, activity and split. Inspect this coverage alongside features;
unscorable windows must not silently count as normal during future evaluation.

## Step 4: motion-conditioned personal features (current model input)

```powershell
.venv\Scripts\python.exe scripts/data_processing/prepare_personalized.py --publish
```

Builds `data/processed/personalized`, then publishes 17-column `data/train`,
`data/val`, `data/test`. It archives the preceding generated splits under
`data/feature_runs/before_personalized_17`. Existing work/archive directories are
protected against overwrite. Use a new `--output-dir` without `--publish` for
another candidate experiment. The existing `participant_splits.csv` must match
the deterministic seed-42 PPG rebuild.

This step rebuilds the baseline PPG features in `base_ppg_features/`, preserving
their extraction rules. `recordings/` holds native-time motion NPZ files with
`time_seconds`, `acceleration_g` (N by 3), `valid`, and
`dynamic_acceleration_g`. `recordings.jsonl` links these to the original combined
PPG NPZ files; PPG arrays are referenced rather than duplicated. Galaxy uses the
PPG Unix origin for both channels and converts m/s² to g. WRIST calibrates the
low-noise acceleration channels through WFDB gain/baseline and converts to g.
WildPPG uses the supplied calibrated approximately ±4.08 g acceleration arrays,
already synchronized at 128 Hz. Author exclusions apply to motion too.

Gravity is estimated by a causal 0.25 Hz low-pass filter per valid motion span.
Five-second RMS dynamic acceleration is accepted only with at least 90% nominal
coverage, finite values and no long sampling gaps. A window missing motion in any
bin is logged as unscorable, never guessed as resting. These joint-model rows
may differ from the PPG-only baseline; reports preserve the differences.

`motion_rules.json` stores the 40th/80th percentiles of training participants'
balanced motion intensities. They define low/moderate/high movement, not activity
names or clinical effort. Low movement within 120 seconds of active movement is
recovery, divided into early (<30 s), middle (<60 s) and late (<120 s) reference
states. Gaps reset recovery history. Thresholds never use validation/test people.

`population_priors.json` contains per-context pulse medians and robust spread
estimates, balancing participants. Only training participants contribute. Missing
contexts use a pooled training fallback. These are experimental starting
references, not age-universal healthy limits.

`baseline_history.csv` records the profile snapshot used before each window:
six context IDs, centers, scales, accumulated eligible seconds, confidence,
baseline source and subsequent update decisions. Profile state resets per source
recording because cross-recording chronology is not known. Startup uncertainty
expands the scale. Personal evidence is blended with priors, with a 900-second
prior strength and an hour-scale bounded EMA. All six deviations use the profile
snapshot before the current window updates it. A minimum scale prevents division
by near zero. Stable-context, small-change, bounded-deviation windows can update
the profile; extreme deviations freeze all updates. None of these eligibility
rules proves medical normality or prevents all baseline contamination.

`windows.csv` preserves accepted window provenance and six motion contexts.
`rejections.csv`, `activity_counts.csv` and `report.json` account for all source
windows, including rejected PPG and motion. Train NPZ arrays additionally contain
`sample_weights`, which balance dataset and participant contributions. The 17
columns are the original 11 plus six `(rate - historical center)/historical scale`
values. Identifiers, context labels and confidence stay in metadata, not in X.

Run `model/train.ipynb` then `model/test.ipynb` with the local kernel. The notebooks
contain model fitting/scoring only; all historical feature construction is here.
The test split contains presumed-normal activities. It cannot measure unusual-event
sensitivity. This dataset uses 30-second non-overlapping replay; the five-second
production stride and alert-persistence logic require a separate streaming replay
evaluation with the same elapsed-time update policy.

## V4 personal-reference sliding features

The experimental V4 pipeline preserves V3 pulse cleaning, participant assignments,
and 30s windows checked every 5s. Outputs are isolated under
`data/processed/personal_iforest_v4`, including its `REPORT.md` and model artifacts.

`personal_features_v4.py` defines the recent same-context median/MAD reference and
60/120s trends. `prepare_personal_v4.py` prepares normal splits from existing V3
caches. Each NPZ contains `base` (V3, 11 columns), `personal_full` (15 columns),
`personal_dynamics` (13 columns), and selected `personal_compact` (8 columns).
Metadata `vector_index` addresses base rows; `advanced_index` addresses personal
rows. Unknown and missing-history records remain metadata rows with index -1.
The arrays have different row counts; do not join them by row position.

Recent history uses valid same-context bins in [T−300,T−30], minimum 12 bins,
with a 2 BPM robust-scale floor. Lag references require two bins over
(T−70,T−60] and (T−130,T−120]. No current or future samples enter the reference.
Confidence and identifiers are metadata only. The rolling reference may gradually
absorb sustained changes; it is not a medically confirmed healthy baseline.

Only low movement has sufficient advanced training and validation support.
`train_personal_v4.py` routes unsupported contexts or missing histories through
frozen V3, preserving scorable coverage; invalid current PPG stays unknown.
Its `train_selected()` and `test_selected()` helpers power the simple V4 notebooks.
`experiment()` is the guarded one-time six-candidate development experiment;
`selection.json` locks the configuration before reserved scoring. Re-running
training uses that saved selection, without reselecting on tilt test results.

Tilt positives require `heart rate` in candidate_signals (mixed pressure+HR is
included). Pressure-only positives are excluded, while all original class0
controls are retained. Reports show HR flags, class0 flags, coverage, history
availability, and the unchanged participant split. Tilt labels are candidate
rules, not verified syncope outcomes. V1/V2/V3 and root data splits are preserved.

## V5 rejected-PPG and coverage investigation

`audit_ppg_v5.py` audits proposed rescue extractors on normal train/validation
WildPPG, with ECG used only as an offline reference. The expanded validation
sample did not meet the preset accuracy requirement, so no rescue extractor
was adopted. `pulse_cleaning_v5.py` preserves these rejected experiments for
review; it is not the selected production pulse path.

`window_features_v5.py` permits one missing earlier bin in a 30s window while
requiring both latest bins. Features use real observed rates only; rejected
rates are not imputed. Six-bin features match V4 numerically. First10 may have
one observation; last10 always has both. Slopes use actual timestamps and
variability accounts for an omitted interval. Native pulse gates and personal
history updates stay unchanged. `window_protocol.json` records this separate
train/validation-driven amendment before new test scoring.

`audit_windows_v5.py` tests this policy against two agreeing ECG methods on normal
train/validation people; `--test` performs the frozen-policy held-out audit.
`prepare_ppg_v5.py` creates isolated base11 and personal8 matrices plus metadata
with observed_current_bins. `train_ppg_v5.py` refits both forest architectures on
normal PPG only, calibrates on validation, and compares with frozen V4.
`report_ppg_v5.py` produces waveform examples and comparison figures.

Outputs and reports live in `data/processed/ppg_coverage_v5`; use the simple
`model/train_v5.ipynb` and `model/test_v5.ipynb` for fitting/evaluation. Normal
coverage improves, but HR-related tilt sensitivity falls, so the report presents
a tradeoff and V4 stays available. Legacy CSV route value `v3_fallback` denotes
the retrained V5 base forest in these outputs. All original models/data remain.

## V6 delayed trusted-reference replay

`trusted_reference_v6.py` implements a per-context reference with 120s delayed
admission, suspicion-first quarantine clearing, 30s safe resumption and bounded
slow updates. `prepare_trusted_v6.py` replays normal and tilt recordings
chronologically. Fixed V4 scores under the original V4 reference are the guard;
freeze cutoffs use normal validation only. New-head scores do not feed back into
updates. Exact tilt probes read a prior regular-grid snapshot without changing
state or accessing future observations.

`train_trusted_v6.py` fits the unchanged eight-column personal forest on normal
training only, calibrates on normal validation and scores fixed models. Missing
trusted support uses frozen V4; current invalid signal stays unknown. V4 strict
six-bin cleaning and participant splits remain unchanged. Run
`report_trusted_v6.py` after evaluation for the comparison and calibration diagnosis.
The simple entry points are `model/train_v6.ipynb` and `model/test_v6.ipynb`.

Outputs are under `data/processed/trusted_reference_v6`. Each split has
`features.npz` with `X` (eight columns) and `feature_names`, plus `metadata.csv`
with every attempted check. Use `feature_index` to join trusted-ready rows to X;
-1 means no trusted feature vector. Guardian scores, update reasons, queued and
accepted bins, trusted center/scale and IDs are metadata, not model columns.
Five normalized columns change reference; three observed fractional changes stay
identical to V4. Raw pulse/trend history is never frozen.

The new model is experimental and fails the sensitivity comparison: reserved
HR flags at -5s fall 7/12 to 1/12 despite fewer class0 flags. Normal flags and
coverage remain 12/1683 and 5.32%, predominantly V4 fallback. Sparse normal
personal-history support and saturated calibration are documented in REPORT.md.
V4 is preserved. `test_trusted_v6.py` covers causal delay, suspicion ordering,
resumption, bounded updates, feature identity, participant splits and provenance.

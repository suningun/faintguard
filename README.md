# FaintGuard

FaintGuard learns normal pulse patterns across participants and scores changes relative to each wearer's recent history. This repository contains the selected research model, its prepared inputs, training/testing notebooks, explanatory figures and a web replay demo.

The model identifies unusual pulse patterns. Its score is not a probability of fainting, and the results do not establish clinical faint prediction. Wristband firmware and Huawei Cloud integration are not implemented here.

## Run the notebooks

Python **3.13** is the tested version. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m ipykernel install --sys-prefix --name faintguard-model --display-name "FaintGuard"
python -m jupyterlab
```

On macOS/Linux, activate with `source .venv/bin/activate`; the remaining commands are the same. Select the **FaintGuard** kernel.

1. Open [model/train.ipynb](model/train.ipynb) to refit the selected personal-feature forest. Its fallback is retained as part of the supplied model. Calibration uses normal validation participants only.
2. Open [model/test.ipynb](model/test.ipynb) to score normal and HR-related tilt inputs with a fixed model.
3. Open [model/visualize.ipynb](model/visualize.ipynb) to inspect signal processing, the eight features, score margins, an isolation-tree path and personalization.

The prepared feature data and saved model are included. No sibling project, original dataset download, cloud account or GPU is needed for these notebooks. A fresh clone can test the supplied model before retraining. Training saves `model/artifacts/trained.joblib`; testing uses that file when present, otherwise the supplied model. Generated reports and plots go into ignored `outputs/`.

Training starts from prepared features; it does not repeat the full raw-dataset cleaning audit. The small included PPG example supports regeneration of the explanatory signal figures.

## Run the web demo

The existing browser demo lives in [web/](web/README.md). It uses bundled recordings and scripted alert timing and runs independently of the Python model. With Node.js 22.22 and npm:

```sh
cd web
npm ci
npm run dev
```

Use `npm run build` for a production build. The web app does not execute the Isolation Forest.

## What the model checks

- A rolling **30s window**, checked every **5s**, contains six quality-passed five-second pulse-rate medians.
- Eight personal features describe current level, 30s changes and 60/120s changes. Each participant contributes features relative to their own past history; one shared forest learns these patterns.
- During use, the recent same-movement reference changes while forest weights and thresholds stay fixed. Only low movement currently has enough data for the personal-feature forest.
- Missing history or unsupported contexts use the bundled frozen fallback, which has eleven inputs. Invalid current signal stays unknown.
- The decision is `anomaly score > applicable validation threshold`. An additional 30% pulse-drop gate has been discussed but is **not implemented or evaluated** in this package.

## Results

| Measure | Selected model |
| --- | --- |
| Presumed-normal test windows flagged | 12 / 1,683 scorable (0.71%) |
| Normal PPG coverage | 1,683 / 31,662 attempts (5.32%) |
| HR-related tilt markers flagged at -5s | 7 / 12 |
| HR-related tilt markers flagged at -10s | 6 / 12; 11 scorable |
| Marker-negative tilt controls flagged | 28 / 1,257; 1,256 scorable |

Normal windows overlap and are not independent wearer alarms. The tilt evaluation is retrospective, uses ECG-derived features with low motion assumed, and targets provisional HR-related markers rather than verified faint onsets. Nineteen reserved pressure-only positives are excluded. Just 70 normal-test windows use the personal-feature forest; the fallback handles the remaining scorable windows. Coverage and personal-history support remain substantial limitations.

## Repository guide

- [src/faintguard](src/faintguard): data loading, pulse processing, causal references, model fitting/scoring, tilt replay and plots.
- [data](data): prepared matrices, all attempted-check metadata, fixed evaluation membership, example data and provenance hashes.
- [docs/features.md](docs/features.md): exact feature definitions and time intervals.
- [docs/results.md](docs/results.md): evaluation scope and interpretation.
- [docs/data_sources.md](docs/data_sources.md): upstream attribution and source terms.
- [tests](tests): participant separation, causal features, fixed fallback, refitting and result checks.
- [web](web/README.md): React/Vite replay demo, source code and bundled visual assets.

Run verification with `python -m unittest discover -s tests -v`. Load only trusted joblib files; they use Python's pickle mechanism.

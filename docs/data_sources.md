# Data sources and prepared artifacts

The repository includes compact derived features/rate summaries and one small PPG illustration, rather than the full raw datasets. Participant assignments, feature order, quality masks and evaluation membership are preserved. Source hashes and software versions are recorded in [data/provenance.json](../data/provenance.json).

## GalaxyPPG

Park, Sangjun; Zheng, Dejiang; Lee, Uichin. *GalaxyPPG: A PPG Signal Dataset Collected in Semi-Naturalistic Settings Using Galaxy Watch*. KAIST, 2025. [Dataset and DOI](https://zenodo.org/records/14635823).

Source terms: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/), as recorded in the [DOI registration metadata](https://api.datacite.org/dois/10.5281/zenodo.14635823). The data were transformed into pulse summaries and personal features. The small P02 illustration was filtered and annotated for the Module 1-3 figures. No endorsement by the original authors is implied.

## WildPPG

Meier, Manuel; Demirel, Berken Utku; Holz, Christian. *WildPPG: A Real-World PPG Dataset of Long Continuous Recordings*. NeurIPS Datasets and Benchmarks, 2024. [Authors' repository and data links](https://github.com/eth-siplab/WildPPG).

The original data are released under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). WildPPG-derived content retains these source conditions. This package extracts wrist pulse summaries and related features; it does not use the differently labeled, separately processed Hugging Face variant as its source. No new permissive license is asserted over upstream data or adaptations.

## Wrist PPG During Exercise

Jarchi, Delaram; Casson, Alexander J. *Description of a Database Containing Wrist PPG Signals Recorded during Physical Exercise with Both Accelerometer and Gyroscope Measures of Motion*. Data 2017, 2(1), 1. [Dataset version 1.0.0](https://www.physionet.org/content/wrist/1.0.0/), DOI 10.13026/C2PQ1X.

Contains information from Wrist PPG During Exercise, available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The data were transformed into wrist pulse/context summaries and features. Retain the source attribution and license reference with derived content.

## Tilt ECG and pressure recordings

Klemenc, Matjaž; Pellarini, Daniel; Papič, Aleš; Poličar, Pavlin G.; Štepec, Dejan; Bosnić, Zoran. *Predicting vasovagal syncope during head-up tilt test: three machine learning approaches*. Frontiers in Neuroinformatics, 2026. [Publication and data-availability statement](https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2026.1740746/full).

The source is the publicly supplied hospital archive `2215652716491232_tilt-n-raziskava-anonimno2025-10-20.zip`, identified by the publication and confirmed by matching the local signals. The bundled inputs contain derived five-second ECG pulse-rate/quality summaries, HR probe summaries and original control membership. They do not contain the full clinical recordings.

No separate redistribution license notice was found in the archive. Public availability is documented; no separate license grant is asserted here. The article's own license is not presented as a license for the external archive. Preserve this provenance and consult the upstream terms before further redistribution.

The HR candidate labels were derived by the FaintGuard processing pipeline and are not supplied as verified clinical faint annotations.

## File meanings

- Each normal `features.npz` contains `personal` with eight columns and `base` with eleven fallback columns. The matrices can have different row counts.
- `metadata.csv.gz` retains every attempted check. `advanced_index` links a history-ready row to `personal`; `vector_index` links a scorable row to `base`. A missing vector has index -1.
- Tilt `bins.csv.gz` retains native causal bins; `hr_probes.csv.gz` keeps the fixed -5s/-10s HR-related probes; `controls.csv.gz` keeps the original available controls.
- `data/examples/ppg_window.npz` contains one 40s raw PPG excerpt and the causal filter state at its start. This state uses earlier observations, allowing the example to reproduce the original filtering without publishing a full recording.
- Source filenames and participant keys are provenance/routing metadata, not forest input columns.

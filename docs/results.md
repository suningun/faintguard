# Evaluation of the selected model

The personal-feature head has 128 Isolation Forest trees, max_samples=256 and random seed 42. It fits normal PPG features with weights balancing datasets and participants. Its low-movement threshold is the higher-order normal-validation 99th percentile, approximately 0.69656216. There is no threshold fitting on the test data.

The selected configuration was chosen during earlier development using normal validation and HR-related development markers. This repository reproduces that locked choice; it does not repeat candidate selection. The saved bundle retains the existing fallback.

| Normal partition | Attempted checks | Scorable | Flagged | Personal-head windows |
| --- | ---: | ---: | ---: | ---: |
| Validation | 32,274 | 658 | 4 | 104 |
| Test | 31,662 | 1,683 | 12 | 70 |

Only low movement has sufficient personal training/calibration support: 281 training windows from twelve people and 104 validation windows from three people. The 70 personal-head test windows come from four people. The unchanged fallback handles 1,613 other scorable test windows. Reporting overall metrics alone would overstate the evidence for the personal head.

| Reserved tilt measure | Result |
| --- | --- |
| HR-related markers at -10s | 6 / 12 flagged; 11 scorable |
| HR-related markers at -5s | 7 / 12 flagged; all scorable |
| Class0 control windows | 28 / 1,257 flagged; 1,256 scorable |
| Any flag in the final 30s | 8 / 12 markers |
| At least three consecutive grid flags near the marker | 4 / 12 markers |

The bundled control list preserves the original available cohort: 1,985 development plus 1,257 reserved controls. All 48 exact HR-related probes are retained, covering 24 events at two lead times. Pressure-only positives are excluded; mixed HR+pressure markers remain included. All originally available controls remain, including recordings with pressure-only events.

## Interpretation limits

- These tilt partitions were previously inspected; results are retrospective, not fresh external validation.
- HR markers are waveform-derived rules, not verified faint onsets. Marker-negative controls are not necessarily healthy.
- Training uses wrist PPG, while unusual-condition testing uses ECG-derived pulse features and assumes low motion.
- Normal PPG coverage is only 5.32% of attempts. Unknown windows are included in the coverage denominator and are not counted as normal predictions.
- Window flags overlap. They do not establish alarms per wearer/hour, successful vibration timing or clinical accuracy.
- The current rolling reference can absorb prolonged changes. A separate 30% pulse-drop condition is not enabled and has no measured results here.
- Firmware, live sensor reliability, battery life and cloud integration still require evaluation.

Testing writes its current output to `outputs/metrics.json`; `data/reference_metrics.json` records the reproducibility targets for this selected model.

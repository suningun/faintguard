# FaintGuard V4: technical solution text

## 1. Overall technical solution

FaintGuard is a proposed wristband that identifies unusual pulse patterns and vibrates to warn the wearer. It learns from normal daily activity recordings and compares current measurements with the wearer's own recent history. PPG, an optical pulse signal, supplies pulse measurements; an accelerometer supplies movement context.

The solution has two stages. During development, normal PPG recordings are processed to train an Isolation Forest anomaly detector. During use, the wristband is designed to check a rolling 30-second window every five seconds and trigger a vibration when the anomaly score exceeds its threshold. An unusual score indicates a change requiring attention, rather than a confirmed faint.

Huawei Cloud ModelArts is proposed for training and evaluation, with OBS for dataset and model storage. Processing, training and retrospective evaluation are currently implemented in Python. Embedded deployment and Huawei Cloud integration remain planned.

[Insert Diagram 1: Overall architecture.]

## 2. Key technical modules

**Module 1: Signal processing and movement context**

The processor filters PPG, detects pulse peaks and checks signal quality before calculating pulse rate. Acceleration identifies broad movement contexts so that personal comparisons use relevant history. Unreliable PPG produces an insufficient-signal result.

**Module 2: Rolling observation windows**

Each 30-second window contains six five-second median pulse rates. The window advances every five seconds, allowing repeated checks as new measurements arrive. V4 requires all six current measurements to pass its quality checks.

**Module 3: Personal reference and feature extraction**

The personal reference is the wearer's median pulse rate and typical variability in the same movement context, using valid history from five minutes ago to 30 seconds ago. Eight features describe the current deviation, changes within 30 seconds, and changes over 60 and 120 seconds. The reference changes with recent history while the trained model stays fixed. Currently, the new personal model supports low movement; other contexts or insufficient history use the existing fallback model. A sustained unusual change can gradually enter the rolling reference.

[Insert Diagram 2: Observation window and personal reference.]

**Module 4: Model training and alert decision**

The Isolation Forest is trained with scikit-learn on presumed-normal PPG features. Training, validation and testing use separate participants, and normal validation data sets the alert threshold. The planned wristband uses the saved model and threshold to score valid windows and control vibration locally.

## 3. Measured achievements and expected value

The V4 pipeline processes daily activity data, builds personal features, trains the model and evaluates normal and unusual recordings. Current results are:

| Measure | V4 result |
| --- | --- |
| Presumed-normal test windows flagged | 12 / 1,683 scorable windows (0.71%) |
| Normal PPG coverage | 1,683 / 31,662 attempted windows (5.32%) |
| HR-related tilt candidates flagged five seconds before their markers | 7 / 12 (58.3%) |
| Marker-negative tilt control windows flagged | 28 / 1,257 attempted controls; 1,256 were scorable |

These are retrospective results using PPG for training and ECG-derived tilt features for unusual-condition testing. Pressure-only positives are excluded. The results do not establish clinical faint prediction. Coverage remains a major limitation: rejected windows remain unknown. Flagged windows overlap and do not represent independent wearer alarms.

Local inference is intended to reduce continuous cloud processing and data uploads. Cost savings, battery life and live wristband performance have not yet been measured.

---

# Diagram prompts

Use the existing architecture diagrams in Huawei.pdf as the style reference when generating these images. Diagram 1 belongs after the overall solution; Diagram 2 belongs after Module 3. Keep the results as a normal document table.

## Prompt 1: Overall architecture

```text
Create a clean technical architecture diagram titled "FaintGuard: Personalized Pulse Anomaly Warning". Match the supplied document's diagrams: navy title bars with white text, pale gray background, rounded colored boxes, subtle gradients and shadows, thin black arrows, simple sensor/cloud icons and readable sans-serif labels. Use a landscape layout and generous spacing. Use blue for sensing, green for processing, purple for models, red for Huawei Cloud and orange for vibration.

Show two horizontal sections.

TOP: "Model development". Connect "Normal daily PPG recordings" -> "Cleaning and personal features" -> "Isolation Forest training" -> "Saved model and threshold". Place a red container around training labeled "Huawei Cloud ModelArts - proposed" and a red storage icon beside the saved model labeled "OBS - proposed". Add a small note: "Train, validation and test participants are separate".

BOTTOM: "Physical wristband - planned integration". Connect "PPG sensor + accelerometer" -> "Pulse extraction and quality check" -> "30s window + personal features" -> "Fixed Isolation Forest" -> decision diamond "Score above threshold?". The Yes arrow leads to orange "Vibration warning". The No arrow leads to green "Continue monitoring". An invalid-signal branch from the quality check leads to gray "Insufficient signal" and then returns to monitoring. Draw an arrow from the saved model above to the wristband model below.

Place a small side box "Wearer's recent same-movement history" feeding the personal-features box. Add "Check every 5s" beside the wristband flow. Footer: "Low-movement personal model; fallback when personal support is unavailable" and "Python pipeline tested; cloud and wristband integration planned".

Make arrows and decision branches unambiguous. Use short labels. Show only the physical wristband architecture. Do not add virtual interfaces, demonstration procedures, ECG sensors on the band, caregiver workflows, neural-network conversion steps or a guaranteed fainting prediction horizon. The warning is for unusual pulse patterns, not confirmed fainting.
```

## Prompt 2: Observation window and personal reference

```text
Create a simple educational diagram titled "How FaintGuard Personalizes Each Check". Match the supplied architecture style: navy title bar, pale gray background, rounded blue/green/purple boxes, subtle shadows, thin black arrows and readable sans-serif text. Use landscape orientation with a wide timeline at the top and a short flow below.

The timeline runs from "5 minutes ago" to "Now". Shade the earlier interval blue and label it "Personal history: 5 minutes ago to 30 seconds ago". Shade the final 30 seconds green and divide it into exactly six equal boxes labeled "5s". Label this section "Current 30s window: six median pulse rates". Place a clear boundary at "30 seconds ago". Stop the timeline at Now; include no future prediction region.

Below the blue history, show "Valid measurements in the same movement context" -> "Personal reference: median + variability". Add a small note "At least 12 valid history bins". Mark two small historical intervals "130-120s ago" and "70-60s ago", representing past pulse comparisons.

Feed three inputs into a purple "8 features" box: the personal reference, the current window and the past 60/120s comparisons. Inside the feature box show three readable groups: "Personal pulse level (1)", "30s changes (3)", and "60/120s changes (4)". Continue to "Fixed Isolation Forest" -> "Anomaly score". Add a small loop label "Next check in 5 seconds".

Footer notes: "Current window excluded from personal reference"; "Reference changes; model weights stay fixed"; "Low movement supported; otherwise use fallback". Add a short separate note: "Invalid current PPG = insufficient signal".

Do not illustrate the reference as frozen, medically confirmed healthy or updated by online model training. Do not add V6's 120s quarantine, suspicious-score freeze or slow-update rules. Do not draw synthetic clinical waveforms or claim detection accuracy. Keep the diagram focused on timing and personalization.
```

---

Source: `data/processed/personal_iforest_v4/REPORT.md` and `scripts/data_processing/personal_features_v4.py`. The original form and images remain unchanged.

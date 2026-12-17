# Pulse features and personalization

Every 30s input contains six five-second median pulse rates, `r1 ... r6`. Quality rejection never becomes a zero pulse rate. Movement context comes from acceleration; it is metadata/routing information rather than an extra personal-forest column.

## Time references at a check ending at T

| Symbol | Definition |
| --- | --- |
| F | Median of r1 and r2: the first 10s, from T-30 to T-20 |
| L | Median of r5 and r6: the latest 10s, from T-10 to T |
| H60 | Median of valid same-context bins ending in (T-70, T-60] |
| H120 | Median of valid same-context bins ending in (T-130, T-120] |
| B | Median of valid same-context history in [T-300, T-30] |
| S | `max(2 BPM, 1.4826 * median(abs(history - B)))` |
| q | `sum(max(-diff(r), 0)) / (sum(abs(diff(r))) + 1e-9)` |

The 60s and 120s labels identify when a **10s summary ends**. They are not averages over 60s or 120s. B/S require at least twelve valid historical bins; each lag requires two. The current 30s and future observations never enter B/S. Exact tilt probes use the available past five-second grid, with a phase offset of less than five seconds possible.

## Eight model inputs, in order

| Feature | Calculation |
| --- | --- |
| Current deviation | `(L - B) / S` |
| 30s net change | `(L - F) / S` |
| 30s sustained drop | `max(F - L, 0) * q / S` |
| 30s relative drop | `max(F - L, 0) / max(F, 1)` |
| 60s change | `(L - H60) / S` |
| 120s change | `(L - H120) / S` |
| 60s relative drop | `max(H60 - L, 0) / max(H60, 1)` |
| 120s relative drop | `max(H120 - L, 0) / max(H120, 1)` |

Normalized changes use the wearer's robust spread. Relative drops are fractions: `0.03` means 3%. The six rates are intermediate summaries; the personal forest receives eight numbers.

![Feature calculations from the included normal training example](figures/module_3_features.png)

## One shared model, changing references

Training combines feature rows from many people, each computed against that participant's earlier history. The same definitions apply to a new wearer using their own recent history. Participant identity does not enter the feature vector. The forest and threshold do not retrain during use.

The personal-feature forest has sufficient data only for low movement. Otherwise, the embedded frozen fallback scores eleven compact pulse features using its existing delayed reference policy. This routing is part of the selected model and preserves coverage. The personal reference is a rolling historical estimate, not a confirmed healthy baseline; sustained changes can gradually enter it after 30 seconds.

## Data-to-feature figures

![Raw and filtered PPG with detected pulse peaks](figures/module_1_ppg.png)

![Thirty-second observation and five-second checks](figures/module_2_windows.png)

import type { Activity, Prediction, Reading, Stage } from "@/lib/types"
import { accelMagnitude, estimatePerfusion, standardDeviation } from "@/lib/vitals"

const IMPACT_G = 2.5
const RECENT_READING_COUNT = 8
const HEART_RATE_LOOKBACK_COUNT = 11
const IMPACT_SETTLE_READING_COUNT = 3
const IMPACT_STILLNESS_THRESHOLD = 0.05
const HEART_RATE_RISE_THRESHOLD = 15
const EXERCISE_MOTION_THRESHOLD = 0.15
const SITTING_MOTION_THRESHOLD = 0.045
const WALKING_MOTION_THRESHOLD = 0.24
const LOW_PERFUSION_THRESHOLD = 85
const LOW_OXYGEN_THRESHOLD = 95
const LOW_TEMPERATURE_THRESHOLD = 33.2
const WARNING_RISK_THRESHOLD = 0.6
const HEART_RATE_RISE_RISK = 0.35
const LOW_PERFUSION_RISK = 0.35
const LOW_OXYGEN_RISK = 0.15
const LOW_TEMPERATURE_RISK = 0.1
const COLLAPSE_RISK = 0.6
const MAX_RISK = 1
const RISK_DECIMAL_PLACES = 2
const NO_MOVEMENT_THRESHOLD = 0.1

/**
 * Rule-based stand-in for the trained model. Used until faintguard_int8.tflite is
 * ready, and whenever the model fails to load or run.
 */
export function predictFallback(window: readonly Reading[]): Prediction {
  const last = window.at(-1)
  if (!last) {
    return { ts: Date.now(), label: "no_faint", stage: "normal", activity: "standing", risk: 0, collapse: false, source: "fallback" }
  }

  const recentReadings = window.slice(-RECENT_READING_COUNT)
  const motion = standardDeviation(recentReadings.map((reading) => accelMagnitude(reading.accel)))
  const lying = Math.abs(last.accel[2]) > Math.abs(last.accel[1]) && motion < NO_MOVEMENT_THRESHOLD // flat and still

  const impactIndex = window.findLastIndex((reading) => accelMagnitude(reading.accel) > IMPACT_G)
  const stillSinceImpact =
    impactIndex >= 0 &&
    window.length - impactIndex > IMPACT_SETTLE_READING_COUNT &&
    standardDeviation(window.slice(impactIndex + 1).map((reading) => accelMagnitude(reading.accel))) <
      IMPACT_STILLNESS_THRESHOLD
  const collapse =
    impactIndex >= 0 &&
    (stillSinceImpact || window.length - impactIndex <= IMPACT_SETTLE_READING_COUNT)

  const tenSecondsAgo = window.at(-HEART_RATE_LOOKBACK_COUNT) ?? window.at(0) ?? last
  const hrRise = last.hr - tenSecondsAgo.hr
  const perfusion = estimatePerfusion(last)

  let risk = 0
  if (hrRise > HEART_RATE_RISE_THRESHOLD && motion < EXERCISE_MOTION_THRESHOLD) {
    risk += HEART_RATE_RISE_RISK
  }
  if (perfusion < LOW_PERFUSION_THRESHOLD) risk += LOW_PERFUSION_RISK
  if (last.spo2 <= LOW_OXYGEN_THRESHOLD) risk += LOW_OXYGEN_RISK
  if (last.skinTemp < LOW_TEMPERATURE_THRESHOLD && motion < EXERCISE_MOTION_THRESHOLD) {
    risk += LOW_TEMPERATURE_RISK
  }
  if (collapse) risk += COLLAPSE_RISK
  risk = Math.min(MAX_RISK, Number(risk.toFixed(RISK_DECIMAL_PLACES)))

  const stage: Stage = collapse ? "collapse" : risk >= WARNING_RISK_THRESHOLD ? "warning" : "normal"
  const activity: Activity =
    collapse || lying
      ? "lying"
      : motion < SITTING_MOTION_THRESHOLD
        ? "standing"
        : motion < WALKING_MOTION_THRESHOLD
          ? "walking"
          : "running"

  return {
    ts: last.ts,
    label: stage === "normal" ? "no_faint" : "faint",
    stage,
    activity,
    risk,
    collapse,
    source: "fallback",
  }
}

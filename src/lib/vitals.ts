import type { Reading } from "@/lib/types"

export const RESTING_HR = 76
const MIN_PERFUSION = 0
const MAX_PERFUSION = 150

/**
 * Estimated perfusion (% of normal) from PPG pulse strength and heart rate.
 * A wrist band cannot measure blood flow to the brain; this is only an estimate
 * of how strongly blood reaches the wrist.
 */
export function estimatePerfusion(reading: Readonly<Pick<Reading, "ppgAmplitude" | "hr">>): number {
  const value = 100 * reading.ppgAmplitude * Math.sqrt(reading.hr / RESTING_HR)
  return Math.round(Math.min(MAX_PERFUSION, Math.max(MIN_PERFUSION, value)))
}

/** Calculates total acceleration so activity and impact checks share one measure. */
export function accelMagnitude(acceleration: Reading["accel"]): number {
  const [xAcceleration, yAcceleration, zAcceleration] = acceleration
  return Math.sqrt(xAcceleration ** 2 + yAcceleration ** 2 + zAcceleration ** 2)
}

/** Measures variation in a sample window without modifying its input. */
export function standardDeviation(values: readonly number[]): number {
  if (values.length < 2) return 0
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length
  return Math.sqrt(variance)
}

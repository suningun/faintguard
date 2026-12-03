import type { Prediction, Reading } from "@/lib/types"
import { predictFallback } from "@/model/fallback"

/**
 * Single entry point for predictions.
 * TODO: when faintguard_int8.tflite is ready, load it with LiteRT.js (@litertjs/core),
 * run it here, and fall back to predictFallback() if loading or inference fails.
 */
export function predict(window: readonly Reading[]): Prediction {
  return predictFallback(window)
}

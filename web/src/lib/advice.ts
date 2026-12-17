import type { Activity, Stage } from "@/lib/types"

const NORMAL_ADVICE = {
  standing: ["No action needed", "Keep monitoring"],
  walking: ["Normal walking response", "Stay hydrated in hot weather"],
  running: [
    "Normal exercise response",
    "Drink water and cool down gradually",
    "Stop and sit if you feel dizzy or your vision fades",
  ],
  sitting: ["Stay seated while you recover"],
  lying: ["Resting", "Stand up slowly when you get up"],
} as const satisfies Record<Activity, readonly string[]>

const WARNING_ADVICE = [
  "Sit or lie down now",
  "Do not try to walk or drive",
  "Drink water if you can",
  "Tell someone nearby",
] as const

const COLLAPSE_ADVICE = [
  "Lie flat and raise legs about 30 cm",
  "Loosen tight clothing and get fresh air",
  "Stay down 10–15 minutes, then stand slowly",
  "No response in 30 s: caregivers alerted (simulated)",
] as const

/** Provides activity-appropriate guidance so each prediction has a clear next step. */
export function recommendedActions(stage: Stage, activity: Activity): readonly string[] {
  if (stage === "collapse") return COLLAPSE_ADVICE
  if (stage === "warning") return WARNING_ADVICE
  return NORMAL_ADVICE[activity]
}

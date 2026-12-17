import type { Activity, Scenario } from "@/lib/types"

export type FaintScene = "stand-up" | "stairs"
export type SceneSetting = "beach" | "park" | "track" | FaintScene

export const STAIR_DEPTH = 0.4
export const STAIR_RISE = 0.19
export const STAIR_COUNT = 9
export const STAIR_START = 0.2
const STOP_STEP = 5

export const SCENES = {
  beach: { name: "Sunset shore", top: "#fff0ce", trim: "#c77a55", pants: "#567e87", shoes: "#d5aa87", short: true },
  park: { name: "Park trail", top: "#517c5b", trim: "#d9eacf", pants: "#405064", shoes: "#e3dfca", short: false },
  track: { name: "Running track", top: "#ef6857", trim: "#ffe275", pants: "#253047", shoes: "#f6e9dd", short: true },
  "stand-up": { name: "Living room", top: "#a58fc8", trim: "#d4c2e4", pants: "#3f4a65", shoes: "#d3c9df", short: false },
  stairs: { name: "Stairwell", top: "#dc9b52", trim: "#f8d7a1", pants: "#384650", shoes: "#e1ddd2", short: false },
} as const

const NORMAL_SETTINGS = { stand: "beach", walk: "park", run: "track" } as const
const NORMAL_ACTIVITY = { stand: "standing", walk: "walking", run: "running" } as const
const NORMAL_LABEL = { stand: "Standing", walk: "Walking", run: "Running" } as const

export type SceneMotion = {
  readonly setting: SceneSetting
  readonly label: string
  readonly activity: Activity
  readonly y: number
  readonly z: number
  readonly yaw: number
  readonly gait: number
  readonly stride: number
  readonly sit: number
  readonly phone: number
  readonly checkBand: number
  readonly support: number
  readonly down: number
  readonly stroll: number
}

export function smoothstep(value: number): number {
  const t = Math.max(0, Math.min(1, value))
  return t * t * (3 - 2 * t)
}

function ramp(time: number, from: number, to: number): number {
  return smoothstep((time - from) / (to - from))
}

export function stairHeight(z: number): number {
  const steps = Math.floor((STAIR_START - z) / STAIR_DEPTH)
  return Math.max(0, Math.min(STAIR_COUNT, steps)) * STAIR_RISE
}

export function sampleScene(
  scenario: Scenario,
  faintScene: FaintScene,
  time: number,
  untilEvent = Number.POSITIVE_INFINITY,
  sinceRecovery = Number.NEGATIVE_INFINITY,
): SceneMotion {
  const common = { y: 0, z: 0, yaw: 0, gait: 0, stride: 0, sit: 0, phone: 0, checkBand: 0, support: 0, down: 0, stroll: 0 }
  if (scenario !== "faint") {
    const running = scenario === "run"
    const cadence = running ? 3.25 : 1.8
    return {
      ...common,
      setting: NORMAL_SETTINGS[scenario],
      activity: NORMAL_ACTIVITY[scenario],
      label: NORMAL_LABEL[scenario],
      yaw: scenario === "stand" ? -0.38 : -0.12,
      gait: scenario === "stand" ? 0 : 1,
      stride: time * cadence * Math.PI,
      stroll: time * (running ? 3.9 : 1.35),
    }
  }

  // Negative time is the clip's recorded lead-in. Positive recovery time starts at its end marker.
  const t = -untilEvent
  const recovery = sinceRecovery
  const checkBand = ramp(t, -5, -4.65) * (1 - ramp(t, -3.9, -3.1))
  if (faintScene === "stand-up") {
    const rise = ramp(t, -8, -7.2)
    const returnToSeat = ramp(recovery, 11.5, 14.5)
    const sit = 1 - rise * (1 - returnToSeat)
    const down = ramp(t, -0.85, 1.25) * (1 - ramp(recovery, 0.8, 4.4))
    const brace = ramp(t, -3.2, -1) * (1 - ramp(t, 0.2, 1.25)) * (1 - ramp(recovery, 0, 1))
    const label = recovery >= 0 && down > 0.05 ? "Recovering"
      : down > 0.97 ? "Fainted on the rug"
      : down > 0.01 || brace > 0.12 ? "Lowering to the rug"
      : t >= -5 && t < 0 ? "Dizzy · band warning"
      : t >= -8 && t < -7.2 ? "Standing up quickly"
      : sit > 0.5 ? "Seated with phone" : "Standing"
    return {
      ...common, setting: faintScene, label, checkBand, sit, down, support: brace,
      activity: down > 0.65 ? "lying" : sit > 0.5 ? "sitting" : "standing",
      phone: sit * sit, z: 0.84 * sit - 0.32 * down,
      yaw: -0.24 + 0.38 * down,
    }
  }

  const ascending = ramp(t, -14.3, -4.25) * (1 - ramp(recovery, 6.4, 14.9))
  const steps = STOP_STEP * ascending
  const z = -steps * STAIR_DEPTH
  const y = steps * STAIR_RISE
  const sit = ramp(t, -3.3, -0.7) * (1 - ramp(recovery, 3.5, 6))
  const support = ramp(t, -5.15, -3.8) * (1 - ramp(recovery, 5.8, 6.4))
  const gait = ascending > 0.001 && ascending < 0.999 && (t < -4.25 || recovery > 6.4)
    ? Math.min(1, ascending * 16, (1 - ascending) * 16) : 0
  // Turn down the stairs to sit on the tread above the feet, then retrace the steps after recovery.
  const yaw = Math.PI * ramp(t, -4.2, -2.75) * (1 - ramp(recovery, 13.8, 15))
  const label = sit > 0.95 ? "Seated safely"
    : sit > 0.04 ? recovery >= 0 ? "Standing up slowly" : "Sitting on a step"
    : support > 0.1 ? "Holding the handrail"
    : recovery >= 0 && gait > 0 ? "Returning to the landing"
    : gait > 0 ? "Climbing the stairs" : "At the landing"

  return {
    ...common, setting: faintScene, label, y, z, yaw, gait, sit, support, checkBand,
    activity: sit > 0.5 ? "sitting" : gait > 0 ? "walking" : "standing",
    stride: steps * Math.PI,
  }
}

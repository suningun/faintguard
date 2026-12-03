/** What the band (or the simulator) is doing, chosen with the scenario buttons. */
export type Scenario = "stand" | "walk" | "run" | "faint"

export type Camera = "third" | "first"

export type Activity = "standing" | "walking" | "running" | "lying"

/** normal = no faint; warning = pre-faint signs; collapse = fall detected. */
export type Stage = "normal" | "warning" | "collapse"

/** One reading per second, in the same shape the real band will send. */
export type Reading = {
  readonly deviceId: string
  readonly ts: number // epoch ms
  readonly hr: number // beats per minute
  readonly rrMs: number // RR interval, used for HRV
  readonly spo2: number // percent
  readonly skinTemp: number // °C
  readonly accel: readonly [number, number, number] // g, x/y/z
  readonly ppgAmplitude: number // relative pulse strength, 1.0 = personal baseline
}

export type Prediction = {
  readonly ts: number
  readonly label: "faint" | "no_faint"
  readonly stage: Stage
  readonly activity: Activity
  readonly risk: number // 0.0 to 1.0
  readonly collapse: boolean
  readonly source: "model" | "fallback"
}

/** One point on the before/after graph. */
export type VitalPoint = {
  readonly t: number // seconds since the simulation started
  readonly hr: number
  readonly perfusion: number // % of normal
}

export type ScenarioChange = {
  readonly at: number // seconds since the simulation started
  readonly from: Scenario
  readonly to: Scenario
}

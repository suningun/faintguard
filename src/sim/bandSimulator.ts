import type { Reading, Scenario } from "@/lib/types"

/** Seconds into the faint scenario when the person collapses. */
export const FAINT_COLLAPSE_AT = 8

type Targets = {
  readonly hr: number
  readonly hrvMs: number // spread of RR intervals
  readonly spo2: number
  readonly skinTemp: number
  readonly ppgAmplitude: number
  readonly motion: number // g of random movement
  readonly lying: boolean
}

const VITAL_EASING = 0.35
const SKIN_TEMPERATURE_EASING = 0.2
const HEART_RATE_NOISE = 1.5
const OXYGEN_NOISE = 0.4
const TEMPERATURE_NOISE = 0.05
const MIN_PPG_AMPLITUDE = 0.05
const PPG_NOISE = 0.02

function targetsFor(scenario: Scenario, secondsInScenario: number): Targets {
  switch (scenario) {
    case "stand":
      return { hr: 76, hrvMs: 45, spo2: 98, skinTemp: 33.8, ppgAmplitude: 1, motion: 0.02, lying: false }
    case "walk":
      return { hr: 98, hrvMs: 30, spo2: 98, skinTemp: 34, ppgAmplitude: 0.95, motion: 0.25, lying: false }
    case "run":
      return { hr: 148, hrvMs: 12, spo2: 97, skinTemp: 34.6, ppgAmplitude: 0.85, motion: 0.8, lying: false }
    case "faint":
      // Before collapse: heart rate climbs, pulse weakens, skin cools (sweating), slight swaying.
      if (secondsInScenario < FAINT_COLLAPSE_AT) {
        return { hr: 112, hrvMs: 10, spo2: 95, skinTemp: 32.8, ppgAmplitude: 0.6, motion: 0.06, lying: false }
      }
      // After collapse: heart rate drops, pulse very weak, no movement.
      return { hr: 48, hrvMs: 25, spo2: 93, skinTemp: 32.6, ppgAmplitude: 0.45, motion: 0.005, lying: true }
  }
}

const noise = (amplitude: number): number => (Math.random() * 2 - 1) * amplitude

/**
 * Generates one realistic reading per second so app behavior can be exercised
 * without hardware, with values moving smoothly toward each scenario's targets.
 */
export class BandSimulator {
  private hr = 76
  private spo2 = 98
  private skinTemp = 33.8
  private ppgAmplitude = 1
  private readonly deviceId: string

  constructor(deviceId: string) {
    this.deviceId = deviceId
  }

  next(scenario: Scenario, secondsInScenario: number, now = Date.now()): Reading {
    const target = targetsFor(scenario, secondsInScenario)
    this.hr += (target.hr - this.hr) * VITAL_EASING
    this.spo2 += (target.spo2 - this.spo2) * VITAL_EASING
    this.skinTemp += (target.skinTemp - this.skinTemp) * SKIN_TEMPERATURE_EASING
    this.ppgAmplitude += (target.ppgAmplitude - this.ppgAmplitude) * VITAL_EASING

    const isImpact = scenario === "faint" && secondsInScenario === FAINT_COLLAPSE_AT
    const gravity: Reading["accel"] = target.lying ? [0, 0, -1] : [0, -1, 0]
    const accel: Reading["accel"] = isImpact
      ? [noise(1.5), -3.2, noise(1.5)]
      : [gravity[0] + noise(target.motion), gravity[1] + noise(target.motion), gravity[2] + noise(target.motion)]

    const hr = Math.round(this.hr + noise(HEART_RATE_NOISE))
    return {
      deviceId: this.deviceId,
      ts: now,
      hr,
      rrMs: Math.round(60000 / hr + noise(target.hrvMs)),
      spo2: Math.round(this.spo2 + noise(OXYGEN_NOISE)),
      skinTemp: Number((this.skinTemp + noise(TEMPERATURE_NOISE)).toFixed(1)),
      accel: [
        Number(accel[0].toFixed(3)),
        Number(accel[1].toFixed(3)),
        Number(accel[2].toFixed(3)),
      ],
      ppgAmplitude: Number(Math.max(MIN_PPG_AMPLITUDE, this.ppgAmplitude + noise(PPG_NOISE)).toFixed(3)),
    }
  }
}

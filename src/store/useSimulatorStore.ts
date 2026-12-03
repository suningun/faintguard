import { create, type UseBoundStore } from "zustand"
import type { StoreApi } from "zustand/vanilla"
import type { Prediction, Reading, Scenario, ScenarioChange, VitalPoint } from "@/lib/types"
import { estimatePerfusion } from "@/lib/vitals"
import { loadJson } from "@/store/storage"

const WINDOW_SECONDS = 60
const HISTORY_SECONDS = 180
const SETTINGS_KEY = "faintguard.simulator.settings"

type AlertState = "none" | "countdown" | "alerted" | "resolved"
type AlertSource = "countdown" | "manual-sos" | null

type SavedSettings = { readonly deviceId: string }

type SimulatorState = {
  readonly deviceId: string
  readonly scenario: Scenario
  readonly scenarioStartedAt: number // epoch ms
  readonly sessionStartedAt: number // epoch ms
  readonly readings: readonly Reading[] // last 60 s, input to the model
  readonly history: readonly VitalPoint[] // last 3 min, for the before/after graph
  readonly prediction: Prediction | null
  readonly lastChange: ScenarioChange | null
  readonly alertState: AlertState
  readonly alertSource: AlertSource
  readonly alertStartedAt: number | null
  readonly alertResolvedAt: number | null
  readonly alertSentAt: number | null
  readonly alertHeartRate: number | null
  readonly setScenario: (scenario: Scenario) => void
  readonly addReading: (reading: Reading, prediction: Prediction) => void
  readonly markAlerted: () => void
  readonly resolveAlert: () => void
  readonly sendManualSos: () => void
}

const DEFAULT_SETTINGS = { deviceId: "band-001" } as const satisfies SavedSettings

function isSavedSettings(value: unknown): value is SavedSettings {
  return (
    typeof value === "object" &&
    value !== null &&
    "deviceId" in value &&
    typeof value.deviceId === "string"
  )
}

const saved = loadJson<SavedSettings>(SETTINGS_KEY, DEFAULT_SETTINGS, isSavedSettings)
const startedAt = Date.now()

/** Selects simulator state and exposes stable actions for the wearer simulation. */
export const useSimulatorStore: UseBoundStore<StoreApi<SimulatorState>> = create<SimulatorState>((set, get) => ({
  deviceId: saved.deviceId,
  scenario: "stand",
  scenarioStartedAt: startedAt,
  sessionStartedAt: startedAt,
  readings: [],
  history: [],
  prediction: null,
  lastChange: null,
  alertState: "none",
  alertSource: null,
  alertStartedAt: null,
  alertResolvedAt: null,
  alertSentAt: null,
  alertHeartRate: null,

  setScenario: (scenario) => {
    const { scenario: from, sessionStartedAt } = get()
    if (scenario === from) return
    const now = Date.now()
    set({
      scenario,
      scenarioStartedAt: now,
      lastChange: { at: Math.round((now - sessionStartedAt) / 1000), from, to: scenario },
    })
  },

  addReading: (reading, prediction) => {
    const {
      readings,
      history,
      sessionStartedAt,
      prediction: previousPrediction,
      alertState,
      alertSource,
    } = get()
    const point: VitalPoint = {
      t: Math.round((reading.ts - sessionStartedAt) / 1000),
      hr: reading.hr,
      perfusion: estimatePerfusion(reading),
    }
    const startsAlertCountdown =
      prediction.stage === "collapse" &&
      previousPrediction?.stage !== "collapse" &&
      (alertState === "none" ||
        alertState === "resolved" ||
        (alertState === "alerted" && alertSource !== "manual-sos"))
    set({
      readings: [...readings, reading].slice(-WINDOW_SECONDS),
      history: [...history, point].slice(-HISTORY_SECONDS),
      prediction,
      ...(startsAlertCountdown
        ? {
            alertState: "countdown" as const,
            alertSource: null,
            alertStartedAt: reading.ts,
            alertResolvedAt: null,
            alertSentAt: null,
            alertHeartRate: null,
          }
        : {}),
    })
  },

  markAlerted: () => {
    const { alertState, readings } = get()
    if (alertState !== "countdown") return
    set({
      alertState: "alerted",
      alertSource: "countdown",
      alertResolvedAt: null,
      alertSentAt: Date.now(),
      alertHeartRate: readings.at(-1)?.hr ?? null,
    })
  },

  resolveAlert: () => {
    get().setScenario("stand")
    set({
      alertState: "resolved",
      alertSource: null,
      alertStartedAt: null,
      alertResolvedAt: Date.now(),
      alertSentAt: null,
      alertHeartRate: null,
    })
  },

  sendManualSos: () => {
    const { readings } = get()
    set({
      alertState: "alerted",
      alertSource: "manual-sos",
      alertStartedAt: null,
      alertResolvedAt: null,
      alertSentAt: Date.now(),
      alertHeartRate: readings.at(-1)?.hr ?? null,
    })
  },
}))

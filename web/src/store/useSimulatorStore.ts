import { create, type UseBoundStore } from "zustand"
import type { StoreApi } from "zustand/vanilla"
import type { Scenario, VitalPoint } from "@/lib/types"
import type { FaintScene } from "@/sim/sceneMotion"
import { samplePulse, sampleReplay, type ReplayFrame } from "@/sim/replay"
import { loadJson } from "@/store/storage"

const HISTORY_SECONDS = 60
export const GRAPH_SAMPLE_SECONDS = 0.2
const SETTINGS_KEY = "faintguard.simulator.settings"

type AlertState = "none" | "countdown" | "alerted" | "resolved"
type SavedSettings = { readonly deviceId: string }

type SimulatorState = {
  readonly deviceId: string
  readonly scenario: Scenario
  readonly faintScene: FaintScene
  readonly replayStartedAt: number
  readonly frame: ReplayFrame
  readonly history: readonly VitalPoint[]
  readonly alertState: AlertState
  readonly alertSource: "countdown" | "manual-sos" | null
  readonly alertStartedAt: number | null
  readonly alertResolvedAt: number | null
  readonly alertSentAt: number | null
  readonly alertHeartRate: number | null
  readonly setScenario: (scenario: Scenario) => void
  readonly setFaintScene: (scene: FaintScene) => void
  readonly publishFrame: (frame: ReplayFrame) => void
  readonly markAlerted: () => void
  readonly resolveAlert: () => void
  readonly sendManualSos: () => void
}

function isSavedSettings(value: unknown): value is SavedSettings {
  return typeof value === "object" && value !== null && "deviceId" in value &&
    typeof value.deviceId === "string"
}

const saved = loadJson<SavedSettings>(SETTINGS_KEY, { deviceId: "band-001" }, isSavedSettings)
const clearedAlert = {
  alertState: "none",
  alertSource: null,
  alertStartedAt: null,
  alertResolvedAt: null,
  alertSentAt: null,
  alertHeartRate: null,
} as const
type AlertFields = Pick<SimulatorState, keyof typeof clearedAlert>

function pointAt(t: number, pulse: Pick<ReplayFrame, "hr">): VitalPoint {
  return { t, hr: Math.round(pulse.hr) }
}

function startReplay(scenario: Scenario, faintScene: FaintScene) {
  const frame = sampleReplay(scenario, 0, faintScene)
  return {
    scenario, faintScene, frame, replayStartedAt: performance.now(),
    history: [pointAt(0, frame)],
    ...clearedAlert,
  }
}

export const useSimulatorStore: UseBoundStore<StoreApi<SimulatorState>> = create<SimulatorState>((set, get) => ({
  deviceId: saved.deviceId,
  ...startReplay("stand", "stand-up"),

  setScenario: (scenario) => {
    const state = get()
    if (scenario !== state.scenario) set(startReplay(scenario, state.faintScene))
  },

  setFaintScene: (scene) => {
    if (scene !== get().faintScene) set(startReplay("faint", scene))
  },

  publishFrame: (frame) => {
    const { scenario, frame: previous, history, alertSource } = get()
    const collapseAt = frame.collapseStartedAt
    let alert: Partial<AlertFields> = {}
    if (alertSource !== "manual-sos") {
      if (collapseAt !== null && collapseAt !== previous.collapseStartedAt) {
        alert = {
          ...clearedAlert,
          alertState: "countdown",
          alertStartedAt: Date.now() - (frame.elapsed - collapseAt) * 1000,
        }
      } else if (frame.stage !== "collapse" && previous.stage === "collapse") {
        alert = clearedAlert
      }
    }
    const cutoff = frame.elapsed - HISTORY_SECONDS
    const points = history.filter((point) => point.t >= cutoff)
    // Fill recent recorded samples if requestAnimationFrame paused in a hidden tab.
    const nextSample = Math.max(cutoff, (points.at(-1)?.t ?? previous.elapsed) + GRAPH_SAMPLE_SECONDS)
    for (let t = nextSample; t < frame.elapsed - GRAPH_SAMPLE_SECONDS / 2; t += GRAPH_SAMPLE_SECONDS) {
      points.push(pointAt(t, samplePulse(scenario, t)))
    }
    points.push(pointAt(frame.elapsed, frame))
    set({
      frame,
      history: points,
      ...alert,
    })
  },

  markAlerted: () => {
    const { alertState, frame } = get()
    if (alertState !== "countdown") return
    set({
      alertState: "alerted",
      alertSource: "countdown",
      alertResolvedAt: null,
      alertSentAt: Date.now(),
      alertHeartRate: Math.round(frame.hr),
    })
  },

  resolveAlert: () => {
    set({ ...clearedAlert, alertState: "resolved", alertResolvedAt: Date.now() })
  },

  sendManualSos: () => {
    set({
      ...clearedAlert,
      alertState: "alerted",
      alertSource: "manual-sos",
      alertSentAt: Date.now(),
      alertHeartRate: Math.round(get().frame.hr),
    })
  },
}))

/** Read a render frame from the shared replay clock. */
export function readReplay(now = performance.now()): ReplayFrame {
  const { scenario, faintScene, replayStartedAt } = useSimulatorStore.getState()
  return sampleReplay(scenario, Math.max(0, (now - replayStartedAt) / 1000), faintScene)
}

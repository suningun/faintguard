import type { Scenario, Stage } from "@/lib/types"
import recordings from "./recordings.json"
import { sampleScene, smoothstep, type FaintScene, type SceneMotion } from "./sceneMotion"

type EventWindow = { readonly start: number; readonly end: number }
type Track = {
  readonly duration: number
  readonly beats: readonly number[]
  readonly events: readonly EventWindow[]
}

const TRACKS: Record<Scenario, Track> = recordings
const WARNING_SECONDS = 5

export type ReplayFrame = {
  readonly elapsed: number
  readonly hr: number
  readonly secondsSinceBeat: number
  readonly stage: Stage
  readonly motion: SceneMotion
  readonly warning: number
  readonly eventActive: boolean
  readonly collapseStartedAt: number | null
}

function wrap(time: number, duration: number): number {
  return ((time % duration) + duration) % duration
}

function interpolate(from: number, to: number, fraction: number): number {
  return from + (to - from) * fraction
}

/** Interpolates rate between RR interval midpoints and keeps the recorded beat times. */
export function samplePulse(scenario: Scenario, elapsed: number) {
  const { duration, beats } = TRACKS[scenario]
  const time = wrap(elapsed, duration)
  let low = 0
  let high = beats.length
  while (low < high) {
    const mid = (low + high) >>> 1
    if (beats[mid] <= time) low = mid + 1
    else high = mid
  }
  const index = low - 1
  const count = beats.length
  const left = beats[(index + count) % count]
  const right = beats[(index + 1) % count]
  const previous = beats[(index - 1 + count) % count]
  const next = beats[(index + 2) % count]
  const interval = wrap(right - left, duration)
  const before = wrap(left - previous, duration)
  const after = wrap(next - right, duration)
  const secondsSinceBeat = wrap(time - left, duration)
  const fromMidpoint = secondsSinceBeat - interval / 2
  const adjacent = fromMidpoint < 0 ? before : after
  const fraction = Math.abs(fromMidpoint) / ((interval + adjacent) / 2)
  return {
    hr: interpolate(60 / interval, 60 / adjacent, fraction),
    secondsSinceBeat,
  }
}

/** A single time coordinate determines the vitals, event status, and both camera poses. */
export function sampleReplay(scenario: Scenario, elapsed: number, faintScene: FaintScene = "stand-up"): ReplayFrame {
  const track = TRACKS[scenario]
  const cycleStart = Math.floor(elapsed / track.duration) * track.duration
  const local = elapsed - cycleStart
  const event = track.events.find(({ start, end }) => local >= start - 15 && local < end + 15)
  const untilEvent = event ? event.start - local : Number.POSITIVE_INFINITY
  const sinceRecovery = event ? local - event.end : Number.NEGATIVE_INFINITY
  const eventActive = event !== undefined && untilEvent <= 0 && sinceRecovery < 0
  const falling = eventActive && faintScene === "stand-up"
  const warning = eventActive ? 1 : untilEvent > 0
    ? smoothstep((WARNING_SECONDS - untilEvent) / WARNING_SECONDS)
    : 1 - smoothstep(sinceRecovery / 1.6)
  const stage = falling ? "collapse" : eventActive || (untilEvent <= WARNING_SECONDS && untilEvent > 0)
    ? "warning" : "normal"

  return {
    ...samplePulse(scenario, elapsed),
    elapsed,
    stage,
    motion: sampleScene(scenario, faintScene, elapsed, untilEvent, sinceRecovery),
    warning,
    eventActive,
    collapseStartedAt: falling ? cycleStart + event.start : null,
  }
}

export function replayEvents(scenario: Scenario, from: number, to: number): EventWindow[] {
  const { events, duration } = TRACKS[scenario]
  if (!events.length) return []
  const windows: EventWindow[] = []
  for (let offset = Math.floor(from / duration) * duration; offset <= to; offset += duration) {
    for (const { start, end } of events) {
      if (offset + end >= from && offset + start <= to) {
        windows.push({ start: offset + start, end: offset + end })
      }
    }
  }
  return windows
}

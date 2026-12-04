import { useEffect } from "react"
import { GRAPH_SAMPLE_SECONDS, readReplay, useSimulatorStore } from "@/store/useSimulatorStore"

/** Publishes graph samples and state changes from the same clock used by the scenes. */
export function useBandSimulation(): void {
  useEffect(() => {
    let request = 0
    const tick = (now: number) => {
      const { frame, publishFrame } = useSimulatorStore.getState()
      const latest = readReplay(now)
      if (
        latest.elapsed - frame.elapsed >= GRAPH_SAMPLE_SECONDS ||
        latest.stage !== frame.stage ||
        latest.motion.label !== frame.motion.label ||
        latest.eventActive !== frame.eventActive ||
        latest.collapseStartedAt !== frame.collapseStartedAt
      ) {
        publishFrame(latest)
      }
      request = requestAnimationFrame(tick)
    }
    request = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(request)
  }, [])
}
